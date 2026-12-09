# 多相（multi-phase）+ 多分辨率（multi-resolution）改造方案

**English summary:** this document plans the conversion of the CUDA port from a
single-phase, single-resolution solver into a multi-phase, multi-resolution one.
It lists every place in the current code that hard-codes one phase (`p = c0^2
(rho - 1000)`) or one smoothing length (`SPH_HSML` at compile time), gives the
equations that replace them, and splits the work into stages that each have a
pass/fail check.  Stage 1 (multi-resolution, fluid only) can be made
**byte-identical** on the existing decks; multi-phase is a new physics path and is
kept behind a separate template flag so the old results never move.

---

## 0. 一页结论

1. **两件事分开做**：多分辨率改的是"核 / 邻居 / 质量"，多相改的是"状态方程 / 界面"。
   先做多分辨率（它可以逐位回归），再做多相（它不能）。
2. **deck 格式不用改**。`mass`（第 8 列）和 `rho0`（第 14 列）已经是逐粒子的：
   - 分辨率 = `dx_i = (m_i / rho0_i)^(1/3)`，`h_i = dx_i`；
   - 相 = `rho0_i` 聚类（水 1000 / 空气 1.2 / 泥沙 1600 …）；
   - `c0`、`rho_min`、`p_min` 用一张"相表"（环境变量或 `.sphbin` 头部空字节）给出。
3. **物理上必须改的只有三条**：
   - 状态方程用逐粒子 `rho0_i, c_i`；
   - Riemann 用阻抗 `Z_i = rho_i c_i`（现在两边共用一个 `C0`）；
   - 核函数用 `h_ij = (h_i + h_j)/2`，**不是** `h_i`。
4. **代码上最大的障碍不是物理，是"编译期 h"**：`sph.h` 的 6 个核常数、
   默认快核 `k_pass1_fluid_body` 里的 `invh`、A3 固体静态对表、时间步宏。
5. **守恒性的关键**：候选半径用 `3*h_max`（常数），**配对判据用 `3*h_ij`**。
   只搜 `3*h_i` 会让一对粒子的两侧看到不同的邻居集合，动量立刻不守恒。
6. 现在代码里的"可变 h"（`h_i ∝ rho^{-1/3}`）**不是**多分辨率：它跟着密度走，
   粒子质量和体积没变，界面两侧的 `dx` 还是一样。多分辨率要求 `h` 是粒子的固有属性。

---

## 1. 现状：代码假设了什么

### 1.1 单相

| 假设 | 位置 | 多相时的影响 |
|---|---|---|
| `p = c0^2 (rho - 1000)` | `kernels:664` `sph_pressure_eos` | 空气的 `p` 永远是负的，被钳到 0 |
| 壁面 ghost `rhoR = 1000 + PR/C0^2` | `kernels:1002`, `1035`（字面核）、`1245`, `1262`（**快核**） | 界面处壁面密度错 3 个量级 |
| 交换修正里再算一次 p | `kernels:2616–2617`, `2669–2670` (`k_xch_fixup`) | D1 路径同样要按相 |
| Riemann 两边共用一个 `C0` | `kernels:1046–1059` | 大密度比界面处耗散形式错误 |
| 装填时 `rho < 960 → 960` | `host:102`, `host:813–819` | 空气装填就被抬到 960 |
| 演算时密度下限 `sph_rho_min` | `kernels:2074–2076` | 同上 |
| CAV/alpha 模型里的 `1000` | `kernels:786–787`, `2103` | 多相模式要先关掉 `SPH_CAV` |
| 固体应力里写死 `1000` | `kernels:1635`, `1638` (`paii`) | 只影响固体，可忽略 |
| 只有 `itype > 0` 一个流体类 | `sph.h:43–46` 的块布局 | 相要靠 `rho0`/新数组区分，不能靠块 |

### 1.2 单分辨率

| 假设 | 位置 | 说明 |
|---|---|---|
| 全部核常数编译期 | `sph.h:344–406` | `sph_inv_h / sph_wq / sph_wq_coe / sph_dwdx_q` |
| 默认快核 `invh = sph_inv_h()` | `kernels:1183–1185` (`k_pass1_fluid_body`) | **A5 快核完全不支持变 h** |
| 固体核 `invh` 编译期 | `kernels:1403, 1767, 1908` | `pass1_solid / pass2_solid / pass2_solid_static` |
| A3 静态对表半径 `3*SPH_HSML` | `kernels:324` (`solid_pair_geom`), `host:2398` | 建表与重算权重都用常数 h |
| 时间步固定 | `sph.h:100–102`, `kernels:2069` | `dt = 1e-5`，不随 `h_min` 变 |
| 27 格固定、格长 `3*h0*h_cap` | `kernels:199–234`, `kernels:557–607`, `host:111` | 见 §3.6 |
| 载入校验 `hsml == SPH_HSML` | `host:264–282`, `host:1561`, `host:2991` | 多级 deck 会被直接拒绝 |

### 1.3 已有的可变 h 为什么不是多分辨率

`k_prepare`（`kernels:815–828`）每一步算

```c
h_i = h0 * min(cap, max(1/cap, (rho0/rho_i)^(1/3)))
```

这是 Monaghan 式的"压缩时保持邻居数"的做法：

- 它改变的是**核支撑**，不是**粒子体积**：`mass_i` 和 `rho0_i` 都没变，
  `sum_q V_q W_ij` 的一致性假设仍然建立在"所有粒子 `dx` 相同"上；
- 它出现在 `SPH_LITERALFLUID=1` 的字面路径 `k_pass1_fluid`（`kernels:904–907`）；
  默认的 A5 快核 `k_pass1_fluid_body` 仍然用编译期常数，所以**默认构建下它是个死路径**；
- 密度驱动 h 还引入 `grad h` 修正项（Monaghan 2002），代码里没有；
  静态 level 的 `h` 是常数，`grad h = 0`，这一项天然消失——这是选"静态分级"的第一个理由。

**结论**：多分辨率 = 逐粒子的 `(h_i, m_i)` 对，`h_i` 由 `m_i/rho0_i` 定，`rho` 不再参与。

---

## 2. 数据表示（不改 deck 格式）

### 2.1 逐粒子新增量

| 量 | 来源 | 用途 |
|---|---|---|
| `h_i` | `cbrt(m_i/rho0_i)`，**装载时算一次，之后不动** | 核、搜索半径、CFL |
| `level_i`（int8） | 把 `h_i` 按相对容差 1e-6 聚类 | 打印、统计、决定走快核还是通用核 |
| `phase_i`（int8） | 把 `rho0_i` 按相对容差 1e-6 聚类 | 相表查 `c0/rho_min/p_min` |
| `c_i` | 相表，默认全部 `= SPH_C0` | EOS、Riemann 阻抗 |
| `rho_min_i` | 相表，默认 `0.96 * rho0_i`（水的 960 现状） | 密度下限 |
| `p_min_i` | 相表，默认 0（`SPH_P_VAP` 仍可覆盖） | 压力下限 |

`level`/`phase` 只是 `c_i`、`h_i` 的整数标签，可以根本不存在设备内存里；
真正要驻留显存的只有 `c`（`Real`）和已有的 `h`。

### 2.2 为什么不用加第 15 列

`mass` 已经逐粒子（`host:810` `up1(g.mass, 8)`），`rho0` 已经逐粒子（第 14 列）。
`dx = (m/rho0)^(1/3)` 在现有 deck 上等于 0.01。**必须做一次吸附**，否则 `1e-6^(1/3)`
可能给出 `0.009999999999999998`，`r2max` 差 4e-16，格子恰好在 `r = 3h` 上的
"刀锋对"（`kernels:223–229` 专门为它写了 `sph_add_rn`）会翻，末位就对不上了：

```c
h = cbrt(m/rho0);
if (fabs(h - SPH_HSML) < 1e-9 * SPH_HSML) h = SPH_HSML;   // 老 deck 逐位不变
```

多级 deck 里同一级的所有粒子 `(m, rho0)` 相同，所以 `h` 的位模式也相同，级内配对不受影响；
跨级配对的 `r = 3*h_ij` 一般不在格点上，没有刀锋问题。

### 2.3 相表怎么给

不引入配置文件，先用环境变量（这个仓库的习惯，见 `SPH_CAV_*`、`SPH_ROTOR`）：

```
SPH_PHASE="1000:48:960:0; 1.2:48:1.08:-1000"
#           rho0:c0:rho_min:p_min   （按 rho0 匹配，未列出的相用默认 C0/0.96rho0/0）
SPH_H_CAP=2          # 多级时 = h_max/h_min，决定格长（默认 1.0 = 现状）
SPH_LEVELS=63        # 每步打印 level/phase 直方图的前 N 步（诊断）
```

`.sphbin` 头部 40..127 字节现在是空的（`host:1297` 只用到 56），
以后可以把相表写进去，让 deck 自描述；**第一步不做**。

---

## 3. 多分辨率

### 3.1 核函数与 `h_ij`

```c
h_ij = 0.5*(h_i + h_q);                        // h_i = s.h[i] = 粒子间距，对称
H    = 1.5*h_ij;                               // 代码里的有效光滑长度 invh = 1/H
q    = r/H;  invh = 1.0/H;
wcoe = 21.0/(256.0*PI*H*H*H);
wc   = wcoe*(1+2q)*(2-q)^4;                    // W_ij          （sph_wq）
gw   = wcoe*((2-q)^4 - 2*(1+2q)*(2-q)^3)       // 代码的核梯度标量（sph_dwdx_q）
     = wcoe*(-5q)*(2-q)^3;                     // A5 恒等式 1
w0,w1,w2 = gw*(d0,d1,d2)/r;                    // gradW_ij 的三个分量
```

`h_i` 就是 `s.h[i]`，存的是**粒子间距**（现在的 `SPH_HSML = 0.01`），
核支撑半径是 `3*h_i = 2H`。

`h_ij` 对称 ⇒ `gradW_ij` 反对称 ⇒ **成对力严格等大反向**。证明（对现在的代码）：

```
a_i = -2 V_q (PM/rho_i) gradW_ij          V = m/rho
a_q = -2 V_i (PM/rho_q) gradW_ji = +2 V_i (PM/rho_q) gradW_ij
m_i a_i + m_q a_q = -2 V_i V_q PM gradW + 2 V_i V_q PM gradW = 0
```

前提只有一个：**两边算的是同一个 `gradW_ij`**。现在 `wc` 用的是 `h_p`，
`h_i != h_q` 时一对粒子的两个方向差 `(h_i/h_q)^4` 量级，动量直接漏。

### 3.2 候选半径 vs 配对判据（最容易搞错的地方）

```c
R_search = 3*h_max;        // 常数，所有粒子一样 → 27 格仍然完备（cs = 3*h_max）
R_pair   = 3*h_ij;         // 真正决定这个对在不在核支撑里
```

`h_ij <= h_max`，所以 `R_pair <= R_search`，候选集是配对集的超集 ✓。

三种错误写法及其后果：

| 写法 | 后果 |
|---|---|
| 只搜 `3*h_i`，判据 `3*h_ij` | 粗粒子在细粒子的 `3*h_ij` 内、却在 `3*h_i`(细) 外 ⇒ 两侧配对集不同 ⇒ 动量不守恒 |
| 判据用 `3*min(h_i,h_q)` | 对称了，但粗粒子的支撑被细粒子截断 ⇒ 界面处粗粒子"没有邻居" ⇒ 压力洞 |
| 判据用 `3*max(h_i,h_q)` | 对称，但细粒子会看到 `3*h_max` 内的所有东西 ⇒ 等价于不做多分辨率，且核支撑被放大 |

**实现**：判据放进 `sph_neigh` / `sph_neigh2`（两个 walker），body 的签名加一个 `h_ij`
（或直接加 `invh`、`wcoe`），所有 body 改成用传入的 `h_ij`。body 大约 8 处：
`k_pass1_fluid`、`k_pass1_fluid_body`、`k_fluid_nbr_build`、`k_pass1_solid`、
`k_pass2_fluid`、`k_pass2_solid`、`k_pass2_solid_static`、`k_count_pairs`。

### 3.3 连续性方程不用改

```c
drhodt_i = -2 rho_i * sum_q V_q (U_L - U*) W_ij        // kernels:1069
```

`V_q = m_q/rho_q` 已经是体积形式（`mq * irhoq`），换质量天然成立，只要 `W_ij` 用 `h_ij`。

### 3.4 界面处的一致性偏差，用几何解决

`sum_q V_q W_ij = 1` 在两级交界处必然有 O(1) 的偏差（一侧的邻居分布缺一半），
密度就被系统性低估/高估，进而给出假的界面压力。三个解法，按代价排序：

1. **overlap band（推荐）**：deck 里让细化区和粗区重叠 2–3 层粗粒子（`2–3*h_coarse`），
   两侧的支撑都完整。纯几何，改的是 `geom2deck.py` / 前处理器，不动求解器。
2. Shepard 修正（每一步）：`rho_i <- sum m_q W / sum V_q^0 W`。会抹掉真实压缩，**不能每步做**。
3. 梯度修正矩阵 `A`：固体已经有（`k_gra_correc`，`kernels:2462`），流体侧要不要加是
   Stage 3 的事；它破坏保守性，需要对称化。

**并且**：level 界面不要和相界面放在同一个位置，至少隔 2 层粗粒子。

### 3.5 时间步

```
dt = CFL * min_i [ h_i / (c_i + |v_i|) ]
```

现在 `dt = 1e-5, h = 0.01, c0 = 48` ⇒ `dt*c0/h = 0.048`（CFL ≈ 0.05）。
两级（`h_min = h_max/2`）⇒ `dt` 减半 ⇒ 步数 ×2；四级 ⇒ ×4。
**先把全局 `dt` 用 `h_min` 算准并打印，把成本摆在明处**，子循环留到 Stage 4。

`SPH_DT` 是 `#define`（`sph.h:100`），它同时进了断点头（`host:1561`）和 deck 头校验；
改成运行时变量时要一起改。

### 3.6 邻居搜索的代价（决定 Stage 1b 要不要做）

格长 `cs = 3*h_max`，27 格，每格粒子数 = `(3*h_max/dx)^3`：

| level 比 R = h_max/h | 细粒子候选数 | 真正需要 | 浪费 |
|---:|---:|---:|---:|
| 1（现状） | 729 | ~104 | 7× |
| 2 | 5 832 | ~27 | 216× |
| 4 | 46 656 | ~27 | 1 728× |

两级可选：

- **A（先做，只改正确性）**：保持 `cs = 3*h_max`、27 格不动，只在 walker 里加配对判据。
  开销就是上表；细化区占比小的时候可以接受。
- **B（量了不够再做）**：`cs = 3*h_min`，每个粒子走 `n = ceil(h_i/h_min)` 圈，
  即 `(2n+1)^3` 格。细粒子回到 729 候选；粗粒子 `n=R` ⇒ `(2R+1)^3` 格。
  代价是 cell 数 ×R³（R=2 → 8×，R=4 → 64×；3.7M 案例 R=2 约 120 万格，可以接受）。

**Stage 1 先做 A**。B 只在实测显示细化区开销压过一切时再做。

### 3.7 默认快核怎么办（`k_pass1_fluid_body`）

这个核把 `invh`、`HS`、`C5`、`eps2` 全部从编译期常数提出来放在寄存器里
（`kernels:1181–1186`），是 fp64/fp32 的默认路径。改成逐对 `h_ij` 会多两个活寄存器，
而 `kernels:619` 记着：之前给这个核加活值，寄存器溢出，每步慢 12%。

所以加一个模板开关，而不是改默认路径：

```c
template <class Real, bool USE_LIST, bool SORTED, bool CAV, bool RAMP, bool HIJ>
// HIJ = false : invh/wcoe/eps2 从编译期常数取 —— 与今天的指令流逐条相同
// HIJ = true  : 从 h_ij 现算 invh = 1/(1.5*h_ij)、wcoe、eps2
```

启动时按 `s.d.nlevels == 1 && lvl[h] == SPH_HSML` 选 `HIJ=false`。
现在的 237k / 1.2M / 3.7M deck 全部落在这条路径上，**性能和逐位都不动**；
只有真正的多级 deck 付这个代价。`k_pass1_fluid`（字面路径）同理。

---

## 4. 多相

### 4.1 状态方程

```c
p_i = c_i^2 * (rho_i - rho0_i);        // 下限 p_min_i
```

`c_i = C0`（默认）时，`rho0_i = 1000` 与现在的表达式**操作数完全相同**，
逐位不变（`C0*C0*(rho-1000)` vs `c*c*(rho-rho0)`，`c == C0`、`rho0 == 1000.0`）。

`c` 怎么选（这是多相里唯一的"物理配方"）：

- 判据：`c_i > sqrt(Δp / (rho0_i * eps))`，`eps = 1%` 是允许的密度脉动。
  水：`Δp = 20 kPa` ⇒ `c > 44.7`，现在的 48 正好。
  空气（1.2 kg/m³）在 `Δp = 1 kPa` 下要 `c > 289`（物理声速 343 正好在这个量级）。
- **默认全部用 `C0 = 48`**（与 Zhang et al. 2022 的"同 c 多相"一致）：
  空气在 1 kPa 下密度涨 36%，但空气的质量占比只有 0.1%，动量由水主导；
  好处是 `dt` 不变。
- 如果界面上的空气必须"像空气"，用相表给 `c_air = 343`：
  `dt` 被它拖到 `0.05*0.005/343 ≈ 7e-7`，步数 ×14。**这是多相真正的成本**。

### 4.2 Riemann：阻抗形式（并且向后逐位兼容）

现在（`kernels:1046–1059`）：

```c
rhoSum = rho_i + rho_q;
UM = 0.5*(UL+UR) + (PL-PR)/(rhoSum*C0);
PM = 0.5*(PL+PR) + 0.25*rhoSum*C0*(UL-UR) * min(3*(UL-UR)/C0, 1);
```

推广到两边不同声速（线性化 Riemann 解）：

```c
Z_i = rho_i*c_i;  Z_q = rho_q*c_q;  Zs = Z_i + Z_q;
UM = (Z_i*UL + Z_q*UR + PL - PR) / Zs;                  // 速度：阻抗加权
PM = (Z_q*PL + Z_i*PR)/Zs                              // 压力：阻抗加权平均
   + (Z_i*Z_q/Zs)*(UL-UR)*limiter;                     // 耗散：阻抗的并联
limiter = min(3*max(UL-UR,0)/c_ij, 1);
```

`c_i = c_q = C0`、`rho_i = rho_q` 时 `Zs = rhoSum*C0`，`Z_iZ_q/Zs = 0.25*rhoSum*C0`，
与上面**代数上相同**。
但浮点上 `(rho_q*PL + rho_i*PR)/rhoSum` 与 `0.5*(PL+PR)` 不保证逐位相等
（两次乘法两次舍入），所以**用模板参数 `MP` 隔开**：

```c
template <class Real, bool MP>   // MP=false 走现在的表达式，逐位不变
```

流体核已经按 `CAV`/`RAMP` 模板化了（`kernels:1166`、`3203`），加一个 `bool` 不增加分支。
`SPH_MULTIPHASE=1` 才实例化 `MP=true`。

> 逐位是硬指标，不是"应该"：任何"看起来等价"的改写（`C0*C0*(rho-1000)` →
> `c*c*(rho-rho0)`、`0.5*(PL+PR)` → `(Zq*PL+Zi*PR)/Zs`、FMA 收缩与否）
> 都要用 237k deck 的 `SHA256` 验。末位只要变了，就退回模板分支，别去解释它。

### 4.3 密度/压力下限按相

- 装填：`host:816` 的 `if (r < g_rho_min) r = g_rho_min;` → `r < rho_min_i`；
- 演算：`kernels:2074` 的 `rfl` → `rho_min_i`；
- 壁面 DBP 的 `if (r < r0) r = r0;`（`kernels:853`）已经是逐粒子 ✓；
- 压力下限 `sph_pressure_eos` 的 `pmin` → `p_min_i`。

### 4.4 界面处理（决定成败，比公式难）

按重要性排序：

1. **密度重初始化**（Colagrossi & Landrini 2003；Zhang 2022 Eq. 9–10）。
   每 `SPH_REINIT_EVERY`（默认 20）步，对流体粒子做一次同相 Shepard：

   ```
   rho_i <- ( sum_{j: phase_j == phase_i} m_j W_ij )
          / ( sum_{j: phase_j == phase_i} (m_j/rho0_j) W_ij )
   ```

   只在同相内求和是关键：否则水会"看见"空气的质量。这一步抹掉界面处的密度漂移，
   是多相 WCSPH 里唯一真正必要的一步。
2. **跨相人工黏性**：`eta` 现在是 `2e-5`（内部）/`1e-3`（表面），按 `SurF` 选。
   加一个相因子：`eta_ij = eta * (phase_i == phase_q ? 1 : SPH_ETA_XPHASE)`，
   默认 0.1（减弱界面处的过度耗散，但保持一点界面稳定）。
3. **δ-SPH 密度扩散**（可选）：Molteni/Antuono 的形式，界面处最有效，但要多一个核求和。
4. **空气加速度限幅**（只止血）：`|a_air| <= 0.5*c_air^2/h_air`。

表面张力**不做**：`sigma = 0.072 N/m`，5 mm 曲率半径下毛细压 `sigma/r ≈ 14 Pa`，
对比 1 kPa 的动压可以忽略（Bond 数在 5 mm 尺度约 3，在 5 cm 尺度约 300——
真要出液滴/射流破碎的形态，再回来看这一条）。

### 4.5 壁面 ghost

```c
PR   = p_i - rho_i * GRAV * (-d2);          // 不变
rhoR = rho0_i + PR/(c_i*c_i);               // 现在是 1000 + PR/C0^2
sph_limit_wall_ghost(PR, rhoR)              // pmin -> p_min_i
```

`i` 是流体侧，所以用**流体的相**参数，不是壁面的。

---

## 5. 固体 / FSI / 并行 / 断点

### 5.1 FSI 的动量泄漏（现在就存在，多级后放大）

`k_pass2_fluid`（流体看固体，`kernels:1699–1701`）用**流体**的 `h_p`；
`k_pass2_solid` 的流体分支（`kernels:1908, 2023`）用 `sph_inv_h()`（**固体**的编译期 h）。
同一对粒子两侧的核不一样 ⇒ `m_i a_i + m_q a_q != 0`。单分辨率下两者恰好相等，
所以问题被掩盖；多级之后必须两边都用 `h_ij`。

### 5.2 A3 静态对表

- 建表半径 `3*SPH_HSML`（`kernels:324`）→ `3*max(h_p,h_q)`；
- `w0 = m_q/rho0_q` 不变 ✓；
- `sph_wq(qr)` 的 `qr` 用 `h_ij`；lean 路径 `solid_pair_G_lean`（`kernels:345`）从
  `solidPack` 重算时也要 `h_p`、`h_q`（加两个参数，`16 B/固体` 或直接读 `s.h[q]`）；
- ELL 宽度 `swidth` 会变大，`SPH_A3_LEAN` 默认开，代价是每步多一次 sqrt。

### 5.3 梯度修正矩阵 A

`A` 依赖 `h`（`k_gra_correc`，`kernels:2462`），每级一套。现在只对固体算一次；
多级固体要按级重算，流体侧如果要用（Stage 3）同样。

### 5.4 并行（D1）

- ghost band `3*SPH_HSML + skin`（`host:2101`, `host:2315`）→ `3*h_max + skin`；
- ghost 的 `h/m/rho0` 是 deck 属性，装载时按行填（现在 `host:499` 一律 `SPH_HSML`）；
- 交换记录（`SPH_XCH_REC_*`，`sph.h:143–145`）**不用加字段**：这些量都是静态的。

### 5.5 断点

- `hsml/dt` 的逐位校验（`host:1561`, `host:2991`）→ 范围校验 `[h_min, h_max]` 或存 level 表；
- 相表、level 表进 deck 指纹（和 `SPH_SOLDBOX` 一样，变了就拒绝续算）；
- `h` 本身是 deck 属性，不用进状态。

### 5.6 输出

`result*.sphbin` 仍是 `x, y, z, p` 四场，块的切分是 fluid|solid|wall。
**相别在结果文件里是丢掉的**（`rho0`/`mass` 不写），后处理器只能从 deck 反查。
要按相着色就加第 5 场（`nfields=5`），这是 `CHECKPOINT.md` 之外的另一个容器版本，最后做。

---

## 6. 分阶段实施

| 阶段 | 内容 | 验收 | 估计 |
|---|---|---|---|
| **S0** | 装载：逐粒子 `h`（吸附）、`level`/`phase` 聚类、相表 `c/rho_min/p_min`、`[level]`/`[phase]` 启动打印；`SphDims` 加 `hmin/hmax/nlevels`；grid 用 `3*h_max` | 237k deck 的输出 **逐字节**不变；打印 1 级 1 相 | 0.5–1 天 |
| **S1a** | `h_ij` 进两个 walker + 8 个 body；`R_search = 3*h_max`, `R_pair = 3*h_ij`；`k_prepare` 不再按密度改 `h`；`dt` 从 `h_min` 算；快核加 `HIJ` 模板（§3.7） | 均匀 deck 逐字节不变（`h_ij == h_i` 精确）；两级静水柱：界面速度 < 1e-3 m/s、`sum(m a) ≈ 0`、密度误差 < 1% | 3–5 天 |
| **S1b** | 邻居搜索 B 方案（可选，`SPH_NEIGH_MODE`） | 结果与 S1a 逐位相同，只是快 | 2–3 天 |
| **S2a** | EOS 用 `(rho0_i, c_i)`；Riemann 阻抗形式（`MP` 模板） | 单相 deck 逐字节不变（`MP=false`）；两相静水：界面平（无寄生流，`|v| < 1e-3`）、`p` 沿 z 线性、`rho_air` 波动与 `Δp/(rho0 c^2)` 同量级 | 2–3 天 |
| **S2b** | 密度重初始化（同相 Shepard）；跨相 `eta`；界面测试 | 空气-水溃坝：界面位置与参考/文献差 < 1 个粒子间距；空气体积守恒 < 2% | 3–5 天 |
| **S3** | 固体/FSI 用 `h_ij`；A3 表多级；`A` 矩阵分级 | 两级 FSI：`m_f a_f + m_s a_s` 残差 < 1e-10 相对 | 3–5 天 |
| **S4** | 子循环 / dual time stepping | 与全局 dt 结果一致（同阶） | 1–2 周（可选） |

**回归工具**（仓库里已有）：
`cuda/tools/sphbin.py`（看数组）、`cuda/tools/check_rigid_translation.py`（静态表）、
`cpu/tools/CompareResults.exe`（对 CPU 参考）。

---

## 7. 风险

| 风险 | 说明 | 缓解 |
|---|---|---|
| 密度比 1000:1 的界面噪声 | 研究级问题：`a_air = grad p / rho_air`，1 Pa 噪声 = 0.8 m/s² | 阻抗 Riemann + 密度重初始化 + δ-SPH；先做 100:1 或 10:1 验证机构 |
| `dt` 被 `c_air` 拖住 | `c_air = 343` ⇒ 步数 ×14 | 默认同 c；或只让空气出现在小区域；或 S4 子循环 |
| 老 deck 的逐位回归 | `h` 吸附、`MP=false`、均匀 level 三处都为了它 | 每个阶段先跑 237k 的 SHA256 对比 |
| 显存 | 邻居搜索 B 方案 cell 数 ×R³ | 先 A 方案；或只在细化区用细格 |
| 两条执行路径都要跟 | 单 GPU（`step`）和 D1（`step_d1`） | S0 就把 `d.cs`/`h` 走同一条装载路径 |
| CPU 参考版无法验证新物理 | `cpu/1.cpp` 是单相单分辨率 | 新物理用解析解 + 守恒量验收，1.cpp 只保单相逐位 |

---

## 8. 需要先定的事

1. **哪两相？** 水-空气（1000:1，最难，泵的自吸）／水-泥沙（1.6:1，最容易）／油-水（1.1:1）？
   密度比决定 §4.1 的 `c` 配方和 §7 的整条风险线。
2. **多分辨率是静态还是动态？** 本文写的是静态（deck 分级，粒子数固定）。
   如果要在运行时分裂/合并粒子（自适应细化），那是另一条路线（`particle splitting`），
   工作量在 2–3 倍，而且和断点/并行都要重新对。
3. **细化区在哪、比例多少？** 决定 `SPH_H_CAP`、邻居搜索要不要上 B 方案、以及 `dt` 的代价。
4. 先动**CUDA**（本文），还是连 `cpu/1.cpp` 一起？建议只动 CUDA，`1.cpp` 留在单相做基准。
