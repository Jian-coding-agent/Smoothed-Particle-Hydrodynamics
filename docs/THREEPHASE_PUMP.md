# 三相（固 / 液 / 气）+ 空化相变 —— 水泵算例

> **2026-12-09 注：** 本文的实测部分（§0、§10）来自单相 pass 1——发射器在主机端读 `__device__` 标志，读到的是恒为 0 的影子副本，多相配对物理从未运行（`review/Claude/MULTIPHASE-2026-12-08.md` C46）。`cuda/src` 里的多相模型已按该评审 §3 重写；需要更新的段落列在评审 M13；泵的运行方法（封闭空气 + `SPH_MP_OPEN=0`）见评审 §6。

**English summary:** design for turning the pump case into a three-phase problem:
the existing solid (rigid rotor/walls, elastic body), liquid water with a vapour
volume fraction, and a discrete gas phase (air). Cavitation is a phase change
inside a liquid particle (liquid ↔ vapour), not a geometric void.  Target:
`cases/pump_v6_case` (dx = 5 mm, 493,817 particles, rotor 70 rad/s, dt = 5e-6).
The single-phase path must stay byte-identical; every new behaviour sits behind a
switch.  Multi-resolution is out of scope (see [MULTIPHASE_MULTIRES.md](MULTIPHASE_MULTIRES.md) for that stage).

---

## 0. 结论

1. **现在的 `SPH_CAV` 不是多相**：它是单相 + 几何虚空。空气/蒸汽的区分靠体素 flood fill
   （`k_cav_*`），虚空没有粒子、没有质量、不能随流动走，也不能相变。泵"保不住吸程"
   和"回水松层"（C33/C38）都是这个模型类别的边界，不是参数问题。
2. **三相的实现路径**：
   - **气**：离散粒子（`itype = 3`），有自己的 `rho0/c`，出现在水箱气空间和（将来的）泵内空气；
   - **液**：`itype = 2`，逐粒子 `alpha` = 蒸汽体积分数（**HEM 均匀混合**），
     EOS 用**液相密度** `rho_l` 而不是混合密度；
   - **相变**：`alpha` 的源项（Schnerr–Sauer / ZGB），液体减压到 `p_vap` 以下产生蒸汽，
     升压时凝结；质量自动守恒（粒子质量不变，只是液相/汽相之间重新分配）。
3. **旧路径零回归**：`alpha == 0` 且单相时，EOS 走原来的分支；Riemann 走原来的式子。
   新物理只在 `SPH_PHASE3=1` 时实例化。
4. **气相加什么、加在哪**：气柱重量只有 `rho_g g h = 1.2*9.8*0.24 ≈ 2.8 Pa`，
   相对 1 kPa 的动压可忽略 ⇒ 液相自由面上只需要**薄气层**（3–5 层粒子），
   不必把整个水箱气空间填满。上水箱顶空是封闭的（`U_ceiling`），也可以只留薄层。

---

## 1. 相与数据表示

### 1.1 itype 编码（不改 deck 格式，失败模式最少）

| 相 | itype | 现在的语义 | 变化 |
|---|---|---|---|
| 弹性固体 | `-20` | `itype < -10` | 不变 |
| 刚性壁面 | `-2` | `[-10, 0]` | 不变 |
| 转子叶轮 | `-3` | 同上 + `SPH_ROTOR_TAG` | 不变 |
| **液（水）** | `2` | `itype > 0` | 不变 |
| **气（空气/蒸汽）** | **`3`** | `itype > 0`（仍算流体） | 新增，所有 `itype > 0` 的分派自动包含它 |

`itype` 是 `Real`，比较用 `s.itype[q] > Real(2.5)`（`sph_is_gas`）。
优点：`k_cell_hist`、fluid 列表、`sph_pair_hi` 等 **一处都不用改**。

### 1.2 逐粒子量

| 量 | 来源 | 说明 |
|---|---|---|
| `rho0[i]` | deck 第 14 列（已有） | 液 1000、气 1.2 |
| `mass[i]` | deck 第 8 列（已有） | 气 `1.2*dx^3 = 1.5e-7` kg（dx=5 mm） |
| `c[i]`（新） | 相表，默认液相 `SPH_C0`、气相 `SPH_C0_G`（默认同 48） | EOS + 阻抗 |
| `alpha[i]` | 已有数组 | 液：蒸汽体积分数 0…1；气：不用（0） |
| `rho_min[i]`（新或相表查） | 液 960、气 `0.9*rho0` | 密度下限 |
| `p_min[i]` | 液 `p_vap`（默认 0，空化开启时 `SPH_P_VAP`）、气 −100 kPa | 压力下限 |

相表（沿用本仓库的环境变量风格）：

```
SPH_PHASE3=1                      # 总开关；关闭时一切不变
SPH_PHASE="2:1000:48:960:0; 3:1.2:48:1.08:-100000"
#           itype:rho0:c:rho_min:p_min
SPH_RHO_VAP=0.017                 # 饱和蒸汽密度（20 °C、2.3 kPa 绝对）
SPH_CAV_MODEL=zgb                 # off | relax | zgb
SPH_CAV_N0=1e10                   # 气泡数密度 n0 [1/m³]
SPH_CAV_RB=1e-6                   # 初始气泡半径 [m]
SPH_CAV_CD=1.0                    # 相变率系数
SPH_REINIT_EVERY=20               # 密度重初始化间隔（0 = 关）
```

---

## 2. 状态方程

### 2.1 气相

```c
p = c_g^2 * (rho - rho0_g);      // rho0_g = 1.2, c_g = 48 → p = 0 时 rho = 1.2
if (p < p_min_g) p = p_min_g;    // p_min_g = -100 kPa（真空极限）
```

`c_g = 48`：与 Zhang et al. 2022 的"同 c 多相"一致，`dt` 不变。
代价：1 kPa 下空气密度涨 36 %——气相的**质量**只占水的 0.1 %，动量由水主导，
这一项不影响水，只影响气体被压缩得多快。要"像空气"就把 `c_g` 提到 343（`dt` 被拖垮，见 §7）。

### 2.2 液相 + 蒸汽（HEM）

体积可加：

```
1/rho = (1-alpha)/rho_l + alpha/rho_v
```

其中 `rho_v = SPH_RHO_VAP`（常数）。由连续性得到的 `rho` 与输运的 `alpha` 反解液相密度：

```c
inv = 1/rho - alpha/rho_v;          // 若 <= 0，钳到 1e-30
rho_l = (1 - alpha) / inv;          // alpha == 0 时直接用 rho（逐位回归）
p = c_l^2 * (rho_l - rho_l0);
if (p < p_vap) p = p_vap;           // 相变跟不上时兜底
```

**这就是现在 `SPH_CAV_ALPHA` 失败的原因**：它用混合密度 `rho` 当 `rho_l`，
`rho = 300` 时给出 `p_l = -1.6 MPa`。改成上式后，`alpha` 增长时 `rho_l` 保持在
`rho_l0 + p/c_l²` 附近，`p` 停在 `p_vap`，`alpha` 才真正代表汽腔体积。

**混合声速**（Wood）：

```
c_mix = c_l * sqrt( rho_l / rho )        // alpha 很小的时候 c_mix 掉得很快
```

Riemann 的阻抗用 `c_mix`（而不是 `c_l`），否则汽腔界面会被过度耗散；
`dt` 用 `c_l`（保守）。

---

## 3. Riemann：阻抗形式

```c
Z_i = rho_i * c_i;  Z_q = rho_q * c_q;  Zs = Z_i + Z_q;
U_star = (Z_i*U_L + Z_q*U_R + P_L - P_R) / Zs;
P_star = (Z_q*P_L + Z_i*P_R)/Zs + (Z_i*Z_q/Zs)*(U_L - U_R)*limiter;
```

`c_i = c_q = C0`、`rho_i = rho_q` 时与现在的 `UM/PM` 代数等价（浮点上不逐位），
所以用模板参数 `MP` 隔开：`MP=false` 走现在的表达式，逐位不变；`SPH_PHASE3=1` 才实例化 `MP=true`。
（`docs/MULTIPHASE_MULTIRES.md` §4.2 有推导。）

---

## 4. 界面

三项，按必要性排序：

### 4.1 密度重初始化（同相 Shepard）

每 `SPH_REINIT_EVERY` 步，对流体粒子：

```
rho_i <- ( sum_{j in same phase} m_j W_ij ) / ( sum_{j in same phase} (m_j/rho0_j) W_ij )
```

- 只统计**同相**邻居（`itype` 相同）。否则水会"看见"空气的质量，密度被系统性拉低。
- 泵的 C38（回水落进水池形成松层，泵把松水当正常水抽）就是缺这一步。
- 气缸/蒸汽区（`alpha > 0`）不参与（重初始化会把汽腔抹平）。

### 4.2 跨相人工黏性

```c
eta_ij = eta * (same_phase ? 1 : SPH_ETA_XPHASE);   // 默认 0.1
```

界面上的速度差被黏性过度消耗会让空气"粘"在水的自由面上，必须减弱。

### 4.3 气相自由面 = 大气

液相自由面现在靠 `p >= 0` 钳位变成 1 atm；**气相的自由面同样**（`p_min_g = -100 kPa`，
在自由面上 `rho ≈ rho_g0`、`p ≈ 0`）。所以气相顶部不需要出口边界条件：
薄气层在液相自由面上方，气层顶部 `p = 0` 就是大气。

> 这是"薄气层"方案能成立的关键：气柱重量 2.8 Pa，忽略它只损失 0.03 % 的压力精度。

---

## 5. 相变

### 5.1 状态量与密度关系

液相粒子的状态是**混合密度** `rho`（连续性方程给出）和**蒸汽体积分数** `alpha`。
体积可加（`alpha` 是**体积**分数，不是质量分数——这点很容易写反）：

```
rho = (1 - alpha) * rho_l + alpha * rho_v
```

饱和态：`p = p_vap` 时 `rho_l = rho_sat = rho0 + p_vap / c_l^2`，所以

```
alpha_eq = (rho_sat - rho) / (rho_sat - rho_v)       rho < rho_sat
         = 0                                         否则
```

`rho_v = 0.017 kg/m³`（20 °C、2.3 kPa 绝对压力）。`alpha_max`（默认 0.5）限幅，
对应的密度下限 `rho_sat - alpha_max (rho_sat - rho_v)`——**这个下限必须低于
`rho_sat`，否则密度下限本身把压力顶在 `p_vap` 以上，永远进不了空化**
（这正是 `SPH_CAV` 需要单独给 `SPH_CAV_RHOMIN` 的原因）。

### 5.2 相变率

```
D alpha / D t = (alpha_eq(rho) - alpha) / tau_cav
```

`tau_cav` 默认 `1e-4 s`（`SPH_CAV_TAU3`，dt=5 µs 时每步 5 %）。`tau_cav -> 0` 就是
平衡（barotropic）模型：EOS 的 `p = max(p_vap, c^2 (rho-rho0))` 平台 + `alpha_eq`。

质量守恒是**结构性的**：粒子质量 `m` 固定，

```
m = (1-alpha) rho_l V + alpha rho_v V = rho V
```

相变只是在液相/汽相之间重新分配质量，不需要任何修正项，也不需要删/建粒子。

### 5.3 自由面保护

自由面的粒子只有 2–4 % 的支撑缺失，压力和密度被低估几千帕。如果让它参与空化，
每个自由面都会"沸腾"。所以 `alpha_eq` 里加一条：**上一步的表面场 `|SurFD| < 2.5`
的粒子不空化**（`SurFD == 0` 就是 t = 0，不做判断）。`SurFD` 本来就是
`k_pass1_fluid` 用的表面测度，不新增状态。

### 5.4 汽腔的"软"声速

空化区的 `dp/drho = 0`（压力平台），Wood 声速趋于 0。阻抗 `Z = rho c` 若为 0，
Riemann 解退化。所以空化粒子取 `c_i = 0.1 c_l`（`SPH_C_MIN_FRAC`），
只影响阻抗，不影响 `dt`（`dt` 仍按 `c_l` 定）。

### 5.5 诊断

每 5000 步打印一次：

```
[phase] t=... s  liquid N  gas M  cavitating K (x.xx pct)  vapour V mL (alpha_max A)
        p_min P Pa  gas volume G L
```

`vapour` 是 `sum alpha_i V_i`（汽腔体积），`gas volume` 是气相粒子的总体积。


---

## 6. 固相与壁面

- 弹性固体（`itype=-20`）：与液/气的耦合都在 `k_pass1_fluid` 的固体分支和
  `k_pass2_fluid/solid` 里，按 q 的相取 `c_q`、`rho_q` 即可；固体本身的状态方程不变。
- 刚性壁 + Adami ghost：`PR/rhoR` 用**流体侧**的相参数（`rho0_i, c_i`），
  不能用壁面的（壁面没有相）。
- 转子：`SPH_ROTOR` 与相无关，`a_w` 只进 Adami ghost。

---

## 7. 时间步与稳定性

| 项 | 现在 | 三相 |
|---|---|---|
| `dt` | 5e-6（dx=5 mm，c=48） | 不变（`c_g = c_l = 48`）；若 `c_g = 343` ⇒ `dt` 由气相定，×7 |
| 密度比 | — | 833:1（水:空气） |
| 混合声速 | — | `c_mix` 可低到 1 m/s；**不要**用它定 `dt` |
| 汽腔体积 | — | `alpha` 0.9 ⇒ `V` ×50，核支撑不再覆盖邻居 ⇒ 需要 `alpha_max` 限幅（0.9 已经偏大，先 0.5） |

---

## 8. 算例：三 deck 的改法

现有 `make_pump_v6.py` 只放水（`water_lower`/`water_upper` 到 `L_LEVEL`/`U_LEVEL`），
气空间是空的。三相位需要放气粒子。**用薄气层**：

| 位置 | 范围 | 层数 | 粒子数（dx=5 mm） |
|---|---|---|---|
| 下水箱水面以上 | `z = L_LEVEL … L_LEVEL+4·dx`（−0.24…−0.22） | 4 | ~8 000 |
| 上水箱水面以上 | `z = U_LEVEL … U_LEVEL+4·dx`（0.16…0.18） | 4 | ~8 000 |
| 回水管里（若空） | `RET` 沿线 | — | ~5 000 |
| （可选）上水箱顶空全填 | `0.18…0.32` | 28 | ~90 000 |

- **薄气层**的物理依据：`rho_g g h` 只有几 Pa；气层的唯一作用是给液相自由面一个
  `p = 0`、可压缩、可携带的邻居。
- 若要做"泵内进气/自吸"：把吸入管 + 泵壳 + 排出管初始填气（水在池里），
  这才是真正的自吸启动工况；这一版的 deck 先留成参数 `--air-loop`。
- 生成器：`cases/pump_v6_case/make_pump_v6_3p.py`（复制 `make_pump_v6.py`，
  加 `role="gas", itype=3` 的盒子，`mass = 1.2*dx**3`）。

`geam2deck` 已经支持 `role` → itype；只需加一个 `gas` 角色映射到 `3`，
并把 `mass` 从 `rho0*dx^3` 算（现在写死 0.001）。

---

## 9. 代码落点（按文件）

| 位置 | 改动 |
|---|---|
| `sph.h` | `SphPtrsT<Real>::c`（新）；`SphDims` 加 `nliq/ngas`；`sph_is_gas()`；`SPH_RHO_VAP` |
| `sph_kernels.cu:664` `sph_pressure_eos` | 三相分支（HEM） |
| `:779` `k_prepare` | `p` 用相 EOS；`alpha` 不再被 `SPH_CAV_ALPHA` 改写 |
| `:892/:1167` fluid pass1（两个核） | `MP` 模板 + 阻抗 Riemann；跨相 `eta`；壁面 ghost 用流体相参数 |
| `:2064` `k_update_fluid` | `alpha` 输运 + 相变源；密度下限按相 |
| 新 kernel | `k_density_reinit`（同相 Shepard） |
| `:2616` `k_xch_fixup` | 相 EOS |
| `sph_host.cu` | 相表解析、`c` 数组分配/上传、`SPH_PHASE3` 开关、`[phase]` 报告、断点指纹 |
| `tools/geom2deck.py` | `gas` role → itype 3；`mass = rho0*dx^3` |

---

## 10. 分阶段与验收

| 阶段 | 内容 | 验收 |
|---|---|---|
| **P0** | 相表 + `c` 数组 + `sph_is_gas` + `[phase]` 打印；全开关关闭 | 237k 与 pump_v6 的 `result*.sphbin` 与 HEAD **逐字节**相同 |
| **P1** | 气水两相：EOS + 阻抗 Riemann + 密度重初始化；**无相变**（`alpha=0`） | 静水两相盒：界面平（`|v| < 1e-3`）、`p` 连续、气体积守恒 < 0.5 %；1 s 泵算例（气在池面上）稳定 |
| **P2** | 相变：`alpha` 输运 + ZGB 源项 | 文丘里/节流管：`p < p_vap` 处 `alpha` 起、下游回落；`sum m` 与 `sum(alpha*rho_v*V)` 闭合 |
| **P2 实际** | ✅ 平衡相变：`alpha_eq` + 松弛源 + 自由面保护（§10.3） | 泵叶尖 `alpha_max = 0.49`、汽腔 0.19 mL（0.2 s）；气压计管静止张力不闪蒸（边界，§10.4） |
| **P2b** | 成核 + ZGB 体积源（`ṁ` 同时进 `Dα/Dt` 和连续性） | 气压计管在 `p_vap = −2 kPa` 时闪蒸、水柱下落 |
| **P3** | 泵算例：气层 + 空化 | 泵眼 `alpha > 0` 的区域与 `p < p_vap` 的区域重合；扭矩/流量与 SPH_CAV 结果同量级 |

### 10.1 实施状态（2026-12-07）

**P0 + P1 的代码已落地**（`cuda/src`，开关 `SPH_PHASE3`，默认关）：

- `sph.h`：`SphPtrsT::c`、`sph_is_gas` / `sph_is_liq`、`sph_set_phase3` / `sph_apply_phase3`；
- `sph_kernels.cu`：`sph_pressure_eos_i`（气/液 EOS）、`sph_rho_floor`（按相密度下限）、
  `k_pass1_fluid_body` 的 `MP` 模板（阻抗 Riemann）、壁面 ghost 用流体相参数；
- `sph_host.cu`：`SPH_PHASE3` / `SPH_C_LIQ` / `SPH_C_GAS` / `SPH_RHO_VAP` / `SPH_P_MIN_GAS`
  解析、`c` 数组、按相密度下限、`[phase]` 报告、与 `SPH_CAV` 互斥检查；
- 生成器 `cases/pump_v6_case/make_pump_v6_3p.py`（`--primed` / `--tanks`）；
- 算例 `cases/twophase_box/`（气水静水盒，27,799 粒子）。

**回归（`SPH_PHASE3` 关闭）**：pump_v6 deck，200 步 fp32，与改动前的二进制逐字段对比：

- `x, y, z` 与流体/固体 `p` —— **逐位相同**；
- 壁面 `p`（诊断用的接触压力，`atomicAdd` 浮点求和）—— 16330 个值差 **1 ulp**
  （`1.2e-7` 相对）。原因：MP 模板让寄存器分配变化，warp 交错变了，原子加的顺序变了；
  这个量文档里就写着"Never read by the physics"。**判据改为：流体/固体状态逐位相同，
  壁面诊断 ≤1 ulp。**

**两相静水盒（1000 步 = 5 ms）**：

| | t = 0 | t = 5 ms |
|---|---|---|
| 水 z 范围 / 均值 | [0.010, 0.060] / 0.0350 | [0.010, 0.060] / 0.0350 |
| 气 z 范围 / 均值 | [0.065, 0.120] / 0.0925 | [0.065, 0.120] / 0.0925 |
| 水 p 均值 / 最大 | 0 / 0 | 396 / 769 Pa（静水 ≈ 539 Pa） |
| 气 p 均值 / 最大 | 0 / 0 | 1.9 / 4.1 Pa（气柱重 ≈ 0.65 Pa） |
| 水在界面上方 / 气在界面下方 | 0 / 0 | **0 / 0** |

界面没有穿透、没有混合，水柱静水压正确。

**三相泵（`input_3p.sphbin`，509,217 粒子，loop = 气）**：

- `[phase] liquid 167,044, gas 38,432`（叶轮/蜗壳/吸入管/排出管是气，两池是水）；
- 2,000 步（0.01 s）：6.10 ms/步（单相 3.69 ms/步，**+65 %**，MP 分支的代价）；
- 配对数 23.6 M → 24.3 M 稳定；扭矩 −0.005 N·m（叶轮在气里，符合未充水状态）；
- 气 p 均值 1 Pa、最大 11 Pa；液 p 均值 1.04 kPa（静水）；
- 气仍留在环内（`z ∈ [-0.50, 0.20]`），没有跑到池子里。

**0.1 s（20,000 步，6.16 ms/步）**：

| | 0.01 s | 0.05 s | 0.1 s |
|---|---|---|---|
| 扭矩 | −0.005 N·m | — | **−2.9 N·m**（ω=34 rad/s，还在斜坡里） |
| 气 p 均值 / 最大 | 1 / 11 Pa | 0 / 0（帧） | **38 / 259 Pa** |
| 液 p 均值 / 最大 | 1040 / 3074 Pa | 512 / 1308 | 512 / 1308 |
| 配对数 | 24.3 M | 23.9 M | 23.9 M |

气被压缩到 259 Pa（进水占了一部分体积），扭矩从 0 涨到 −2.9 N·m —— 水进到叶轮上
开始做功了。**但泵眼（R<0.06）在 0.1 s 时仍全是气**，说明进来的水是从排出侧倒灌的
（上池水位 0.16 m 高于排出管口 0.17 m 附近），不是从吸入口。这是**算例初值的问题**，
不是求解器的：自吸启动应该让排出管口高于上池水位。见 §11。

**还没做**：P2 相变（`alpha` 输运 + ZGB）、P1 的密度重初始化（`k_density_reinit` 尚未写）、
气层在池面上的算例（`--tanks`）、以及把上池水位降到排出管口以下。

### 10.2 密度重初始化（P1 收尾）—— 2026-12-07

`k_density_reinit`（`SPH_REINIT_EVERY`，默认 0 = 关）：

```
rho_i <- sum_j m_j W_ij / sum_j (m_j/rho0_j) W_ij      j 与 i 同相
```

- 核归一化在比值里消掉，所以只需要形状；
- 空化粒子（`alpha > 0`）跳过——它的密度亏空**就是**汽腔体积，过滤会把它抹平；
- 单 GPU 的 `step()` 和 D1 的 `step_d1()` 都调用了；
- 默认关闭，所以已发布的 deck 逐位不变。

**两相盒，每 20 步重初始化，1000 步（5 ms）**：

| | 无重初始化 | 每 20 步 |
|---|---|---|
| 水 z 范围 / 均值 | 不变 | 不变 |
| 水 p 均值 / 最大 | 396 / 769 Pa | **216 / 422 Pa**（静水理论均值 245） |
| 气 p 均值 / 最大 | 1.9 / 4.1 Pa | 10.6 / 11.1 Pa |
| 界面穿透 | 0 / 0 | 0 / 0 |

水的静水压从 396 降到 216 Pa，和理论值 245 Pa 对上了——之前偏高的那部分正是
"松水"（C38 的机制）被连续性方程留着没消掉。气相被锚到 `rho0` 后整块压力均匀
（10 Pa 量级），界面依旧没有穿透。

**回归**（`SPH_PHASE3` 关、`SPH_REINIT_EVERY` 未设）：pump_v6 deck 200 步，
与改动前的二进制仍然是"流体/固体逐位相同、壁面诊断 ≤1 ulp"。

### 10.3 相变（P2）—— 2026-12-07

**已实现**（`docs` 见 §5）：

- `sph_alpha_eq`：平衡蒸汽体积分数，含自由面保护（`|SurFD| < 2.5` 不空化）；
- `k_update_fluid` 里的相变松弛 `Dα/Dt = (α_eq - α)/τ`（`SPH_CAV_TAU3`，默认 1e-4 s）；
- 空化液相的密度下限改为 `rho_sat - α_max (rho_sat - rho_v)`——**必须低于 `rho_sat`**，
  否则下限本身把压力顶在 `p_vap` 以上；
- 空化粒子的阻抗声速降为 `0.1 c_l`（压力平台没有刚度）；
- `[phase]` 诊断：液相/气相计数、空化粒子数、汽腔体积、`p_min`。

**run 配方**（原始 pump_v6 deck 全液相，`itype=2`，直接可用）：

```bat
set SPH_PHASE3=1
set SPH_P_VAP=-10000            :: 75 °C 水的汽化压力（gauge）；-99 kPa 是 20 °C
set SPH_ROTOR=0.02,0.20,-0.36,0,1,0,70
set SPH_ROTOR_TAG=-3
set SPH_WALL_BC=adami
set SPH_ROTOR_RAMP=0.2
set SPH_MAXSTEP=200000 & set SPH_OUTCADENCE=50000 & set SPH_OUT_F32=1
_local\vid\build-3p\sph_cuda.exe cases\pump_v6_case\input.sphbin --fp32
```

**0.15 s 的结果**（p_vap = −10 kPa）：

| t | 空化粒子 | 汽腔体积 | p_min | 泵眼 (r<0.05) p50 |
|---|---|---|---|---|
| 0.025 s | 0 | 0 | −5.2 kPa | — |
| 0.05 s | 1 | 0.001 mL | −10.0 kPa | — |
| 0.10 s | 1 | 1e-6 mL | −10.0 kPa | — |
| 0.125 s | 3 | 0.002 mL | −10.0 kPa | — |
| 0.15 s | 2（r≈0.092 m，叶尖/隔舌） | — | −10.0 kPa | **+1.06 kPa** |

也就是说：**机制通了**（到 `p_vap` 的粒子确实产生了 `alpha`，自由面没有虚假空化），
但 0.15 s 时泵眼还是正压（+1 kPa）——泵的吸入侧要 1 s 左右才建立起来
（`PUMP-2026-12-05.md` §1：1 s 时泵眼 −15 kPa）。1 s 的算例在跑。

**0.2 s（41,000 步）**：

| t | 空化粒子 | 汽腔体积 | alpha_max | p_min | 扭矩 |
|---|---|---|---|---|---|
| 0.100 s | 1 | 1e-6 mL | 0.00 | −10.0 kPa | — |
| 0.125 s | 3 | 0.002 mL | 0.016 | −10.0 kPa | — |
| 0.150 s | 18 | 0.033 mL | 0.073 | −10.0 kPa | −5.1 N·m |
| 0.175 s | 34 | 0.075 mL | 0.076 | −10.0 kPa | — |
| **0.200 s** | **31** | **0.194 mL** | **0.490** | −10.0 kPa | **−16.5 N·m** |

空化区的位置（0.2 s 帧，`p < −9 kPa` 的 34 个粒子）：

- `x ∈ [0.022, 0.131]`，`y ∈ [0.173, 0.232]`，`z ∈ [−0.461, −0.252]`；
- 到叶轮轴的距离 **r ∈ [0.063, 0.112] m**（叶尖 `R2 = 0.100`，蜗壳基圆 `R3 = 0.105`）
  ⇒ **叶尖/叶顶间隙/隔舌**，不是泵眼。

这和泵的空化常识一致：0.2 s 时叶轮刚满速，叶尖的局部速度最高、压力最低；
泵眼要等吸入侧建立起来才成为最低压点。汽腔体积 0.19 mL 已经和 `SPH_CAV` 跑
1 s 得到的 0.5 mL 同一量级。

### 10.4 平衡相变模型的边界（测出来的）

**气压计管测试**（`review/Claude/vacuum/make_barometer.py` 的 A_hold：0.30 m 水柱，
顶部封死）：1 s，`p_vap` 取 −99 kPa 和 −2 kPa 各跑一次。

| p_vap | p_min | 空化粒子 | 水柱 |
|---|---|---|---|
| −99 kPa | −99 kPa（钳位） | 0 | 立住 |
| −2 kPa | −2 kPa（钳位） | **0** | 立住（本应闪蒸） |

这是**模型类别的边界，不是 bug**：`alpha` 只在密度低于饱和密度时增长，而这需要
**体积膨胀**（`∇·u > 0`）。静止水柱里的水虽然到了 `p_vap`，但没有膨胀的驱动力，
`alpha` 就一直停在 0。泵能空化，是因为叶尖/叶顶间隙有强膨胀；气压计管不能，是因为
它是一段静止的、封闭的水柱。

要覆盖"静止张力下闪蒸"，需要**成核 + 体积源**（ZGB/Schnerr–Sauer 的 `ṁ` 同时进
`Dα/Dt` 和连续性方程，让汽化的那一项真的把体积撑开），这是 P2b。现在这一版是
**平衡（barotropic）相变**：膨胀到饱和线以下就汽化，压回来就凝结，质量自动守恒。

---

## 11. 风险

| 风险 | 说明 | 处理 |
|---|---|---|
| 833:1 界面噪声 | 空气的 `a = grad p/rho`，1 Pa ⇒ 0.8 m/s² | 阻抗 Riemann + 密度重初始化 + 跨相黏性；P1 先不加相变 |
| 气相自由面"沸腾" | 气相在 `p=0` 自由面上会向外扩散 | 薄气层 + 气相密度下限；必要时给气相一个小的 `p_min` |
| 汽腔体积膨胀 | `alpha` 大 ⇒ `V` 大 ⇒ 核不一致 | `alpha_max` 限幅；只做亚格子汽腔 |
| **相变只跟着膨胀走** | 平衡模型：没有 `∇·u > 0` 就没有汽腔（气压计管测试） | 静止张力下的闪蒸需要 P2b（成核 + 体积源），见 §10.4 |
| `dt` | 气相声速默认同水；改 343 就 ×7 | 默认同 c |
| 与 `SPH_CAV` 冲突 | 两套空气判定会打架 | `SPH_PHASE3=1` 时强制关闭 `SPH_CAV`（启动报错） |
| 断点/并行 | `alpha` 是求解器状态，现在**没有**进断点数组 | 续算链里 `alpha` 会从 deck 重新开始；P2b 前不要在空化算例上用 `--resume` |
| 多分辨率 | 明确不在本轮范围 | 见 [MULTIPHASE_MULTIRES.md](MULTIPHASE_MULTIRES.md) |

---

## 12. 和 `SPH_CAV` 的关系

`SPH_CAV` 保留（单相 + 几何虚空，已验证），**不删除**。
三相模式是它的替代实现，两者互斥。
等 P3 通过后，`SPH_CAV` 只用于"不想建气相粒子的快速单相算例"。
