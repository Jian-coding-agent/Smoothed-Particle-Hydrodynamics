# 多相 SPH：文献做法 vs 现在的实现

> **2026-12-09 注：** §6 的 L1–L6 状态和压缩盒数值来自单相 pass 1（`review/Claude/MULTIPHASE-2026-12-08.md` C46）。现行模型见该评审 §3，验证见 §5。

**English summary:** what the literature actually prescribes for (a) multi-phase
WCSPH with a large density ratio, (b) the solid boundary in multi-phase flow and
(c) cavitation, compared line by line with what `cuda/src` does today, and the
resulting change list. The point of this note is that the parts I improvised --
the gas density from the continuity equation and the equilibrium cavitation
model -- have published replacements.

来源（本轮实际读到的）：

| 编号 | 文献 | 用途 |
|---|---|---|
| R20 | Rezavand, Zhang, Hu, *A weakly compressible SPH method for violent multi-phase flows with high density ratio*, JCP (2020), [arXiv:1903.09216](https://ar5iv.labs.arxiv.org/html/1903.09216) | 多相 WCSPH、轻相密度、TVF、壁面 |
| Z22 | Zhang, Zhu, Lyu, Hu, *An efficient and generalized solid boundary condition for SPH*, EJM/B Fluids 94 (2022) 276–292（用户提供，`_local/refs/zhang2022.txt`） | 一面 Riemann 壁面、penalty、密度重初始化 |
| A12 | Adami, Hu, Adams, JCP 231 (2012) 7593 | 广义壁面 ghost（现在的 `SPH_WALL_BC=adami`） |
| C03 | Colagrossi & Landrini, JCP 191 (2003) 448 | 多相 WCSPH 的 MLS 密度重初始化、背景压力、XSPH |
| M15 | Mokos et al.（DualSPHysics 多相 keynote） | 高分辨率水-气、空洞/相分离现象 |

---

## 1. 文献的完整配方（R20 + Z22）

R20 的 §2 给出了一套**自洽**的多相 WCSPH，三块拼在一起：

### 1.1 两相 Riemann（同一声速）

```
U* = (ρL UL + ρR UR)/(ρL+ρR) + (pL−pR)/(c(ρL+ρR))
p* = (ρL pR + ρR pL)/(ρL+ρR) + ρL ρR β (UL−UR)/(ρL+ρR),  β = min[3max(UL−UR,0), c]
```
（R20 Eq (8)；Z22 Eq (7) 相同）

R20 §2.1 明确写了这条的物理含义：

> "for two-phase particle interactions with large density ratio, Eq. (8) gives
> approximately the intermediate velocity from the heavy phase ... and
> intermediate pressure from the light phase ... the light phase experiences the
> heavy phase as a moving wall boundary, and the heavy phase undergoes a
> free-surface-like flow with variable free-surface pressure"

**我们已经有这个**（`SPH_PHASE3=1` 时的 `MP` 分支，`sph_kernels.cu` 的 `k_pass1_fluid_body`）。

### 1.2 轻相密度用**核求和**，不用连续性方程

R20 Eq (4)：`ρ_i = m_i Σ_j W_ij`（只用于**轻相**）；
重相仍用连续性 Eq (5)/(17)。

Z22 Eq (10) 是同一件事的归一化写法：`ρ_i = ρ0 σ_i/σ0_i`，`σ_i = Σ W_ij`、
`σ0_i = Σ W_ij^0`（初始参考），并把重相写成 Eq (9)：

```
ρ_i = ρ0 σ/σ0 + max(0, ρ* − ρ0 σ/σ0) · ρ0/ρ*
```

> **这条是我们现在缺的，也是"看不到气体压缩"的原因之一。**
> 我们现在：气体和液体都走 `k_update_fluid` 的连续性方程。文献：气体密度由
> **邻域核求和**给出——粒子被压紧，ρ 立刻涨；被拉开，ρ 立刻掉。它同时也把
> "气体在壁面处核截断"这件事暴露出来，所以必须配 1.3。

### 1.3 轻相的 transport-velocity formulation（TVF）

R20 Eq (11)–(12)：

```
ṽ_i(t+δt) = v_i + δt ( dv_i/dt − 2 p_b Σ_j m_j/(ρ_i ρ_j) ∇_i W_ij )
dv_i/dt  = −2 Σ_j m_j p*/(ρ_i ρ_j) ∇W_ij + 2 Σ_j m_j Ā_ij/(ρ_i ρ_j)·∇W_ij + g
A_i = ρ_i v_i (ṽ_i − v_i),   Ā_ij = (A_i + A_j)/2
p_b = 4 ρ0 c0²
```

只施加在**轻相**（重相 `ṽ_j = v_j`，界面上 `A_j = 0`）。R20 的结论：

> "due to the transport-velocity formulation employed for the light phase and
> application of the two-phase Riemann problem, the unnatural voids and
> unrealistic phase separation are effectively eliminated"

并且明确："density reinitialization schemes ... are **not required**"（R20 用的
就是 1.2 的求和 + 1.3）。

### 1.4 固体壁面：一面 Riemann（Z22）+ penalty

Z22 Eq (15)–(17)：流体–固体只解一侧 Riemann，法向取**壁面法向 n_a**（由 Eq (18)
对固体邻居求和得到，我们的 `vecn` 就是这么算的）：

```
p_a^d = p_i + ρ_i max(0, (g − dv_a/dt)·n_a) (r_ia·n_a)
v_a^d = 2v_i − ṽ_a          （印刷如此；按无滑移镜像应是 2v_w − v_i，待核）
ρ_a^d = EoS(p_a^d)
```

Z22 Eq (20)–(22)：penalty，只作用在流体上、固体不反作用：

```
F_i = −2/m_i Σ_a V_i V_a Γ n_a ∂W/∂r
Γ = |p_i (r_ia·n_a)| (1−β)² 0.01 h_s/h_f,  β = 2 (r_ia·n_a)/h_s
```

Z22 §3.4 原文说这件事只在**轻相**看到：

> "the particle penetration is only observed in light phase ... in multi-phase
> flows with high density ratio"

——和我们 15 s 算例里 21,543 个气体粒子穿壁漏掉的现象完全对得上。

### 1.5 壁面 ghost（R20 用于对比的旧法，也是我们现在的 `adami`）

R20 Eq (13)–(14)：`p* = (ρ_f p_w + ρ_w p_f)/(ρ_f+ρ_w)`，
`p_w = [Σ p_f/ρ_f W_wf + g·Σ r_wf W_wf] / [Σ W_wf/ρ_f]`。

---

## 2. 对照表：文献 vs 代码

| # | 文献要求 | 现在的实现 | 状态 |
|---|---|---|---|
| 1 | 两相 Riemann，密度加权 U*/p*，同 c（R20 Eq 8 / Z22 Eq 7） | `SPH_PHASE3=1` 的 `MP` 分支 | ✅ 一致 |
| 2 | **轻相密度 = 核求和**（R20 Eq 4 / Z22 Eq 10） | 两相都走连续性方程 | ❌ **缺** |
| 3 | **轻相 TVF + 背景压力 p_b**（R20 Eq 11–12） | 无 | ❌ **缺** |
| 4 | 壁面一面 Riemann，法向 n_a，ghost 压力带 `max(0,·)`（Z22 Eq 15–17） | Adami ghost，用连线 `d`，无 `max(0,·)` | ❌ 不一致 |
| 5 | penalty 抗穿透（Z22 Eq 20–22） | 已按式子实现，`SPH_PENALTY=1`，**未验证** | ⚠️ 待验证 |
| 6 | 重相密度重初始化 Eq (9) / 轻相 Eq (10) | 同相 Shepard 比值（自定） | ❌ 公式不同 |
| 7 | 时间积分：KDK，dt ≤ 0.25 h/(c+U_max)、0.25√(h/g)（R20 Eq 19–20） | 一阶 Euler，固定 dt | ⚠️ 不同 |
| 8 | 双准则时间步（Z22 Eq 23） | 固定 dt | ⚠️ 未做 |

第 7 条算一下我们的余量：`c+U_max = 48+7 = 55`，`0.25 h/(c+U) = 0.25*0.005/55 = 2.3e-5`，
现在是 `5e-6`，**保守 4.6 倍**。也就是说 `dt` 有 4 倍的放大空间（15 s 从 3 小时降到
45 分钟），前提是先把 2/3/4 改对，稳定性不再是靠小 dt 硬扛。

---

## 3. 空化（相变）：文献是另一支

R20/Z22 都是**不可混溶两相**，没有相变。空化在 SPH 里有两条成熟路线：

1. **barotropic（正压）模型**：`p = p(ρ)` 分段，饱和区 `p = p_vap`、声速取小值。
   优点是简单、天然质量守恒，缺点是没有成核/气泡动力学，静止张力下不会自发闪蒸
   （我们上一轮用气压计管测到的就是这个边界）。
2. **均匀混合物 + Rayleigh–Plesset 源项**（ZGB / Schnerr–Sauer）：
   `Dα/Dt = (1−α)∇·u + ṁ/ρ_v`，`ṁ = sign(p_vap−p)·C·3ρ_vρ_l/(ρ R_b)·√(2/3|p_vap−p|/ρ_l)·α(1−α)`，
   `R_b = (3α/(4π n0(1−α)))^{1/3}`。需要成核种子 `α_min`（否则 α=0 时 ṁ=0）。
   见 [Joshi et al., CAV18](https://hal.science/hal-02066199v1)（SPH 空化侵蚀）、
   [UPC 正压空化模型](https://upcommons.upc.edu/server/api/core/bitstreams/ac431320-6c21-4ec8-b5aa-45863f3cfd3d/content)。

**现在的实现**：`sph_alpha_eq` + 松弛，是我自己拼的"平衡模型"，两头都不是。
应改成路线 2（有 `ṁ` 源项、有 `α_min` 成核、`ṁ` 同时进 `Dα/Dt` 和连续性让它真的
撑开体积），并在文档里按文献写清楚参数（`n0`、`R_b`、`C_d`）。

---

## 4. 改动清单（按依赖排序）

| 步骤 | 内容 | 依据 | 验收 |
|---|---|---|---|
| **L1** | 轻相密度改成核求和 `ρ=m Σ W`（重相保持连续性） | R20 Eq (4)/(10) | 压缩盒：气相 ρ 随压缩单调上升；两相静水盒界面稳定 |
| **L2** | 轻相 TVF（`ṽ`、`A`、`p_b`） | R20 Eq (11)-(12) | 两相溃坝：无空洞、无相分离；与 R20 的定性一致 |
| **L3** | 壁面一面 Riemann：法向 `n_a`、`max(0,·)` | Z22 Eq (15)-(17) | 静水：壁面不吸流体；泵算例漏气量下降 |
| **L4** | penalty 验证（已实现） | Z22 Eq (20)-(22) | 15 s 泵：域外粒子从 21.5 k 降到 <100 |
| **L5** | 密度重初始化换成 Eq (9)/(10) | Z22 Eq (9)-(10) | 与 L1 合并不冲突（轻相已被求和覆盖） |
| **L6** | 空化换成 mixture + RP 源项 | 文献 §3 路线 2 | 气压计管在 `p_vap=−2 kPa` 时闪蒸；泵叶尖空化体积随时间增长 |
| **L7** | dt 按 R20 Eq (19)-(20) 放大（可选，×4） | R20 | 结果与 dt=5e-6 同阶 |

**不采用**：双准则时间步（Z22 Eq 23）——它要重构整个步进循环，收益是效率，
不是正确性，放到最后；TVF 的 `p_b=4ρ0c0²` 数值要先在我们这套无量纲下核对。

---

## 5. 结论

- 我上一轮"气体走连续性、空化用平衡松弛"确实是自己改的，文献里两条都有明确做法：
  **轻相密度用核求和 + TVF**（R20），**空化用 RP 源项**（路线 2）。
- 壁面这条，你给的 Z22 就是标准答案：一面 Riemann（法向 n_a、`max(0,·)`）+ penalty。
- 下一步按 L1→L4 做，每步都有对应的文献算例做验收，不再凭感觉调。

---

## 6. 实施状态（2026-12-07 本轮）

| 步骤 | 状态 | 代码 |
|---|---|---|
| **L1** 轻相密度=核求和 | ✅ 已实现，**与 L2 同一个开关** `SPH_TVF=1`（单独开 L1 会在壁面把气体吸进去，见下） | `k_gas_density`（`sph_kernels.cu`） |
| **L2** 轻相 TVF | ✅ 已实现（`vt`/`Atr` 数组、`k_tvf_update`、动量里的 `A` 项） | 同上 + `k_pass1_fluid_body` 的 A 项 |
| **L3** 壁面一面 Riemann | ✅ `SPH_WALL_N=1`：Adami 分支改用壁面法向 `vecn`，ghost 压力增量加 `max(0,·)`（legacy 分支同样加钳位）。泵算例上效果很小（漏气 38→38），因为壁面已经解析得较好；对斜壁/薄壁才有意义 | `k_pass1_fluid_body` |
| **L4** penalty | ⚠️ **实测对低压气体几乎无效**：`Γ = |p_i (r·n)|`，空气 p≈0 ⇒ Γ≈0。压缩盒里加不加 penalty，逃逸粒子数都是 131/5415 | `k_pass1_fluid_body`，`SPH_PENALTY=1` |
| **L5** 密度重初始化 Eq (9)/(10) | ⏳ 未做；轻相已由 L1 的核求和覆盖，重相的 `σ/σ0` 自由面修正还缺 | — |
| **L6** 空化 RP 源项 | ✅ `SPH_CAV_RP=1`：Schnerr–Sauer `ṁ` + 成核种子 `alpha_min` + 体积源（只有汽化时体积膨胀）。**两个坑**：① `alpha_min` 如果也作用于凝结，压缩液体"永远在凝结"→ 密度/压力正反馈发散（实测气压计管 p→1.8e11 Pa）；② `Cd=1` 比 ZGB 的 `C_e=0.02` 大 50 倍，整根水柱 0.05 s 内全汽化。改后气压计管：`p_vap=-2 kPa` 时 27.7% 汽化、汽腔 4.85 L、稳定 | `k_update_fluid` |

### 压缩盒实测（26,179 粒子，水柱压空气，密封盒）

| 配置 | 气相密度 | 气相体积 | 0.125 s 时逃出网格的气体 |
|---|---|---:|---:|
| 原实现（连续性 + 无 TVF） | 1.20 → 2.11（×1.70，那是连续性方程的压缩） | 0.399 L | — |
| L1（核求和）+ 无 TVF | 1.20 → 1.86（×1.27） | 0.515 L | **829 / 5415** |
| **L1 + L2（TVF）** | 1.20 → **1.96（×1.63）** | 0.53 L | **131 / 5415** |
| L1 + L2 + penalty | 1.20 → 1.94 | 0.53 L | 131 / 5415（**无变化**） |
| L1 + L2，**壁面 3 层** | 1.20 → 1.96 | 0.53 L | 131 / 5415 |
| L1 + L2，**壁面 4 层**（`cases/compression_box4`，34,277 粒子） | 1.20 → **2.02（×1.50）** | 0.47 L | **8 / 5415** |

结论：
- **L1+L2 明显改善**（逃逸 829 → 131，压缩响应也更平滑），但没到 0；
- **penalty 对空气无效**——Z22 那条 `Γ ∝ |p_i|` 在 p≈0 的轻相上确实给不出力，
  文献里他们能靠它，可能因为他们的轻相压力不为零（背景压力/冲击压力）；
- **壁面层数是最强的单一因素**：3 层 131 个逃逸，4 层只有 **8** 个（16 倍）。
  这正是 `docs/GEOMETRY_INPUT.md` 自己的规则 —— `ceil(3·hsml/dx)+1 = 4 层`，
  "3 层正好在支撑边缘，4 层比较稳妥，原 1.cpp 用的就是 4 层"。
- 所以 pump_v6 的泵壳（8–10 mm，dx=5 mm ⇒ **1.6–2 层**）根本不是合格壁面，
  15 s 算例漏掉 21,543 个气体首先是**deck 的问题**，不是多相算法的问题。

### 开关

`SPH_TVF=1[,p_b]` 同时打开 L1+L2，默认关（默认路径与之前的 15 s 结果一致）。
`SPH_PENALTY=1[,scale]` 单独开 penalty。

---

## 7. 先把 deck 修好（2026-12-07）

审计工具已经在仓库里：`cases/pump_v7_case/check_deck.py <deck> <outdir>` ——
对每个"湿面"（贴着流体的固体格点）量它后面有多少格固体，也就是壁深（层数）。
配套的 `cases/pump_v6w_case/audit_split.py` 把**壁面**和**叶轮**分开统计。

### 7.1 pump_v6 的壁厚（dx = 5 mm，规则 ≥4 层 = 20 mm）

| 部件 | 厚度 | 层数 |
|---|---:|---:|
| 水箱壁 `T` | 15 mm | 3.0 |
| 管壁 `R_WALL−R_BORE` | 15 mm | 3.0 |
| 回水管 `R_WALL_RET−R_BORE_RET` | 17.5 mm | 3.5 |
| 蜗壳壁 `WALL_T` | 18 mm | 3.6 |
| 轴承盖 `CAP_T` | 20 mm | 4.0 ✅ |
| 叶轮盖板 `T_SH`（固体，不是壁） | 8 mm | 1.6 |
| 叶片 `BLADE_T`（固体） | 9 mm | 1.8 |

### 7.2 修法：`cases/pump_v6w_case`（壁面向外长到 20 mm，内腔/流道不变）

`make_pump_v6w.py` 复用 v6 的几何函数，只把 `T / WALL_T / R_WALL / R_WALL_RET`
改成 20 mm 并重新体素化。审计结果：

| deck | 湿面 | ≥3 层 | ≥4 层 | ≥5 层 | min / median |
|---|---:|---:|---:|---:|---|
| pump_v6（原） | 50,018 | 72.3 % | 68.7 % | 26.4 % | 1 / 4 |
| **pump_v6w（4 层壁）** | 47,487 | 77.2 % | 71.3 % | **68.7 %** | 1 / **5** |

分类型（`audit_split.py`）：

| | 湿面 | ≥4 层 | median |
|---|---:|---:|---:|
| 壁（水箱/管/蜗壳） pump_v6 | 45,556 | 73.3 % | 4 |
| 壁（水箱/管/蜗壳） pump_v6w | 43,025 | **76.5 %** | **5** |
| 叶轮（转子）两版相同 | 4,462 | 15.2 % | 2 |

叶轮的 8–9 mm 盖板/叶片在 dx=5 mm 下只有 1.6–1.8 格，**按定义就达不到 4 层**，
这是分辨率限制，不是 deck 参数没调。要它达标只能细化 dx（多分辨率）或换固体边界。

### 7.3 A/B：同一个算法，只换 deck

1.0 s，同样的设置（`SPH_PHASE3=1`，`SPH_P_VAP=-10 kPa`，70 rad/s，Adami 壁，无 TVF/penalty）：

| deck | t=0.5 s 域外 | t=1.0 s 域外 | z_min |
|---|---:|---:|---:|
| pump_v6（3 层壁） | 0 | **348** | −1.56 m |
| pump_v6w（4 层壁） | 0 | **38** | −1.02 m |

**9.2 倍**。所以在动算法之前先把壁面修正是对的：漏气量首先由壁厚决定。
剩下的 38 个（0.07 %）来自叶轮那 1.6–1.8 层的薄固体，5 mm 分辨率下没有干净解。
