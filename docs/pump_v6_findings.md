# pump_v6 算例问题分析（SPH 单相自由面 / 泵 / 自吸）

- 日期：2026-12-05
- 分支：`pump`
- 范围：`cases/pump_v6_case`、`cuda/src`（p_vap / α / 变 h 实验）、30 s checkpoint 续算
- 结论一句话：**这台泵在 SPH 里“算不出来”，不是 SPH 不能做泵，而是当前求解器/算例是“单相 WCSPH + p=0 自由面 + 开式回路”，不是泵的模型。**

---

## 0. 结论摘要

1. **eye 的 p=0 不是真空，是 1 atm 自由面。** 代码把空腔当 `p=0` 表压（=101.3 kPa 绝对）的自由面；泵对自由面不能产生负压。真实汽腔应是 `p_vap≈0` 绝对（−99 kPa 表压），这样吸水管 3.6 kPa 表压（104.9 kPa 绝对）才有约 102 kPa 的压差把空腔压塌。
2. **`p>=0` 截断 / p_vap 截断对自由面无效。** p_vap 只对 `ρ<ρ0` 的液体生效；eye 里是 ρ≈1000 的自由面/喷雾，p 仍是 0。上一轮 p_vap clamp 只让 eye p10 到 −0.5 kPa，不是 −99 kPa。
3. **算例不是泵的标准设置。** 单相、无压力进口/出口、无空气相；泵把水从下池搬到上池，回水管是干的（`fluid_return.stl` 生成了但没加进 deck），泵腔/吸水管逐渐排空。回水管只解释长期存量，不解释 eye 的 p=0；eye 的 p=0 是自由面边界。
4. **壁面有穿透。** 54 s 时最大 p=2.15 MPa 的流体粒子在**静态蜗壳壁内**（15 mm 内 88 个壁面邻居、0 个流体邻居、离壁面 2.94 mm），p 以 ~58 kPa/s 上涨。Adami/legacy 壁面 BC 没有防穿透。
5. **单密度 + α 的体积闭合不成立。** 动态 α（`Dα/Dt=(1−α)∇·v+…`，混合密度、p_vap）在 2–10× 体积比下 pair 数爆炸：19.7M → 35.8M / 130M / 323M。变 h（cap 1.5）只让核支撑一致，没有补上“液相密度 vs 混合物密度”，α 仍不凝结。
6. **文献能做泵，但用的是另一套设置。** 泵空化主流是网格 CFD（MRF/滑移网格 + ZGB/Schnerr–Sauer + 压力进出口）；SPH 的泵/水轮机用旋转壁面 + 短瞬态/两相；自吸泵是空气-水两相（VOF/两相 SPH）。单相 p=0 自由面不是泵的模型。

---

## 1. 算例与运行设置

### 1.1 几何与 deck

- `cases/pump_v6_case/input.sphbin`：509,217 粒子；流体 205,476；刚性 0；壁面 303,741；dx=5 mm；`hsml=0.005`、`dt=5e-6`、`c0=48`。
- 几何生成：`cases/pump_v6_case/make_pump_v6.py`；关键尺寸：
  - 叶轮：闭式碗形，R2=0.100，b2=21 mm，6 片后弯叶片（β=26°，包角 91°），前/后盖板 8 mm；
  - 蜗壳：R3=0.105，宽 70 mm（`HW=0.035`），壁厚 18 mm，cutwater 间隙 8 mm；
  - eye：R=0.040；nut R=0.022；blade LE R=0.046；叶顶间隙 5 mm；
  - 吸水管：bore 60 mm，90° 弯（R=0.070）进 eye；
  - 回水管：bore 50 mm，`RET=((-0.125,0.12,0.28),(-0.49,0.12,-0.085))`。

### 1.2 运行

```
set SPH_ROTOR=0.02,0.20,-0.36,0,1,0,70
set SPH_ROTOR_TAG=-3
set SPH_WALL_BC=adami
set SPH_MAXSTEP=... & set SPH_OUTCADENCE=... & set SPH_OUT_F32=1
sph_cuda.exe input.sphbin --fp32
```

- 30 s checkpoint：`_local/rot/v6_cover70_10s_ckpt/v6_cover70_30s.chk`（step 6,000,000）。
- 本文的 0.25 s 对比均从该 checkpoint 续算，`SPH_OUTCADENCE=1000`（0.005 s/帧）。

---

## 2. 观测数据

### 2.1 54 s 原始帧（`v6_cover70_10s_ckpt/result10800`）

| 区域 | 粒子数 | p 中位数 | p=0 比例 |
|---|---:|---:|---:|
| 下池 | 122,221 | 3.49 kPa | 0% |
| 吸水管进口 | 351 | 3.59 kPa | 0% |
| 吸水管直段 | 2,230 | 3.64 kPa | 0% |
| eye R<0.045 | 171 | 0.38 kPa | **41.5%** |
| casing R<0.105 | 425 | 38.7 kPa | 14.1% |
| volute | 1,752 | 41.2 kPa | 3.1% |
| 泵区 R<0.20 | 2,580（初始 27,383） | 36.0 kPa | 7.7% |

- 全场 p 中位数 3.32 kPa；p99 39.0 kPa；p_max **2.15 MPa**。
- **8,899 / 205,476（4.3%）** 流体粒子在 3h 内没有流体邻居（0.5 s 时 6 个、10 s 时 93 个、54 s 时 8,899 个）。
- 78 个粒子 p>100 kPa；其中 46 个邻居数 ≤10。
- p_max 粒子：`(0.0464, 0.2218, -0.2419)`，0 个流体邻居、**88 个静态壁面邻居（itype=-2）**、离壁面 2.94 mm；53.90→54.00 s p 从 2.146→2.152 MPa（~58 kPa/s）。

### 2.2 质量审计（`_local/rot/mass_audit.csv`，29.5 s）

| 区域 | 0 s | 29.5 s | 变化 |
|---|---:|---:|---:|
| 下池 | 122,758 | 117,423 | −5,335 |
| 上池 | 46,859 | 79,170 | **+32,311** |
| 泵区 | 27,383 | 3,314 | **−24,069** |
| 吸水管 | 22,173 | 17,068 | −5,105 |
| 立管 | 19,475 | 14,808 | −4,667 |
| 回水 | 0 | 1,727 | +1,727 |

- 上池 +32k，泵/吸水管/立管 −34k：泵把自己的初始存水搬到了上池。
- **回水管是干的**：`make_pump_v6.py:615` 生成 `fluid_return.stl`，但 `:642-655` 的流体 parts 没有 `water_return`；`pipe_return` 只是壁（`seal=0`）。
- 回水口 `z=0.28`，上池初始水位 `U_LEVEL=0.16`：回水要等上池涨 0.12 m（约 12 L）才启动；泵流量 ~0.23 L/s，约 50 s，泵早已干。
- 回水管只解释长期水位/存量，**不解释 eye 的 p=0**；eye 的 p=0 是自由面边界。

---

## 3. 问题定位

### 3.1 eye p=0：1 atm 自由面，不是真空

`cuda/src/sph_kernels.cu`：
- `k_prepare`：`p = c0²(ρ−1000)`，`ρ<1000 → p=0`（历史 free-surface 截断）。
- p_vap 模式：`p = max(p_vap, c0²(ρ−ρ0))`；只对 `ρ<ρ0` 的液体生效。
- eye 的 171 个粒子 p50=0.38 kPa、41.5% p=0；这些是自由面/喷雾，ρ≈1000，p_vap 截断不改它们。

物理上：
- `p=0` 表压 = 101.3 kPa 绝对；
- 真空/汽腔界面应为 `p_vap≈2.3 kPa 绝对 = −99 kPa 表压`；
- 吸水管 3.6 kPa 表压 = 104.9 kPa 绝对；对 1 atm 空腔只有 3.6 kPa 驱动，对 p_vap 汽腔有 ~102 kPa；这是“真空压不下去”的直接原因。

### 3.2 壁面 BC / 穿透

- Adami/legacy 壁面分支的 ghost 压力可低于 0（`PR = p_i + ρ(g−a_w)·d`，无下限），`PM` 可为负，壁面会“吸”流体；`k_finalize_wall_p` 只把诊断输出截到 0，物理项没截。
- 没有防穿透项；54 s 的 2.15 MPa 粒子在静态蜗壳壁内，壁面 ghost 正压把它压住/压爆。
- 这解释了 p_max 尖峰和“孤儿粒子”的一部分；不是 eye 真空的主因。

### 3.3 密度地板 / 压力截断不一致

- `k_update_fluid`：`ρ<960` 时 `ρ=960`（旧版）；`k_prepare`：`ρ<1000 → p=0`。
- `p(960)=−92.2 kPa ≈ 9.1 kPa 绝对`，接近 p_vap；密度地板本来是张力/空化上限，但 p=0 截断把它作废。
- 动态 α 实验把 `rho_min` 降到 100–500，p_vap 平台在，但单密度下 α 不凝结（见 §4）。

### 3.4 几何

- 蜗壳宽 70 mm vs 叶轮出口 b2=21 mm（3.3× 突然扩张）；cutwater 间隙 8 mm；
- eye R=0.040、nut R=0.022、blade LE R=0.046：环形进口面积小，LE 离 eye 唇只有 6 mm，90° 弯后急转；
- 叶顶间隙 5 mm（R2 的 5%）；
- 这些会限制扬程/流量、诱发局部低压；但**不是** eye p=0 的直接原因，先修模型/边界，再修几何。

---

## 4. 已尝试的模型与结果

### 4.1 30 s checkpoint 续算 0.25 s（30.245 s）

| 方案 | pump 粒子 | casing | eye | eye p10 | 吸水管 vx |
|---|---:|---:|---:|---:|---:|
| baseline | 3,293 | 632 | 316 | 0 | 0.072 |
| p_vap clamp | 3,422 | 567 | 343 | −568 Pa | 0.073 |
| BC R<0.14，−99 kPa | 3,647 | 342 | 399 | −99 kPa | 0.168 |
| BC eye only，−99 kPa | 3,268 | 423 | 477 | −99 kPa | 0.099 |
| α static eye（ρ_cav=957） | 3,582 | 624 | 351 | −430 Pa | 0.073 |
| α static eye（ρ_cav=500） | 3,607 | 647 | 350 | −467 Pa | 0.074 |
| α static eye（ρ_cav=100） | 3,688 | 621 | 354 | −495 Pa | 0.074 |
| seed eye（ρ=100，几何） | 3,377 | 482 | 448 | −99 kPa | 0.077（峰值 0.189） |
| seed casing（ρ=100） | 3,692 | 464 | 448 | −99 kPa | 0.075（峰值 0.189） |

要点：
- **p_vap clamp 基本 no-op**：eye p10 只到 −0.5 kPa；泵区 +4%，吸水管不变。
- **BC 能“压真空”**（eye −99 kPa、吸水管 0.168），但加在整个泵区会抽空 casing（342）；收到 eye 仍让 casing 掉 33%。
- **α/seed 有 2.5× 吸入脉冲**（0.05 s 时 0.189），但 0.1–0.2 s 衰减回 0.077：静态 seed 是一次性体积/压力源，不会维持界面；casing 掉 23–27%。

### 4.2 动态 α（`Dα/Dt=(1−α)∇·v+(α_eq−α)/τ`，混合密度）

| 参数 | 配对演化 | 结果 |
|---|---|---|
| ρ_cav=100（10×），τ=0.2 ms | 19.73M → 20.57M → 35.84M（2k 步） | 发散 |
| ρ_cav=500（2×），τ=1 ms | 19.73M → 21.72M → 29.58M → 46.75M → 81.55M → 130.7M（3k 步） | 发散 |
| 变 h（cap 1.5，grid 0.0225）+ 动态 α（ρ_cav=300，τ=1 ms） | 19.73M → 20.57M → 30.56M → 41.87M → 101.8M → 323.7M（5k 步） | 发散 |

原因：
- 单密度 `rho` 被混合物密度覆盖，**液相压缩信息丢失**；
- α 源用混合物密度算 `p_l`（ρ=300 → −1.6 MPa），永远 `<p_vap`，α 永远 1，**不会凝结**；
- `p_vap` 负压一直吸引邻居，粒子成团；变 h 只让核支撑变大，反而给成团更多邻居。

### 4.3 变 h 实现（最小版）

- `h_i = h0·min(cap,(ρ0/ρ_i)^{1/3})`，`SPH_H_CAP`（默认 1.0；实验 1.5）；
- `sph_neigh`/`sph_neigh2` 用 `h_p` 算 `r2max`；`sph_cell` 用运行期 `d.cs`；
- 网格 cell=`3·h0·cap`（cap=1.5 → 0.0225 m；网格 40×17×44）；
- 流体 `k_pass1_fluid`/`k_pass2_fluid` 用每粒子 `invh`/`wcoe`/`eps2`；
- 结论：**变 h 是必要的，但不充分**；缺的是两密度（液相/混合物）和密度重初始化。

---

## 5. 文献与标准做法

### 5.1 泵的空化/性能

- 主流是**网格 CFD**：Fluent/CFX/OpenFOAM + MRF/滑移网格 + k-ω SST + ZGB/Schnerr–Sauer 空化 + 压力进口/流量出口；NPSH 曲线、扬程-流量曲线、空泡形态。
- SPH 的泵/水轮机工作：旋转壁面（Adami/DBP/one-sided Riemann）+ 短瞬态/两相；开边界 buffer（Tafuni et al. 2018）。
- 离心泵的 Lagrangian 粒子法：Sun et al. 2022, ASME J. Fluids Eng. 144(6):061105（SPH/MPS 家族；具体边界需看全文）。

### 5.2 自吸泵

- 自吸泵是**空气-水两相**问题（初始吸水管有空气、泵壳有水，吸气—排气—建压）；单相 p_vap 模型不能表示空气/气锁。
- 文献用 VOF/两相（interFoam、interPhaseChangeFoam）或两相 SPH；空气/水密度比 833，同分辨率空气粒子不可行（上池气空间 ~0.017 m³ → 1.3e8 个 5 mm 空气粒子）。

### 5.3 Zhang et al. 2022（用户提供的论文）

- Zhang, Zhu, Lyu, Hu, *An efficient and generalized solid boundary condition for SPH: Applications to multi-phase flow and fluid–structure interaction*, European Journal of Mechanics / B Fluids 94 (2022) 276–292；SPHinXsys。
- 可用部分：
  - **one-sided Riemann 固体边界**（Eq. 15–17）：无 dummy/外推，刚体/柔性、移动壁面；
  - **多相大密度比**（Riemann WCSPH、同 c、密度重初始化 Eq. 9/10）；
  - **penalty 防穿透**（Eq. 20–22）；
  - **多分辨率 FSI / dual time stepping**。
- 不能直接解决：进出口 p_in/p_out、泵的 3D 旋转刚体/几何/分辨率、自吸算例、表面张力。
- 结论：**方法参考，不是泵论文**；移植到这份 CUDA 代码是“周”级，不是一次 patch。

---

## 6. 建议

### 6.1 不要再做的事

- 不要在单相 `p=0` 自由面上继续加 α / 调 `p_vap` / 调 `rho_cav`；模型类别不对，结果是“no-op / 脉冲 / 发散”三选一。
- 不要把回水管当成 eye p=0 的主因；回水管是长期存量问题。
- 不要在固定 h、单密度上继续调动态 α；变 h 也不够。

### 6.2 推荐路线

**A. 两相自吸泵：用 SPHinXsys（论文的代码）**
- 已有 one-sided 固体边界、多相、密度重初始化、FSI；
- STL 导入泵几何；CPU/OpenMP；最快得到“SPH 两相自吸泵”；
- 代价：换代码栈、学习曲线。

**B. 在这份 CUDA 代码分阶段移植**
1. **Stage 1**：one-sided Riemann 固体边界 + penalty（单相泵性能；叶轮/蜗壳/壁面穿透）；
2. **Stage 2**：密度重初始化（Eq. 9/10；修自由面/孤儿密度）；
3. **Stage 3**：水-空气两相（空气 EOS/界面/算例）；
4. Stage 4：多分辨率/dual time stepping。

**C. 泵性能/设计：网格 CFD**
- Fluent/OpenFOAM：MRF/滑移网格 + 空化模型 + 压力进出口；NPSH/扬程-流量；
- 如果目标是泵的设计/优化，这条比 SPH 快、成熟。

### 6.3 泵的 SPH 标准设置（若继续 B）

- **满液**：泵壳、吸水管、排水管充满液体，不是 p=0 自由面；
- **压力边界**：吸入口 p_in、排出口 p_out（Tafuni 2018 buffer/ghost）；
- **旋转壁面**：one-sided Riemann / Adami / DBP；
- **空化**：p_vap + 体积分数/混合物（先单相性能，再空化）；
- **自吸**：最后加空气相（两相）；
- **几何/回路**：回水管充满/淹没、蜗壳/eye/叶顶间隙匹配。

---

## 7. 复现信息

### 7.1 运行目录

- `_local/rot/v6_cover70_10s_ckpt/`：54 s 原始帧、30/60 s checkpoint；
- `_local/tmp/pvap/`：
  - `build/Release/sph_cuda.exe`：fp32、hsml=0.005、dt=5e-6、c0=48；
  - `run_base`/`run_pvap`：新鲜 0.25 s A/B；
  - `resume_pvap`/`resume_bc`/`resume_bc_eye`/`resume_bc20`：30 s 续算；
  - `resume_seed_0.045`/`resume_seed_0.105`：α seed；
  - `resume_dyn_0.045`：动态 α（发散）；
  - `resume_varh`：变 h + 动态 α（发散）；
  - `ab.csv`/`ab.png`/`eye_bc_ab.png`/`seed2_ab.png`/`bc20_ab.png`。

### 7.2 环境变量（实验）

```
SPH_P_VAP=-99000
SPH_RHO_MIN=            # 自动 957.03（或 <= rho_cav）
SPH_RHO_CAV=100/300/500
SPH_CAV_ALPHA=1
SPH_CAV_SEED_R=0.045/0.105
SPH_CAV_TAU=2e-4/1e-3
SPH_CAV_BC=1
SPH_H_CAP=1.5
```

### 7.3 代码改动

- `cuda/src/sph.h`、`sph_kernels.cu`、`sph_host.cu`：p_vap/α/变 h/cavity BC/penalty 实验开关；
- 默认关闭（`SPH_P_VAP` 不设、`SPH_CAV_ALPHA` 不设、`SPH_H_CAP` 默认 1.0），不改变原行为；
- 这些实验未提交；本文档只记录问题与结论，不代表已验证的泵求解器。

---

## 8. 一句话

**SPH 能做泵；这份代码/算例目前是单相自由面，不是泵。** 继续在 `p=0` 自由面上加 α 不会得到自吸；正确路径是“满液泵 + 压力进出口”（性能/空化）或“空气-水两相”（自吸），壁面/密度按 Zhang 2022 的 one-sided 固体边界 + 密度重初始化来做。
