# 小型水轮机算例（Pelton，turbine_case）

三维 SPH 求解器（`cuda/`）的一个"小算例"：头部水箱 + 水平射流冲击转轮的小型
Pelton（冲击式）水轮机。转轮由 `SPH_ROTOR` 以恒定转速预设旋转（相当于并网恒速
工况），流体的反作用扭矩（= 主轴扭矩）每步窗口打印，轴功率 = ω·T。

## 设计图纸来源

| 来源 | 内容 |
|---|---|
| [Nigussie, Engeda, Dribssa (2017)，DOI 10.1155/2017/3030217（CC-BY 开放获取）](https://doi.org/10.1155/2017/3030217) | 微型水电 Pelton 转轮设计/建模/CFD：站址净水头 H=47.5 m、流量 Q=0.14 m³/s，按 Thake (2000) 准则设计 |
| [Thake, The Micro-hydro Pelton Turbine Manual](https://www5.unitn.it/Biblioteca/it/Web/EngibankFile/3720723.pdf) | Pelton 设计准则（射流速度系数、速比 φ=u/v1、斗数、斗宽） |
| [SEIAPI, Micro Hydropower System Design Guidelines](https://www.seiapi.com/wp-content/uploads/2022/02/Micro-Hydropower-System-Design-Guideline-V1_compressed-100620.pdf) | 微型水电总体设计指南（含 Pelton/斜击式图纸） |

## 缩放设计（按上述准则，缩到实验室尺度）

- 分辨率 0.005 m（`SPH_HSML=0.005`、`SPH_DT=5e-6`，x-z 平面内流动，y 向薄板）；
- **水头**：水箱水柱 0.83 m → 射流 v₁ = C_v·√(2gH) = 0.97·√(2·9.81·0.83) ≈ **3.9 m/s**；
- **喷嘴**：0.02 m 高 × 0.03 m 板厚，位于水箱右壁底部（z=−0.02…0.00）；
- **转轮**（itype −3）：节圆 D=0.30 m、轮毂 R=0.115 m、**18 个直叶片斗**
  （厚 0.025 m、R=0.125–0.175，Pelton 双杯斗简化为直板，便于体素化）；
- **速比**：φ = u/v₁ = 0.46 → u = 1.80 m/s → ω = 2u/D = **12.0 rad/s ≈ 115 rpm**
  （绕 +y 轴取 −12.0，使轮底沿 +x 逃离射流）；
- 全 deck 377,235 粒子（流体 25,900、壁面 351,335、转轮 13,745）。

## 构建与运行

```bat
:: 1) 细分辨率求解器（hsml=0.005, dt=5e-6）
cmd /c _local\vid\build-fine.bat

:: 2) 生成 deck（调用 tools/geom2deck，见 case.json / geom/*.stl）
python cases\turbine_case\make_turbine.py

:: 3) 跑 0.5 s（100000 步，~0.5 ms/步 → 约 50 s）
cd cases\turbine_case
set SPH_ROTOR=0.20,0.03,0.15,0,1,0,-12.0
set SPH_ROTOR_TAG=-3
set SPH_MAXSTEP=100000
set SPH_OUTCADENCE=500
set SPH_OUT_F32=1
set SPH_STEPTIME=1
..\..\_local\vid\build-fine\sph_cuda.exe input.sphbin --fp32
```

时间点参考：射流 t≈0.08 s（16,000 步）到达转轮；水箱 4.0 L 水按
Q = v₁·(0.02×0.03) ≈ 2.4 L/s 泄空约 1.7 s。输出 `result<N>.sphbin` 和
`[rotor] mean torque=... power=...`（N·m / W，500 步窗口均值）。

## 求解器为此新增的机制（`cuda/src`，与水泵算例共用）

1. `SPH_ROTOR` + `SPH_ROTOR_TAG`：每步对 itype==tag 的壁面粒子执行
   `v = ω×(x−c)` 刚体旋转，**并同步旋转其表面法向**（`vecn = R(ωt)·vecn₀`）——
   否则镜像边界用的是初始朝向的法向，转动后切向驱动完全失效；
2. 壁面镜像项使用壁面相对速度 `UL = −((v_i−v_q)·n)`（壁面静止时逐字节不变）；
3. 转子扭矩按牛顿第三定律从流体-壁面配对累积，窗口归约打印。

限制：仅单卡路径（`SPH_RANKS` 下直接拒绝）、不支持断点续算；重力沿 −z，
所以几何必须让水头沿 z 方向（本算例的 x-z 平面布置即为此）。

## 已知事项

- 射流在 0.32 m 的自由飞行段会因离散而略微发散，属正常；
- 斗为直板简化（无双杯分流脊），扭矩偏小、飞溅偏大；换弧形斗需重做 STL；
- p 色标的尖峰来自窄缝挤压的个别粒子（与溃坝算例同类伪值），用 p99 汇报。
