# 小型水轮机 v2 —— 带进出水口、自由转轮（从静止→转动→静止）

对 `turbine_case` 的升级版，按"从静止到动再到静止 + 计算域带入水口和出水口"的要求：

- **入水口**：上游水池右壁底部的进水槽（z=−0.04…−0.01，0.03 m 高）；
- **出水口**：转轮下游竖墙上的出水槽（z=−0.04…0.01，0.05 m 高），排入下游水池；
- **自由转轮**：不再预设恒速——转轮**从静止**被射流冲起来（刚体积分
  `dω/dt = (T − μ·ω)/I`，T 是每步实测的流体扭矩、I 从 deck 自动算出、
  μ=0.004 N·m·s/rad 是轴承摩擦），上游水位降到与下游持平后流动停息，
  转轮靠摩擦**滑行停下**，整个事件自然结束。

## 布局（x-z 平面，y 向薄板；重力 −z）

```
上游水池(左) ─入水口→ 渠道 → 转轮 → 出水口→ 下游水池(右)
  水面 z=0.80                                    水面从 0 开始涨
```

- 域 1.15 × 0.95 m；上游水柱 0.83 m → 射流 v₁≈3.9 m/s；
- 转轮（itype −3）：节圆 D=0.30 m、18 直板斗、中心 (0.18, 0.15)，初始 ω=0；
- 全 deck 515,405 粒子（流体 45,945、壁面 469,460、转轮 13,715）。

## 运行

```bat
python cases\turbine_v2_case\make_turbine_v2.py

cd cases\turbine_v2_case
set SPH_ROTOR=0.18,0.03,0.15,0,1,0,0     rem omega 字段 = 初速（0 = 从静止）
set SPH_ROTOR_FREE=1                      rem 自由转轮：刚体积分
set SPH_ROTOR_FRICTION=0.004              rem 轴承摩擦 N*m*s/rad
set SPH_ROTOR_TAG=-3
set SPH_MAXSTEP=3000000                   rem 15 s
set SPH_OUTCADENCE=2000                   rem 0.01 s/帧 → 1500 帧
set SPH_OUT_F32=1
set SPH_STEPTIME=1
..\..\_local\vid\build-fine2\sph_cuda.exe input.sphbin --fp32
```

日志每 500 步打印 `[rotor] omega=... mean torque=... power=...`（ω 从 0 被射流
推到负值、功率为正 = 提取），末段 ω 随水头衰减并靠摩擦回到 0。

## 求解器新增机制（与 turbine_case 共用 `SPH_ROTOR` 基础设施）

- `SPH_ROTOR_FREE=1`：`k_rotor_v` 接收 (θ, ω) 参数；宿主每步用实测扭矩做
  刚体积分，θ 累积（法向同步旋转）；`SPH_ROTOR` 的 omega 字段变成**初速**。
- 转动惯量：deck 里 itype==tag 的粒子按 `I = Σ m·|a×(x−c)|²` 自动求；
  `SPH_ROTOR_INERTIA` 可覆盖。
- 限制：自由模式**不支持断点续算**（SPHCHK 头没有空余字段存 ω/θ）——
  15 s 演示直接跑；要长跑需先给 checkpoint 加这两个字段。

## 验证

- 60000 步烟雾测试：ω 从 0 起步，射流 ~0.14 s 到达后单调加速至 −0.17 rad/s
  （0.3 s 时，仍加速中），提取功率为正 ✓；静压 p99≈ρgh ✓；
- 15 s 全程（3,000,000 步）长跑进行中；跑完用 `cases/filter_frames.py` +
  `tools/threejs-video` 出片（同 turbine_case 流程）。
