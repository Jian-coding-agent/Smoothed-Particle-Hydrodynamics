# 滴灌微水道计算案例（drip-irrigation micro-channel）

0.8 mm × 0.8 mm × 12 mm 的方形微水道，上游 2 mm × 2 mm 进水腔（初始水头 12 mm），
重力驱动，下游敞口排入干集水池。粒子间距 0.1 mm——断面 8 个粒子间距，这是 SPH 做
毫米级水道时现实的分辨率下限。

**结论先说**：这个算例能跑、稳定、物理图像正确（静压水柱、水道内线性压降、近抛物线
流速剖面、层流 Q–h 线性关系）。但在 8 个粒子跨断面这个分辨率下，**流量的绝对值有
±40% 的不确定度**，来源是壁面剪切/壁面位置的半个粒子间距效应——两个可选的壁面条件
把理想方管解夹在中间（0.68 倍和 1.57 倍）。要把微水道当定量工具，断面需要 16~20 个
粒子。详见第 6 节。

![流场](figs/field_adami.png)

## 1. 算的是什么

| 量 | 值 |
|---|---|
| 水道 | 0.8 × 0.8 mm 方管，长 12 mm（x = 2.5 … 14.5 mm） |
| 进水腔 | 2.0 × 2.0 mm，水深 12 mm（x, y = 0 … 2 mm） |
| 集水池 | 5 × 4 mm，干池，池底 z = 0 |
| 粒子间距 / 光滑长度 | 0.1 mm / 0.1 mm |
| 初始水头 | 12 mm（≈ 118 Pa） |
| 流体 | 水，ρ = 1000 kg/m³，ν = 1e-6 m²/s，μ = 1e-3 Pa·s |
| 粒子数 | 流体 63 162，壁面 123 956，合计 187 118 |
| 时间步 | 2 × 10⁻⁶ s（声速 12 m/s，CFL = 0.24） |
| 运行 | 2×10⁵ 步 = 0.4 s，RTX 5080 fp32 约 2.0 ms/步，约 7 分钟 |

水头从 12 mm 泄到约 6.5 mm，流量从 70 µL/s 降到 52 µL/s（Re = 88 → 65），相当于
0.25 → 0.19 L/h。**水道是滴头的"元件"而不是整只滴头**：真实滴头在 10 m 水头下
2 L/h，靠的是 0.3~1 m 长的迷宫流道把阻力做上去；这条直水道要想过 2 L/h 只需要
50~70 mm 水头，说明直水道本身阻力很小。

## 2. 为什么必须单独编一个"微尺度"求解器

`SPH_HSML`、`SPH_DT`、`SPH_C0` 是编译期常量（`cuda/src/sph.h`），deck 头里记的
hsml/dt 必须和它们一致，否则求解器拒绝读取。0.1 mm 间距需要：

```
SPH_HSML = 1.0e-4 m
SPH_DT   = 2.0e-6 s     CFL = c0·dt/hsml = 0.24
SPH_C0   = 12 m/s        参考值 48 m/s 在这个尺度下要求 dt = 5e-7
```

声速从 48 降到 12 的代价是密度可压缩性变大：p = c0²(ρ−ρ0)，200 Pa 对应
Δρ/ρ = 200/144/1000 = 0.14%，仍然可接受。构建脚本：

```bat
cuda\build_micro.bat        :: 生成 cuda\build_micro\sph_cuda.exe，不动 build\
```

## 3. 为什么必须关掉人工黏性

参考解里成对黏性系数取自 `1.cpp`：

```
if(|SurFD| < 2.5) eta = 1e-3  (近自由面 / 壁面)
else              eta = 2e-5  (体相)
```

这是给米级溃坝/闸门算例标定的**数值黏性**。水的 ν 是 1e-6——体相就大 20 倍，
壁面附近大 1000 倍。在 0.1 mm 间距下，它会把微水道彻底"糊住"。实测：同一个 deck、
同一水头，保留默认人工黏性时 t = 0.035 s 的流量只有 **3 µL/s**（还在继续往下掉），
而关掉人工黏性、只留物理黏性是 **110 µL/s**——差 37 倍，也就是几乎不流。

为此新增了一个开关（默认值不变）：

```bat
set SPH_ETA=0,0          :: 成对人工黏性 = 0
set SPH_NU=1e-6          :: 只保留物理黏性（Shao & Lo 拉普拉斯形式）
```

`SPH_ETA` 不设时仍是 2e-5 / 1e-3。在同一套源码上分别用"不设"和"设成 2e-5,1e-3"
跑 10 步，流体粒子块的结果**逐字节相同**（整文件只差在壁面 p 诊断的 atomicAdd 顺序），
说明开关本身不改变参考路径。

## 4. 还有一个小改动：网格外扩边距

`finish_deck()` 里网格外扩量是 `cs + 0.02`（2 cm）。毫米级模型会被撑成
546 万个空网格单元，而单元排序每步都要过一遍。新增 `SPH_GRID_MARGIN`（默认 0.02，
即原值），微尺度算例用：

```bat
set SPH_GRID_MARGIN=0.002     :: 网格 84×32×59 = 15.8 万单元
```

## 5. 怎么跑

```bat
:: 1. 编译微尺度版本（首次）
cuda\build_micro.bat

:: 2. 生成 deck（约 20 MB，187 118 行）
python tools\geom2deck.py cases\drip_microchannel\case.json ^
       --sphbin cases\drip_microchannel\deck.sphbin --hsml 1e-4 --dt 2e-6

:: 3. 运行 + 后处理
powershell -ExecutionPolicy Bypass -File cases\drip_microchannel\run.ps1
```

`run.ps1` 默认 `-WallBC adami -Steps 200000 -Precision fp32 -Nu 1e-6 -Eta 0`，
产物在 `_runs\drip_adami\`。手工跑等价于：

```bat
cd _runs\drip_adami
set SPH_MAXSTEP=200000 & set SPH_OUTCADENCE=2500 & set SPH_OUT_F32=1
set SPH_ETA=0,0 & set SPH_NU=1e-6 & set SPH_GRID_MARGIN=0.002 & set SPH_WALL_BC=adami
cuda\build_micro\sph_cuda.exe deck.sphbin --fp32
python cases\drip_microchannel\post.py . --discard 0.12 --png profile.png
```

后处理只用 numpy/matplotlib：`post.py`（时程、压降、剖面、Q 对比）、
`compare.py`（两种壁面条件对比）、`viz.py`（流场切片）。

### 在 Qt 前处理器里看几何

```bat
tools\preprocessor\build\bin\sph_preprocessor.exe --case cases\drip_microchannel\case.json
:: 或者：tools\preprocessor\run.bat（默认打开 8 孔闸门 workspace，再手动 打开 → 选本 case.json）
:: 只要图不看界面：加 --screenshot out.png --size 1600x980 --delay 3000
```

界面里 15 个部件（2 个流体 + 13 个刚性壁面）、粒子总数 187 118，和
`geom2deck.py` 生成的一致。底部那条橙色提示"间距 0.0001 m 与编译期 hsml 不同"
是预期的——这个间距要用 `cuda\build_micro.bat` 编出来的求解器，deck 也要用
`--hsml 1e-4 --dt 2e-6` 生成，不能用默认 build。

> Qt 预览的缩放上限原本是 6 000 px/m（按米级算例定的），毫米级模型只能显示到
> 十分之一大小；已把 `preview3d.cpp` 里的三个 clamp 放宽到 2×10⁵，重新编译后
> 12 mm 的水柱正好占满视口。

## 6. 结果与精度

![壁面对比](figs/wallbc.png)

**(a) 流速剖面**（时间平均，t > 0.15 s）。`adami` 的核部基本贴合方管解析抛物线，
`u_max/u_mean = 1.99`（解析值 2.096）；但第一排流体粒子仍在滑动：壁面处
`u/u_mean = 0.39`（解析值 0）。`legacy` 镜面条件滑得更厉害（0.77），剖面几乎是平推流。

**(b) 流量特性**。同一水头 h = 6.45 mm 下：

| 壁面条件 | Q [µL/s] | 按水头比 Q/Q(h) | 按实测压降比 Q/Q(dp/dx) |
|---|---:|---:|---:|
| 理想方管（解析） | 75.8 | 1.00 | 1.00 |
| `adami`（2v_w − v_i 虚像） | 51.7 | 0.68 | 0.76 |
| `legacy`（镜面，v_g = v_w） | 119.0 | 1.57 | 1.99 |

两个基准不同：按水头算要把进口收缩损失（约 10% 水头）也算在理想值里，所以比值更低；
按实测 `dp/dx` 比只考摩擦，是纯黏性验证。理想方管用 `Q = C a⁴ (dp/dx)/μ`，
`C = 0.035144`（方管级数解，脚本里现算）。

**(c) 其他量**。进水腔底部压力 63.2 Pa 对比静压 63.8 Pa（水柱成立）；水道内
p(x) 从 3 mm 处的 55 Pa 线性降到 13.5 mm 处的 6.9 Pa（4.6 Pa/mm）。

![时程](figs/history_adami.png)

动画（0.4 s，80 帧，x–z 切片，压力着色）：[`figs/flow_adami.mp4`](figs/flow_adami.mp4)，
由 `anim.py` 生成。

### 误差从哪来

- 半个粒子间距的壁面位置。粒子只铺到名义壁面，真实无滑移面落在壁面粒子中心上，
  两者差 0.5·dp = 0.05 mm。方管 Q ∝ a⁴：0.8 mm 与 0.9 mm 差 1.6 倍，与 1.0 mm
  差 2.4 倍。这是 8 个粒子跨断面的根本限制，不是一个开关能修的。
- 壁面黏性外推方式。`legacy` 的虚像速度取壁面速度，等效力臂只有 `adami` 的一半，
  于是流量大 2.3 倍。两者把真解夹在中间。
- 压力场噪声 ±10 Pa 量级（c0 = 12 时 p = 144·Δρ），单帧 dp/dx 有 ±20% 抖动，
  必须对时间平均或对全断面做最小二乘拟合（`post.py` 用的是后者）。

### 想更准怎么办

1. **断面 16~20 个粒子**（dp = 0.05~0.04 mm，粒子数 8~16 倍，单步 10~30 ms）。
   壁面位置的不确定度随之降到 3%，Q 的不确定度到 ±10% 量级。
2. **用 `SPH_WALL_BC=adami`**，它对无滑移的外推是正确的；`legacy` 在微尺度下等效滑移。
3. **报告等效水力宽度**而不是名义宽度，或者干脆用同一个后处理从"实测剖面"反推
   无滑移面位置。
4. 真要做滴头，还需要把迷宫齿、压力补偿结构、堵塞/颗粒带进来——本算例只覆盖
   直水道这一元件。
5. 还没做完的验证：把 ν 加倍看 Q 是否按 1/ν 变化（判断数值耗散占多大比重）。
   这一步必须跑完启动段才有意义——ν 加倍后 a²/ν 也加倍，0.4 s 的算例不够长。

## 7. 文件

| 文件 | 作用 |
|---|---|
| `case.json` | 几何：水道、进水腔、集水池、壁面（全部对齐 0.1 mm 格点） |
| `deck.sphbin` | 生成的 deck（20 MB，可删可重生成） |
| `run.ps1` | 编译→生成→运行→后处理一条龙 |
| `post.py` | 流量、水头、压降、剖面、CSV/图 |
| `compare.py` | 两种壁面条件对比图 |
| `viz.py` | x–z 切片（压力）与断面（流速） |
| `figs/` | 本文用的图 |
| `../../cuda/build_micro.bat` | 微尺度编译（hsml/dt/c0） |
