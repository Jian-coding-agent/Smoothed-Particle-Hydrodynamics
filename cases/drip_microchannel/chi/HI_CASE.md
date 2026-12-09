# 100 kPa 工况：柱塞驱动的缩放算例

正文的 CFD 工况是 100 kPa、流道 24.50 × 0.61 × 0.60 mm。重力水箱做不出 10 m 水头，
所以这里把 `chi.stl` 缩放到该尺寸，用**柱塞恒流**驱动，测进出口压差。

## 为什么需要第三个编译版本

100 kPa 下流速 ~0.5–3 m/s，声速要 ≥10 倍流速，否则 p = c₀²Δρ 会算成"可压缩"。
`cuda\build_hi.bat`：`hsml=1e-4  dt=3e-7  c0=120`（100 kPa 对应 Δρ/ρ = 0.7%）。
和 `build_micro`（c0=12）是两个不同的量级，别混用。

## 建例

```bat
python cases\drip_microchannel\chi\make_scaled.py --speed 0.05
:: 变体：--depth 0.40e-3 / --width 0.507e-3 / --length 18e-3
:: 产物 hi_deck.sphbin（dt=3e-7 写在头里）
```

- 水道：`chi.stl` 按 L×W×D 缩放（基准 24.5 / 0.61 / 0.60 mm），0.1 mm 体素化 → 8 718 格
- 进水：2 × 2 × 8 mm 柱塞腔，柱塞板 3 层厚、给定速度
- 出水：**敞开**（自由出流），下面 6 × 5 mm 的接水盘，不填水
- 粒子：流体 43 998 + 壁面 120 331 + 柱塞 1 323 = 165 652

跑法：`build_hi\sph_cuda.exe deck.sphbin --fp32`
加 `SPH_ETA=0,0  SPH_NU=1e-6  SPH_WALL_BC=adami  SPH_GRID_MARGIN=0.002  SPH_OUT_F32=1`，
120 000 步（36 ms）约 3.5 分钟。

## 两个坑（都是出口边界）

1. 集水盘满水加盖 → 整条流路成封闭容器，柱塞一推压力飙到 900 kPa 也不流。
2. 集水盘虽开口但太小（3×3×3 mm）→ 排水跟不上，同样憋压（570 kPa 持续上涨）。
改为敞开自由出流后压差才回到百 kPa 量级。

## 结果（同一柱塞速度 Q = 200 µL/s，同时长 34.5 ms）

| 算例 | 深度 D | Δp [kPa] | K = 2Δp/(ρU²) | 100 kPa 下 Q |
|---|---:|---:|---:|---:|
| 基准 | 0.60 mm | 132 | 744 | 0.22 mL/s（0.8 L/h） |
| 浅 | 0.40 mm | 388 | 2 552 | 0.076 mL/s |

- 同流量下浅流道压差是基准的 **2.94 倍**；折算到同一 100 kPa，浅流道流量低 **42%**。
  正文深度平均模型给的是 **−33%**，同号、同量级。
- K ≈ 744 说明这条 8 齿水道比同截面光滑方管（K ≈ 1–2）阻力大约两个半量级——
  这正是迷宫流道该有的样子。
- 0.8 L/h @ 100 kPa 是合理的滴头流量量级。

## 还没到位的

- 36 ms 时压差仍在缓慢上涨（每 10 ms 约 +10%），未完全稳态；要稳态得跑到 ~80 ms。
- 浅流道只有 4 个粒子跨深度，阻力被高估，−42% 比真实值偏大。
- 断面通量估计有 ±30% 偏差（薄层估算法在格点边界会多算一层），流量以柱塞给定值
  Q = U_p × 4 mm² 为准。
- 只做了基准和浅两个几何；窄/宽/深还没跑（每个约 3.5 分钟）。

## 视频

**3D（three.js 渲染器 1.0.0，推荐）**：`figs/hi3d_base.mp4`、`figs/hi3d_shallow.mp4`，
23 帧 / 8 fps / 1600×900，按压力着色。

```bat
:: 1. 只保留流体行（丢掉壁面），否则 `--keep auto` 会把壁面也画出来
python cases\filter_frames.py _runs\hi_base2 _runs\hi3d_frames _runs\hi_base2\deck.sphbin
:: 2. 按空间裁剪到水道（不然飞散的液滴会把相机视野拉飞）
python _runs\filt_box.py _runs\hi3d_frames _runs\hi3d_chan 0 0.0252 -0.0012 0.0012 -0.0001 0.001
:: 3. 渲染 + 编码
python tools\threejs-video\make_video.py run --src _runs\hi3d_chan --out _runs\hi3d_shots ^
  --from 1 --to 23 --w 1600 --h 900 --keep auto ^
  --box 0.0,-0.00075,-0.0001,0.0245,0.00075,0.00075 ^
  --radius 0.034 --focus 0.01225,0,0.0003 --theta 0.25 --phi 0.42 --size 3 ^
  --range manual --vmin 20000 --vmax 135000 --cmap turbo --val p_Pa --fps 8 ^
  --video cases\drip_microchannel\figs\hi3d_base.mp4
```

坑：无头 Chrome 在 DSH 沙箱里起不来（crashpad/ProcessSingleton 被拒），要放宽文件策略；
`--radius` 默认值不随模型缩放，毫米级算例必须显式给；`--resume` 默认开，改了色标要
加 `--no-resume`，否则会复用旧 PNG。

**2D 平面（matplotlib，备用）**：`figs/hi_flow.mp4`（23 帧，8 fps，2.9 s）由 `anim_hi.py` 生成：

```bat
python cases\drip_microchannel\chi\anim_hi.py --out cases\drip_microchannel\figs\hi_flow.mp4 ^
       _runs\hi_base2:base_D0.60 _runs\hi_shallow:shallow_D0.40
```

x-y 平面、按流向速度着色（y 方向拉伸约 20 倍，否则 0.6 mm 宽的水道就是一根头发丝）。
左边基准、右边浅流道，同一时间轴，可以直接看几何变化对速度场的影响。前 5 帧是柱塞
启动的过渡段。