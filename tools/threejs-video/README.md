# three.js 粒子动画渲染器 1.0.0

把求解器写出的 `result*.sphbin` 逐帧送进 three.js 点云查看器，用**无头 Chrome / Edge + WebGL** 截图，
再由 ffmpeg 编码成 mp4。整套东西只依赖 **Python 3.8+（标准库）**，不需要 Node、不需要 npm，
也不需要先把 `.sphbin` 转成 `.dat`。

```
result2000.sphbin ──► 本地 HTTP 帧服务（按批虚拟编号）──► 无头浏览器里的 three.js 查看器
                                                              │  CDP 截图
                                                              ▼
                                                    f2000.png … ──► ffmpeg ──► mp4
```

## 1. 目录

```
threejs-video-1.0.0/
  make_video.py          主程序（唯一需要的代码文件）
  viewer/                查看器：index.html + app.js + three.min.js（r149，本地）
  make-video.bat         Windows 入口（自动找 py -3 / python）
  doctor.bat             环境自检：浏览器 / GPU / ffmpeg
  selftest.bat           内置 3 帧小数据跑完整链路（不碰真实算例）
  examples/
    8hole-gate.bat       3.7M 8 孔闸门 1080p 示例
    large-deck-4k.bat    16M 级别：4K 超采样 → 1080p 示例
  README.md              本文件
  LICENSE-three.txt      three.js 的 MIT 许可
  VERSION
```

## 2. 环境要求

| 项 | 要求 | 说明 |
|---|---|---|
| 系统 | Windows 10/11（Linux/macOS 也能跑） | 已在 Windows 11 + RTX 5080 上验证 |
| Python | 3.8+，**64 位** | 只用标准库；32 位 Python 处理 16M 帧会内存不够 |
| 浏览器 | Chrome 或 Edge 112+ | 自动探测常见安装路径，也可 `--chrome` 指定 |
| GPU | 推荐 NVIDIA + 驱动自带的 Vulkan | 无显卡也能跑，会自动回落 SwiftShader（慢 5–10 倍） |
| ffmpeg | 可选，只有直接出 mp4 需要 | 可用 `--ffmpeg` 指定，或放到包内 `ffmpeg\bin\` |

不需要：Node.js、npm、ffmpeg 的第三方滤镜、管理员权限、联网。

## 3. 三步跑通

**第一步：自检**

```bat
doctor.bat
```

重点看第 `[4]` 项：

```
  GPU 预设: vulkan
  渲染器  : ANGLE (NVIDIA, Vulkan 1.4.341 (NVIDIA GeForce RTX 5080 ...), NVIDIA)
  OK  硬件渲染
```

如果这里显示 `SwiftShader` / `Microsoft Basic Render Driver`，说明无头浏览器在软件渲染，
先解决显卡驱动 / Vulkan，再往下走（否则慢 5–10 倍）。

**第二步：内置小数据自检**

```bat
selftest.bat
```

它会在临时目录造 3 帧 96k 点的小数据，出 3 张 png、编一个 mp4，约 30 秒。
看到 `自检通过` 就说明浏览器、GPU、ffmpeg 整条链路都是通的。

**第三步：真实算例**

```bat
make-video.bat run --src D:\runs\run_30s --out D:\shots\8hole --video D:\shots\8hole.mp4
```

先只跑 2 帧确认画面和机位：

```bat
make-video.bat run --src D:\runs\run_30s --out D:\shots\test --video D:\shots\test.mp4 --from 2000 --to 2001
```

## 4. 16M 级算例推荐命令

16M 帧的 `result*.sphbin`（float32）单帧约 256 MB。默认值已经会按单帧大小自动压批，
但仍建议显式写清楚。**如果求解器输出的是 float64（单帧 512 MB），把 `--batch` 降到 2。**

```bat
make-video.bat run ^
  --src  D:\runs\run_16m ^
  --out  D:\shots\16m ^
  --video D:\shots\16m-60fps.mp4 ^
  --batch 4 --mem 4 ^
  --keep auto ^
  --w 1920 --h 1080 --dpr 2 --size 3.2 ^
  --theta 3.62 --phi 1.26 --radius 7.5 ^
  --range manual --vmin -5000 --vmax 5000 ^
  --box -0.03,-0.03,-0.03,3.60,3.34,1.00 ^
  --fps 60 --crf 10
```

这些参数的含义：

- `--batch 4 --mem 4`：一个浏览器实例一次只装 4 帧（4 × 256 MB 左右），`--mem` 是自动批大小的预算。
- `--keep auto`：读 `.sphbin` 头里的 `ntotal + solnum`，只渲染**流体 + 固体**，丢掉壁面点。
  16M 里壁面常常占 1/4–1/3，这一项直接省掉这部分渲染和传输。
- `--dpr 2`：在 1920×1080 的窗口里用 2 倍设备像素渲染（实际截图 3840×2160），
  编码时自动 lanczos 缩到 1080p。这是解决"1080p 直渲有摩尔纹、点阵糊"的正解，
  比单纯加大点径好。`--size 3.2` 在 dpr=2 下等效于 1080p 的 6.4 点径。
- `--vmin/--vmax`：色标钉死。不给的话默认 `--range auto`（用第一批的 1–99% 分位），
  对 16M 这种量级也够用，但想要和参考视频一致的观感就手动给。
- `--box`：钉住计算域边框和相机取景，避免粒子漏出时画面跟着漂。

速度参考（同一台 RTX 5080、Edge 157、Vulkan）：

| 数据 | 点数（keep 后） | 1080p 每帧 |
|---|---:|---:|
| 3.7M 8 孔闸门 | 2.80M | 0.25–0.27 s |
| 11.7M 新 deck | 6.38M | 0.24–0.26 s |
| 16M（预计） | 8–11M | 0.4–0.8 s |

4000 帧大约 30–60 分钟渲染 + 1 分钟编码。旧的 WARP 链路是 ~4.5 s/帧，GPU 打开后是 ~0.5 s/帧，
这个工具在同样的 Vulkan 下再快约一倍（省掉了每批硬链接、.dat 转换和 Node 启动）。

注意磁盘：`--dpr 2` 的 PNG 是 3840×2160，单张 2–3 MB，4000 帧约 **9–12 GB**。
出完 mp4 后这些帧可以删掉；想保留就预留空间。1080p 直出则只有 0.3–0.7 MB/张。

## 5. 参数速查

### 数据与批次

| 参数 | 默认 | 说明 |
|---|---|---|
| `--src` | 必填 | 含 `result*.sphbin` 的目录 |
| `--out` | 必填 | PNG 输出目录，文件名 `f<帧号>.png`（至少 4 位） |
| `--fmt` | `sphbin` | `sphbin` 或旧的 `dat` |
| `--from` / `--to` | 全部 | 起始 / 结束帧号，**都含** |
| `--step` | 1 | 每隔几帧取一帧 |
| `--batch` | `auto` | 每批帧数；auto 按单帧大小和 `--mem` 算（2–60） |
| `--mem` | 2.0 | 每个浏览器实例的数据内存预算（GB） |
| `--workers` | 1 | 并行浏览器实例数，见第 8 节 |
| `--keep` | `auto` | 只渲染前 N 个粒子；auto = 头部 `ntotal+solnum`（流体+固体） |
| `--resume` / `--no-resume` | 开 | 跳过已存在的帧 / 全部覆盖 |

### 画面

| 参数 | 默认 | 说明 |
|---|---|---|
| `--w` `--h` | 1920 1080 | CSS 视口尺寸 |
| `--dpr` | 1 | 设备像素比；2 = 2 倍超采样 |
| `--size` | `auto` | 点径（CSS px）；auto 时查看器对 >60 万点用 2.4 |
| `--theta` `--phi` `--radius` | 自动 | 相机方位角 / 极角 / 距离（弧度） |
| `--focus` | 空 | 相机目标 `x,y,z`（数据坐标） |
| `--box` | 空 | 边框 `x0,y0,z0,x1,y1,z1`，同时固定取景 |
| `--ax` | `x(m),y(m),z(m)` | 三个轴标题 |
| `--val` | `p` | 色标标题 |
| `--cmap` | `rainbow` | rainbow / turbo / jet / viridis / coolwarm / gray |
| `--reverse` | 关 | 反转色标 |
| `--hide-triad` | 关 | 隐藏右上角坐标三面体 |
| `--no-legend` | 关 | 隐藏右下角色标 |

### 色标

| 参数 | 说明 |
|---|---|
| `--range auto` | 默认。第一批加载后取 1–99% 分位，写进 `render-state.json`，后续批次和续渲沿用 |
| `--range manual --vmin V --vmax V` | 最稳，跨批完全一致；参考视频常用 `-5000 … 5000` |
| `--range frame` | 每帧各自缩放（会闪） |
| `--range global` | 每**批**各自统计（跨批可能跳） |

### 浏览器 / 调试

| 参数 | 默认 | 说明 |
|---|---|---|
| `--chrome` | 自动 | 浏览器 exe 路径 |
| `--gpu` | `auto` | `vulkan` / `d3d11` / `gl` / `default` / `software`；auto 会逐个试到不回落软件渲染 |
| `--headed` | 关 | 显示浏览器窗口，调试机位用 |
| `--port` | 0 | 本地帧服务端口；0 = 自动 |
| `--settle` | 60 | 每帧截图前额外等待毫秒 |
| `--ready-timeout` | 900 | 等查看器加载完的秒数 |
| `--shot-timeout` | 180 | 单张截图超时 |
| `--retries` | 1 | 整批失败后重启浏览器重试次数 |
| `--keep-temp` | 关 | 保留 Chrome profile 和日志 |

### 编码

| 参数 | 默认 | 说明 |
|---|---|---|
| `--video` | `<out>.mp4` | 输出文件 |
| `--fps` | 60 | 输出帧率；做慢放就调小（例如 240 帧配 12 fps = 20 s） |
| `--crf` | 10 | x264 质量，越小越清晰越大 |
| `--preset` | `slow` | x264 preset |
| `--scale` | `auto` | auto：截图大于 1080p 就 lanczos 缩到 1080p；也可 `none` / `1920:-2` / `W:H` |
| `--pix-fmt` | `yuv420p` | 兼容性最好；要极致可 `yuv444p`（很多播放器不认） |
| `--ffmpeg` | 自动 | ffmpeg 路径 |

### 子命令

| 子命令 | 作用 |
|---|---|
| `render` | 只出 PNG |
| `encode` | 只把已有 PNG 编成 mp4 |
| `run` | 出 PNG + 编码（推荐） |
| `doctor` | 自检 |
| `selftest` | 内置小数据全链路自检 |

## 6. 一致性与断点续渲

长片子最怕"批和批之间色标/机位跳一下"。工具的做法：

1. 第一批加载完，把 `--range auto` 算出的色标范围、以及 `fitCamera` 之后的机位
   （theta/phi/radius/target）写进输出目录的 `render-state.json`。
2. 后续每一批、以及中断后重跑，都读这个文件，先 `setRange` / `setTarget` 再截图。
3. 默认跳过已存在的 `f####.png`（`--no-resume` 覆盖）。某一批失败只重跑那一批。
4. 如果这次的分辨率 / dpr / 点径 / keep / box 和 `render-state.json` 里记录的不一样，会打印警告。

所以：**中断了直接原命令重跑**即可；想换参数重渲，换一个 `--out` 目录最干净。

## 7. 输出

- `f0000.png`、`f0001.png`…（帧号来自源文件，至少 4 位；10000 以上自动 5 位）
- `render-state.json`：色标范围、机位、渲染参数
- mp4：H.264 / yuv420p / `+faststart`，可直接拖进微信、PPT、浏览器

编码要求帧号连续。用 `--step 2` 取帧后不要直接编码（会报缺帧），需要的话自己按需要重编号。

## 8. 关于多卡并行

`--workers N` 会开 N 个独立浏览器实例并行处理不同批次。它主要重叠的是
**页面加载 / 二进制解析 / PNG 编码**这些 CPU 时间；WebGL 绘制仍然落在浏览器选中的那块 GPU 上。

Windows 没有给浏览器暴露"用第几张卡"的命令行开关，所以**不要把 `--workers 8` 当成 8 卡分摊**：
默认所有实例都会用同一块（通常是 GPU 0）。真要 8 卡各跑一份，需要容器 / 虚拟机级别的 GPU 隔离，
每个实例里跑 `--workers 1` 和不同的 `--from/--to`。单卡 5090/5080 已经能在 1080p 下
0.25 s/帧渲染 300–600 万点，通常瓶颈不在卡数。

`--workers` 的实用场景：帧很多、单帧很小（几十万点），或者 `--dpr 2` 下 PNG 编码占了大头。
这时 2–4 个 worker 通常有帮助（具体取决于 CPU 核数、内存带宽和显存）；再多会互相抢资源。

## 9. 常见问题

**Q: doctor 第 4 项显示 SwiftShader / Microsoft Basic Render Driver**
无头浏览器没用上显卡。依次检查：NVIDIA 驱动是否正常、`nvidia-smi` 是否能看到卡、
是否在远程桌面/虚拟机里（远程桌面会限制 GPU）、`--gpu d3d11` 或 `--gpu gl` 是否更好。
`--gpu software` 是强制软件渲染，只用来确认链路，不要拿它出长片。

**Q: 浏览器启动即退出，日志里 `Access is denied` / `Lock file can not be created`**
多半是 profile 目录没有写权限，或者被杀毒软件/沙箱挡住。工具默认把 profile 放在
`<out>\.threejs-video\chrome`；输出目录在网盘上时，用环境变量指到本地盘：

```bat
set THREEJS_VIDEO_PROFILE_DIR=C:\temp\tjv-profile
```

**Q: 16M 跑着跑着 `Array buffer allocation failed`**
批太大。把 `--batch` 降到 2–4，或 `--mem 2`。工具默认按单帧大小自动算，一般不会触发；
手动把 `--batch` 写得很大才会。

**Q: 画面里壁面点太多、太卡**
`--keep auto` 已经会丢掉壁面；如果 header 里 `ntotal/solnum` 是 0（老结果文件），
用 `--keep N` 手动给（N = 流体数 + 固体数）。

**Q: 点太小/太大、画面糊**
点径按 dpr 自动放大；`--dpr 2` 时 `--size 3.2` 等效 1080p 的 6.4。1080p 直渲出现摩尔纹
就上 `--dpr 2`，不要靠加大点径硬盖。

**Q: 中文路径 / 中文输出名**
Python 和 Chrome 都支持。旧 PowerShell 链路里"URL 里的中文目录被 cmd 吃掉 `%`"、
"UTF-8 无 BOM 被 GBK 读"的坑在这个工具里不存在（不经过 cmd 拼 URL，文件名由 Python 写）。

**Q: 只想要 PNG，不想装 ffmpeg**
`render` 子命令完全不需要 ffmpeg。

**Q: 端口被占用**
`--port 0`（默认）会自动挑空闲端口；浏览器调试端口也是自动挑的。

## 10. 和旧链路的关系

| 旧（`_local/vid` + `_local/case8hole`） | 新 |
|---|---|
| `conv*.ps1` 把 `result*.sphbin` 转 `.dat`（20 GB+） | 不需要，直接读 `.sphbin` |
| `render*.ps1` 每 30 帧硬链接成 `result0..29` | HTTP 服务按批虚拟映射，不落临时文件 |
| `capture.js`（Node + 全局 WebSocket） | 内置 Python WebSocket/CDP 客户端，无 Node |
| `renderbin.ps1` + 手工起 Edge 9226 + http.server 8831 | 一条命令内部起服务、起浏览器、收尾 |
| 手工 `ffmpeg -framerate ...` | `run` 自动编码，参数化 fps/crf/scale |

等效性验证：用本工具重渲 8 孔闸门 `run_30s/result2000`（同机位、同 `size=3.2`、同 `±5000`、
同 `box`），与旧链路已生成的 `shots8v2/f2000.png` 做 PSNR：**69.6 dB**（差异只来自色标端点
取整和浮点写入，肉眼不可分）。

## 11. 许可

`viewer/three.min.js` 是 three.js r149，MIT，见 `LICENSE-three.txt`。
`index.html` / `app.js` 来自本项目原有的查看器（新增了 `stats()` / `setRange()` 两个截图接口）。
`make_video.py` 为本项目新增，随本项目使用。
