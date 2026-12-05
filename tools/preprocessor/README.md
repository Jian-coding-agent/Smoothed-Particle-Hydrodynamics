# SPH Workbench：C++/Qt 前处理 + 后处理

**English summary:** A pure C++17 / Qt 6 desktop workbench for the SPH solver in
this repository.  The **前处理** tab edits a workspace (shared `geometry/` plus
named `simulations/<name>/` with boundary conditions, initial fluid and a
per-simulation `server.json`) and writes `.sphbin` or 14-column text decks.  The
geometry card has deterministic smart repair and an optional **AI 修改** skill
that calls an OpenAI-compatible chat-completions API and previews JSON geometry
operations before applying them.  The **后处理** tab opens
`result*.sphbin` / `result*.dat`, plays frames, colors the particle cloud by
pressure/velocity/density/itype, edits the color range and exports a frame.
No Python runtime is involved.

![前处理](docs/preprocessor-main.png)

后处理页：

![后处理](docs/preprocessor-post.png)

---

## 1. Workspace 结构

前处理器把“几何”和“工况”分开，而不是把所有内容塞进一个算例文件：

```
my_workspace/
  workspace.json
  geometry/
    geometry.json          计算域、间距、三维几何体和布局（共享）
    gate_upstream.stl      弹性闸门（当前单闸门变体未引用）
    gate_downstream.stl    弹性闸门
    dam.stl                弹性挡板
    tank.stl
  simulations/
    baseline/
      simulation.json      当前工况的边界条件 + 初始流体 + deck 参数
      server.json          当前工况的计算服务器/提交目标
      input.sphbin         生成结果（默认输出位置）
    higher_head/
      simulation.json
      server.json
```

- `geometry/` 只保存**共享几何**：`spacing`、`domain`、所有部件的形状和摆放。
  这里没有角色，也没有初始速度/密度。
- `simulations/<name>/` 保存**当前工况**：每个几何部件的角色和边界参数、初始流体
  区域、`hsml`/`dt`。不同 simulation 可以对同一个闸门赋不同角色，或使用不同的
  初始水体。
- `server.json` 也属于单个 simulation：记录本工况在哪台机器、哪个目录、用什么
  solver/launcher 跑，并驱动“运行…”上传 deck/solver。两个 simulation 可以指向
  不同服务器。
- `workspace.json` 记录 workspace 名称、默认 simulation 和 simulation 列表。
- 生成 deck 的默认路径是 `simulations/<name>/input.sphbin`。

打开 workspace 后，左侧 Workspace 卡片可以切换、新建、复制、删除 simulation；
标题栏显示 `workspace / simulation`。共享几何的修改会作用于所有 simulation，角色、
`rho`、`velocity`、`itype`、`layers` 和初始流体只作用于当前 simulation。

## 2. 编译与启动

要求 Windows + Qt 6.5+ 的 MinGW 64 套件 + CMake ≥ 3.24 + Ninja。本机默认使用：

- Qt：`C:\Qt\6.10.1\mingw_64`
- MinGW：`C:\Qt\Tools\mingw1310_64`
- Ninja：`C:\Qt\Tools\Ninja`

最简单的方式：

```bat
tools\preprocessor\build.bat
tools\preprocessor\run.bat
```

`build.bat` 会配置 CMake、编译三个可执行文件，并调用 `windeployqt` 把 Qt DLL
复制到 `build\bin`，因此 `run.bat` 可以直接启动独立的 GUI，不依赖 Python。
如果 Qt 装在别处，先设置 `QTDIR`，例如：

```bat
set QTDIR=D:\Qt\6.8.2\mingw_64
tools\preprocessor\build.bat
```

手工构建：

```bat
cmake -S tools\preprocessor -B tools\preprocessor\build -G Ninja ^
  -DCMAKE_BUILD_TYPE=Release ^
  -DCMAKE_PREFIX_PATH=C:\Qt\6.10.1\mingw_64 ^
  -DCMAKE_CXX_COMPILER=C:\Qt\Tools\mingw1310_64\bin\g++.exe ^
  -DCMAKE_MAKE_PROGRAM=C:\Qt\Tools\Ninja\ninja.exe
cmake --build tools\preprocessor\build -j 8
```

产物：

| 文件 | 用途 |
|---|---|
| `build/bin/sph_preprocessor.exe` | GUI（前处理 + 后处理） |
| `build/bin/sph_deck_cli.exe` | 纯 C++ 命令行生成器（workspace 或旧式算例） |
| `build/bin/sph_ui_test.exe` | 无界面 + Qt 冒烟测试 |

启动时默认载入 `cases/8hole_gate_workspace`，窗口顶部有“前处理 / 后处理”两个
页签。也可以：

```bat
sph_preprocessor.exe --case path\to\workspace
sph_preprocessor.exe --case path\to\old_case.json
sph_preprocessor.exe --post path\to\result_dir
:: 仓库里的示例结果（4 列文本）
sph_preprocessor.exe --post 水动力仿真粒子\水动力仿真粒子\仿真数据
sph_preprocessor.exe --blank
```

## 3. 工作流

1. **打开/新建 workspace**：默认示例已经把 8 孔闸门的 7 个几何部件放进
   `geometry/`，把水体和边界条件放进 `simulations/baseline/`。新建 workspace 后，
   先在“计算域”里设间距和范围，再用“盒子”或“STL”添加共享几何。
2. **编辑共享几何**：长方体可直接键入坐标；`boxes` 部件用六列表格逐行编辑；STL
   支持缩放、平移、绕轴旋转和封洞。部件树第三列标出“几何”或“初始”。几何卡片
   底部有“智能修改几何”，可一键对齐格点、收进计算域、修正反向/过薄盒体；旁边的
   “AI 修改…” 可以用自然语言让大模型生成几何操作，预览后再应用。
3. **选择 simulation**：Workspace 卡片里的下拉框切换工况。每个工况会有自己的
   角色/边界条件和初始流体。右侧属性栏中，“来源”一行会明确显示当前部件是共享
   几何还是本工况的初始条件。
   Workspace 卡片里的 `server` 一行显示当前工况的计算目标；点“编辑”打开服务器
   对话框，修改 host/user/workdir/solver/launcher 等，保存时写入该 simulation 的
   `server.json`。
4. **设置边界/初始条件**：几何部件的角色、`layers`、`rho`、`velocity`、`itype` 属于
   当前 simulation；点“盒子 → 添加初始流体盒”或“导入初始流体 STL”增加只属于当前
   simulation 的流体区域。初始流体恒为 `fluid`。
5. **检查**：3D 视图左键旋转、右键平移、滚轮缩放、双击聚焦；点击几何会在左侧选中
   对应部件。部件树的勾选只控制预览，不改变输出。
6. **保存与生成**：保存会写回 `geometry/geometry.json` 和当前
   `simulations/<name>/simulation.json`。点“生成 deck”默认写到当前 simulation
   目录下；生成过程中显示每个部件的体素化日志。
7. **后处理**：切到“后处理”页签，打开 `result*.sphbin` 或 `result*.dat` 目录。
   可以逐帧/播放查看点云，切换压力、速度、密度、itype 等标量，改色标、值域和
   点密度，并把当前帧导出成 PNG。

## 4. Workspace 文件格式

### 4.1 `workspace.json`

```json
{
  "format": "sph-workspace",
  "version": 1,
  "name": "8hole_gate",
  "default_simulation": "baseline",
  "simulations": ["baseline", "rigid_gates", "one-gate"]
}
```

### 4.2 `geometry/geometry.json`

只保存计算域和几何，不保存角色：

```json
{
  "format": "sph-geometry",
  "version": 1,
  "spacing": 0.01,
  "domain": {"min": [-0.03, -0.03, -0.03], "max": [3.60, 3.34, 1.00]},
  "parts": [
    {"name": "gate_upstream",
     "geom": {"type": "boxes",
              "boxes": [[1.51, 0.01, 0.01, 1.60, 1.30, 1.00]]}},
    {"name": "tank",
     "geom": {"type": "stl", "file": "tank.stl", "scale": 0.001,
              "translate": [0, 0, 0],
              "rotate": {"axis": [0, 0, 1], "angle_deg": 0}, "seal": 0}}
  ]
}
```

`file` 相对 `geometry/` 目录解析。几何部件名在整个 workspace 内必须唯一。

示例 workspace 当前的单闸门变体引用 `geometry/gate_downstream.stl` 和
`geometry/dam.stl`；`gate_upstream.stl` 仍保留在 geometry 里，但已从
`geometry.json` 移除。池壁仍用 `box`。这些 STL 是原 box 几何的导出。

### 4.3 `simulations/<name>/simulation.json`

```json
{
  "format": "sph-simulation",
  "version": 1,
  "name": "baseline",
  "deck": {"hsml": 0.01, "dt": 1e-5},
  "boundary_conditions": {
    "gate_upstream":   {"role": "elastic"},
    "gate_downstream": {"role": "elastic"},
    "dam":             {"role": "elastic"},
    "wall_floor":      {"role": "rigid", "layers": 4},
    "wall_upstream":   {"role": "rigid", "layers": 4},
    "wall_downstream": {"role": "rigid"},
    "wall_left":       {"role": "rigid"}
  },
  "initial_conditions": {
    "fluid_regions": [
      {"name": "water",
       "geom": {"type": "box",
                "min": [0.01, 0.01, 0.01], "max": [0.70, 3.30, 0.95]},
       "rho": 1000, "velocity": [0, 0, 0]}
    ]
  }
}
```

规则：

- `boundary_conditions` 的键必须对应 `geometry/` 中的部件名。每个几何部件在每个
  simulation 中都有边界条件；缺失项按 `rigid`、`layers=0` 处理，GUI 保存时会补齐。
- 可选 `domain_boundaries` 保存计算域六面的 wall/inlet/outlet 设置；没有这个键表示
  四周刚壁。开放边界的 schema 和 sidecar 见 4.9。
- `initial_conditions.fluid_regions` 是当前 simulation 独有的初始流体区域，支持
  `box`、`boxes`、`stl`。名字不能与几何部件或其他流体区域重复；STL 的相对路径以
  该 simulation 目录为基准。
- 角色与求解器 `itype`：

| 角色 | 默认 itype | 含义 |
|---|---:|---|
| `fluid` | 2 | 水体粒子（itype > 0） |
| `elastic` | -20 | 全拉格朗日弹性体（itype < -10） |
| `rigid` | -2 | Monaghan 固定边界粒子（-10 ≤ itype ≤ 0） |

- `layers` 只对 `rigid` 生效；`rho` 默认 1000；`velocity` 是初始速度；`itype`
  可以覆盖角色默认值，界面会检查范围。
- 当前求解器没有独立的入口/出口/压力边界类型，所以“边界条件”在这里就是粒子角色
  和 `layers`/`itype`；没有额外的物理字段。
- `deck.hsml`/`deck.dt` 是生成对话框的默认值。求解器运行时仍使用编译期
  `SPH_HSML`/`SPH_DT`。

### 4.4 `simulations/<name>/server.json`

每个 simulation 一份，记录该工况的计算服务器。最小示例（本机）：

```json
{
  "format": "sph-server",
  "version": 1,
  "name": "local",
  "mode": "local",
  "host": "",
  "port": 22,
  "user": "",
  "ssh_key": "",
  "workdir": "",
  "local_solver": "",
  "solver": "cuda/build/sph_cuda.exe",
  "solver_args": "--fp32",
  "launcher": "direct",
  "partition": "",
  "account": "",
  "submit_args": "",
  "env": {},
  "notes": "示例使用本机"
}
```

SSH + Slurm 示例（上传本地 Linux solver 到远程目录）：

```json
{
  "format": "sph-server",
  "version": 1,
  "name": "gpu-a",
  "mode": "ssh",
  "host": "gpu-a.example.com",
  "port": 22,
  "user": "sph",
  "ssh_key": "",
  "workdir": "/data/sph/8hole_gate/baseline",
  "local_solver": "C:/build/sph_cuda_linux",
  "solver": "sph_cuda",
  "solver_args": "--fp32",
  "launcher": "slurm",
  "partition": "gpu",
  "account": "",
  "submit_args": "--gres=gpu:1 --time=01:00:00",
  "env": {"CUDA_VISIBLE_DEVICES": "0"},
  "notes": "A100 节点"
}
```

字段：

| 字段 | 说明 |
|---|---|
| `name` | 显示名，例如 `local`、`gpu-a`、`4090-02` |
| `mode` | `local` 或 `ssh`；SSH 模式要求 `host`、`user`，`port` 在 1–65535 |
| `ssh_key` | 可选私钥路径；留空使用系统 ssh agent。**不保存密码或私钥内容** |
| `workdir` | 计算目录（远程或本地）；远程运行时必须是绝对路径 |
| `local_solver` | 要上传的本地 solver；留空表示使用远程已有的 `solver` |
| `solver` | 远程 solver 路径/文件名；上传时通常是文件名，例如 `sph_cuda` |
| `solver_args` | 传给 solver 的参数，例如 `--fp32` |
| `launcher` | `direct`、`slurm`、`pbs` 或 `custom` |
| `partition` / `account` / `submit_args` | 调度器参数；`direct` 时忽略 |
| `env` | `KEY=VALUE` 形式的环境变量对象 |
| `notes` | 备注 |

GUI 的服务器对话框会编辑这些字段；`Workspace::save()` 把 `server.json` 和
`simulation.json` 一起写入。切换 simulation 时，server 行和编辑内容一起切换。
CLI 的 `--list-simulations` 会显示每个 simulation 的 server 摘要。

![计算服务器对话框](docs/server-dialog.png)

### 4.5 旧式单算例 JSON

`cases/8hole_gate.json` 这种旧格式仍可打开、生成和另存为，字段与 `geom2deck.py`
完全同构：

```json
{
  "spacing": 0.01,
  "domain": {"min": [-0.03, -0.03, -0.03], "max": [3.60, 3.34, 1.00]},
  "parts": [
    {"name": "water", "role": "fluid",
     "geom": {"type": "box", "min": [0.01, 0.01, 0.01], "max": [0.70, 3.30, 0.95]}},
    {"name": "gate", "role": "elastic",
     "geom": {"type": "boxes", "boxes": [[1.51, 0.01, 0.01, 1.60, 3.30, 1.00]]}}
  ]
}
```

旧格式是兼容路径；新工程建议直接用 workspace。旧格式里几何和条件仍在一个文件，
属性栏会显示“单个 case JSON”。

### 4.6 智能修改几何

属性检查器的“几何”卡片底部有 **智能修改几何**。它只改当前部件的几何/变换，不改角色、
`rho`、`velocity` 或 `layers`：

- `box` / `boxes`：
  - 修正 `min > max` 的反向盒体；
  - 按 `spacing` 把低面**向下**、高面**向上**吸附到格点（覆盖完整格点）；
  - 把盒体收进 `domain`；
  - 厚度不足一格时扩到至少一个 `spacing`；
  - `boxes` 会逐个盒体处理。
- `stl`：
  - 修正非正 `scale` 和零旋转轴；
  - 读取变换后的三角面，调整 `translate`，把包围盒收进计算域；
  - 若 STL 本身大于计算域，会居中并明确提示无法完全收进。
- 执行后显示修改摘要；可用旁边的 **撤销** 恢复上一轮几何修改。
- 这是规则式自动修整，不是生成式 AI；它不会修改零件名称、角色或物理参数。

![智能修改几何](docs/preprocessor-main.png)

### 4.7 AI 修改（LLM geometry skill）

属性检查器里的 **AI 修改…** 不是简单的聊天窗口，而是一个受约束的几何 skill：

1. 把当前选中部件、计算域、spacing、包围盒、STL 变换和其他部件摘要序列化为 JSON；
2. 通过 OpenAI-compatible `POST <base>/chat/completions` 发给模型；
3. 要求模型只返回 `operations`，不允许写代码或修改角色/材料/其它部件；
4. 本地解析、校验、显示每一步操作和修改前后包围盒；
5. 用户点“应用修改”后才复制几何，并且可以继续用旁边的“撤销”回退。

支持的操作：

```json
{
  "summary": "把闸门抬高 5 cm 并收进计算域",
  "operations": [
    {"op": "translate", "delta": [0, 0, 0.05]},
    {"op": "set_box", "index": 0, "lo": [1.51, 0.01, 0.06], "hi": [1.60, 1.30, 1.00]},
    {"op": "snap_to_grid"},
    {"op": "clamp_to_domain"}
  ]
}
```

- `translate`：平移 box/boxes 或 STL translate
- `set_box`：设置 box/boxes 的第 `index` 个盒体
- `set_stl_translate` / `set_stl_scale`：设置 STL 变换
- `snap_to_grid`：box/boxes 面吸附到最近格点
- `clamp_to_domain`：盒体或 STL 包围盒收进计算域
- 空 `operations` 表示模型认为无法安全修改，只显示摘要

API 配置：

- 点 AI 对话框或几何卡片里的 **API 设置…**；Base URL 默认
  `https://api.deepseek.com/v1`、模型 `deepseek-chat`，也可改成 OpenAI、vLLM、
  Ollama 等 OpenAI-compatible 端点。
- 环境变量优先：`SPH_LLM_BASE_URL`、`SPH_LLM_MODEL`、`SPH_LLM_API_KEY`；
  `SPH_LLM_TIMEOUT` 可覆盖超时秒数。
- API key 只保存在本机 `QSettings`，**不写入 workspace、simulation 或 server.json**。
  密钥在注册表中是明文，生产环境建议优先用环境变量。
- 没有 key 也可以连接本地 Ollama 等无需鉴权的端点；请求失败会显示 HTTP/API 错误。

![AI 修改几何](docs/ai-geometry.png)

这个 skill 的公共接口在 `geometryai.h`：`systemPrompt()`、`userPrompt()`、
`parseResponse()`。网络层是 `llmclient.h` 的 `LlmClient`，只负责
chat-completions 请求/响应，不包含几何逻辑。

> 测试用本地 mock HTTP 端点验证 chat-completions 传输、鉴权头和响应解析，不会访问
> 外部 API；实际 API 需要用户自己配置 key 和网络。模型输出仍可能算错，所以必须预览后确认。

### 4.8 远程运行（上传 deck + solver）

“运行…”使用当前 simulation 的 `server.json`，通过 Windows OpenSSH 把二进制 deck
和 solver 传到服务器，再远程启动：

1. server 必须是 `mode=ssh`，填好 host/port/user/key；建议配置 ssh agent 或私钥
   （BatchMode 不会弹出密码提示）。
2. 先生成 `.sphbin`；默认路径是 `simulations/<name>/input.sphbin`。
3. 点 Workspace 卡片的 **运行…**（或 `Ctrl+Shift+U`）。
4. 点 **浏览远程…** 选择远程文件夹；浏览器通过 `ssh` 执行 `pwd`/`ls`，返回绝对路径。
5. 选择本地二进制 deck 和可选的本地 solver；填远程 solver 文件名/路径和参数。
6. 点 **上传并运行**，程序依次：
   - `ssh mkdir -p <remote-dir>`
   - `scp` 上传 deck
   - 如果 deck 旁边有 `<deck>.bc.json`，自动上传为 `<remote-deck>.bc.json`
   - 如果选了本地 solver，`scp` 上传到 `<remote-dir>/<remote-solver>`
   - 上传自动生成的 `run_sph.sh`
   - `direct` 直接 `sh run_sph.sh`；Slurm/PBS 用 `sbatch`/`qsub` 提交
7. 上传/运行日志在对话框里实时显示；关闭后配置写回当前 simulation 的 `server.json`。

远程运行要求：

- Windows 安装 **OpenSSH Client**（`ssh.exe`、`scp.exe` 在 PATH 或
  `C:\Windows\System32\OpenSSH`）。
- 远程目录使用绝对路径；上传 deck/solver 的文件名只能包含字母、数字、`.`、`_`、`-`。
- 当前远程脚本面向 **Linux/POSIX shell**；不要把 Windows `.exe` 直接传到 Linux
  服务器，需要先在 Linux 上编译好对应二进制。
- 开放边界依赖 deck 同目录的 `.bc.json`；远程运行会自动带过去，外部求解器必须读取它。
- 远程作业启动后，结果文件仍要自己取回；程序不会自动下载结果。

![远程运行](docs/remote-run.png)

### 4.9 真实开放边界（入流 / 出流）

计算域默认仍是四周刚壁；Workspace 卡片下方的 **边界条件** 可以把任意一对相对面
改成 inlet / outlet。前处理不修改外部求解器，而是生成一个与 deck 同目录、同名
加 `.bc.json` 的边界契约，求解器在另一台机器上读取它执行注入/删除。

![边界条件](docs/boundary-dialog.png)

**支持范围**

- 一个 inlet + 一个 outlet，必须在相对面上（`x−/x+`、`y−/y+`、`z−/z+` 均可）；
- 其余四个面继续按 `wall` 处理；
- 入口给定方式（二选一，UI 会同时换算出另一个）：
  - 法向速度 `velocity`（m/s）；
  - 体积流量 `flow_rate`（m³/s）。
- 入口剖面：`uniform` 或 `parabolic`。数值按**断面平均速度/流量**解释；抛物线
  剖面在矩形断面上的中心速度按 `1.5 × mean` 导出；
- 入口水深 `fluid_depth`：从计算域 z 最小值向上量的湿区高度；`0` 表示全断面；
- 出口：表压 `pressure`（Pa，0 表示大气）和可选出口水深 `fluid_depth`；
- 入口密度 `density`。

**sidecar 文件**

生成 deck 时（`.sphbin` 或文本 deck 都会写）：

```text
input.sphbin
input.sphbin.bc.json
```

如果切回“四周刚壁”，生成器会删除旧的 `.bc.json`，避免外部求解器读到过期边界。
文件示例：

```json
{
  "format": "sph-open-boundaries",
  "version": 1,
  "open": true,
  "deck": {
    "file": "input.sphbin",
    "particles": 3577828,
    "spacing": 0.01,
    "sha256": "..."
  },
  "domain": {"min": [-0.03, -0.03, -0.03], "max": [3.60, 3.34, 1.00]},
  "inlet_outlet": {"inlet": "xmin", "outlet": "xmax"},
  "faces": {
    "xmin": {
      "type": "inlet",
      "normal": [1, 0, 0],
      "mode": "velocity",
      "value": 0.5,
      "velocity": 0.5,
      "flow_rate": 1.7355,
      "profile": "uniform",
      "profile_center_velocity": 0.5,
      "fluid_depth": 0.0,
      "wet_depth": 1.03,
      "wet_area": 3.471,
      "density": 1000.0
    },
    "xmax": {
      "type": "outlet",
      "normal": [-1, 0, 0],
      "pressure": 0.0,
      "open_to_atmosphere": true,
      "fluid_depth": 0.0
    },
    "ymin": {"type": "wall"},
    "ymax": {"type": "wall"},
    "zmin": {"type": "wall"},
    "zmax": {"type": "wall"}
  }
}
```

**外部求解器契约**

前处理不假设求解器内部实现；求解器读取 `.bc.json` 后应：

1. 校验 `deck.sha256` 和当前 deck 一致；
2. 在 inlet 面沿 `normal`（指向域内）按 `velocity`/`flow_rate`、`profile` 和
   `wet_depth` 注入流体粒子，注入密度为 `density`；
3. 在 outlet 面删除穿过该面的流体粒子；`pressure` 是表压，0 表示开放大气；
4. 其余四面按 wall；开放面上不能再有 wall 粒子/壁面几何，否则入口会被堵住；
5. `.bc.json` 与 deck 一起上传；远程“运行…”会自动上传同名 sidecar。

**限制**

- 目前是单 inlet/outlet 对，不支持多个入口/出口、周期边界或随时间变化的流量；
- 水深从 z 最小值量起；如果底面有厚度，需要把底部 wall 的厚度算进去；
- 前处理只负责边界建模、校验和契约导出，真实注入/删除逻辑在外部求解器；
- 开放边界是“真实开放”语义（出口删除、入口注入），不采用固定粒子数循环。

## 5. 生成行为

- **`.sphbin`**：头部 `hsml` 和 `dt` 可在生成对话框里设置；workspace 默认取当前
  simulation 的 `deck`，旧式算例默认 `hsml = spacing`、`dt = 1e-5`。
- **`.dat`**：14 列文本 deck，格式与 `cpu/1.cpp` 的输出相同。
- **统计**：box/boxes 部件按格点计数；最终数字以生成时为准（部件重叠和 rigid 的
  `layers` 会减少实际粒子）。STL 在生成时体素化，生成前只显示“STL 待统计”。
- **线程**：体素化和写文件在 `QThread` 中执行，窗口保持响应；可以取消任务。

命令行：

```bat
:: 当前默认 simulation
sph_deck_cli.exe --workspace cases\8hole_gate_workspace ^
  --sphbin _local\out.sphbin

:: 指定 simulation
sph_deck_cli.exe --workspace cases\8hole_gate_workspace ^
  --simulation rigid_gates --out _local\out.dat

:: 列出 simulation 及其 server
sph_deck_cli.exe --workspace cases\8hole_gate_workspace --list-simulations

:: 旧式单算例仍支持
sph_deck_cli.exe cases\8hole_gate.json --sphbin _local\out.sphbin
```

## 6. 后处理

“后处理”页签直接读取同一台机器上的结果目录：

| 输入 | 字段 |
|---|---|
| `result*.sphbin` | CUDA 结果，4 列 `x y z p`；读 128 B 头，支持 float32/float64 |
| `result*.dat`（4 列） | `x y z p` 文本 |
| `result*.dat`（14 列） | `x y z p vx vy vz rho mass itype ...`；可切压力、vx/vy/vz、速度大小、密度、itype |

功能：

- 按文件编号排序 `result<N>`，滑块/上一帧/下一帧/播放，1–30 fps，循环；
- 色标：Tecplot 彩虹、Turbo、Jet、Viridis、Cool-Warm、灰度；
- 值域：当前帧 1–99%、当前帧 min–max、手动；
- 点大小 0.8–8 px；默认抽样 30 万点，可切 15/30/60 万或全部；
- 左键旋转、右键平移、滚轮缩放、双击/F 复位；
- “导出当前帧 PNG…”保存当前视图。

大结果按帧懒加载，不会把全部帧同时放进内存；默认抽样数保证几十万到几百万点的
数据在软件渲染下仍然可交互。当前没有视频录制，PNG 序列可以交给外部 ffmpeg 合成。

## 7. 与 geom2deck 的一致性

C++ 核心逐行移植了 `geom2deck.py` 的格点约定、表面光栅化、flood fill、刚性壁
削层、角色覆盖顺序和 14 列写出逻辑。旧式 `cases/8hole_gate.json` 仍是原始的
双闸门 8 孔算例：

| 产物 | 大小 | 结果 |
|---|---:|---|
| 8 孔闸门 `.sphbin` | 416,172,864 B | 与 `geom2deck.py` **SHA-256 完全相同** |
| 8 孔闸门文本 deck | 211,709,020 B | 与 `geom2deck.py` **SHA-256 完全相同** |
| box → STL 路径的 `.sphbin` | 416,172,864 B | 同样 **完全相同** |

当前示例 workspace 已经裁成单闸门变体（`gate_downstream` + `dam`，删除了
`gate_upstream`），`baseline` 实测总数 **3,577,828**，fluid **2,194,500**，
elastic **468,000**，rigid **915,328**。`rigid_gates` 和 `one-gate` 是同一套几何下
的另外两个 simulation，用于验证“同一套几何 + 不同边界条件/初始条件”的切换。

## 8. 校验

界面在生成前检查：

- 间距、计算域范围、格点规模；
- workspace 中几何部件名、simulation 名和初始流体名是否重复；
- 长方体 `min < max`、边界是否落在格点上；
- STL 文件是否存在、缩放是否为正、旋转轴是否为零；
- 角色和 `itype` 是否匹配；
- 刚性壁的 `layers` 是否用于非刚体；
- server 名称/mode/host/user/port/launcher 是否完整；
- 没有流体、没有固体等常见配置问题。

有错误时“生成 deck”会被禁用；提示和错误可以点底栏的“查看”展开。更完整的几何
约定、体素化精度和限制见 [`docs/GEOMETRY_INPUT.md`](../../docs/GEOMETRY_INPUT.md)。

## 9. 快捷操作

| 操作 | 效果 |
|---|---|
| 左键拖动 / 右键拖动 / 滚轮 | 旋转 / 平移 / 缩放 |
| 双击几何 | 聚焦该部件 |
| `F` / `0` | 适应窗口 |
| `Ctrl+1` … `Ctrl+4` | 轴测 / 前视 / 侧视 / 顶视 |
| `Ctrl+N` / `Ctrl+O` / `Ctrl+S` | 新建旧式算例 / 打开旧式算例 / 保存 |
| `Ctrl+Shift+O` | 打开 workspace |
| `Ctrl+Shift+R` | 打开后处理结果目录 |
| `Ctrl+E` | 导出当前后处理帧 |
| `Ctrl+B` | 编辑计算域入流/出流边界 |
| `Ctrl+Shift+U` | 远程运行（上传 deck + solver） |
| `Ctrl+G` | 生成 deck |
| `Ctrl+L` | 展开或收起日志 |

## 10. 代码结构

| 文件 | 作用 |
|---|---|
| `case.h/.cpp` | 解析后的算例模型、旧式 JSON 读写/重定位、校验、格点计数 |
| `workspace.h/.cpp` | workspace/geometry/simulation 模型、JSON 读写、resolve/sync |
| `stl.h/.cpp` | 二进制/ASCII STL 读取、变换、盒子三角化、体积 |
| `generator.h/.cpp` | 体素化、flood fill、削层、角色覆盖、`.sphbin`/文本写出 |
| `resultdata.h/.cpp` | 读取 `result*.sphbin` / `result*.dat`，帧列表、字段、抽样 |
| `preview3d.h/.cpp` | 前处理 QPainter 软件 3D 视图：投影、排序、拾取、网格 |
| `postview.h/.cpp` | 后处理点云视图、相机、色标条 |
| `postpage.h/.cpp` | 结果集/播放/字段/值域/导出页 |
| `colormap.h` | Rainbow/Turbo/Jet/Viridis/Cool-Warm/Gray 色标 |
| `inspector.h/.cpp` | 右侧属性栏，box/boxes/STL 编辑、智能修改、AI 修改入口 |
| `geometryai.h/.cpp` | 几何 skill：prompt、上下文 JSON、操作解析/校验/应用 |
| `llmclient.h/.cpp` | OpenAI-compatible chat-completions 客户端 |
| `llmsettingsdialog.h/.cpp` | API Base URL/model/key 设置 |
| `aigeometrydialog.h/.cpp` | AI 修改对话框：请求、预览、应用 |
| `mainwindow.h/.cpp` | 主窗口、Workspace 卡片、部件树、统计栏、文件操作 |
| `generatedialog.h/.cpp` | `QThread` 生成 worker 与生成对话框 |
| `serverdialog.h/.cpp` | 计算服务器/SSH/launcher 编辑对话框 |
| `sshtools.h/.cpp` | OpenSSH 路径、连接参数、远程路径/引号工具 |
| `remotefolderdialog.h/.cpp` | 通过 ssh 浏览/选择远程目录 |
| `remoterundialog.h/.cpp` | 上传 deck/solver/run_sph.sh 并远程运行 |
| `case.h` + `boundaries.cpp` | 域边界模型、校验、`.bc.json` 契约 |
| `boundarydialog.h/.cpp` | 入口/出口面和参数编辑 |
| `theme.h/.cpp` / `uihelpers.h` | 深色主题、图标、卡片和通用控件 |
| `cli.cpp` | 命令行生成器 `sph_deck_cli` |
| `uitest.cpp` | `sph_ui_test` 冒烟测试 |

生成器不依赖 Python、NumPy 或任何脚本解释器。

## 11. 测试

构建完成后：

```bat
tools\preprocessor\build\bin\sph_ui_test.exe
```

测试覆盖：旧式 8 孔算例的精确粒子计数（3,715,828）、workspace 解析和三个
simulation 的切换、共享几何/初始条件标记、workspace 保存/重载后的改名、边界条件
和新增几何同步、GUI Save 动作写回、`server.json` 的 SSH/Slurm 字段保存与重载、
新 workspace 创建、simulation 的新建/复制/删除、智能修改的格点吸附/越界收进/
反向薄盒修复与撤销、STL 包围盒收进计算域、AI skill 的 prompt/JSON 操作解析和
本地 mock chat-completions 传输/鉴权、远程 SSH 参数/路径引号/运行对话框构造、
开放边界相对面校验/速度-流量换算/`.bc.json` 导出、前/后处理页签、4 列/14 列文本结果
和 4 场 `.sphbin` 结果的读取/抽样/字段、后处理页加载，以及 `QThread` 生成对话框
写出 16,484 粒子的可读 deck。测试默认使用系统的 `windows`
Qt 平台插件，所以会短暂显示窗口；如需
离屏运行，把 Qt 的 `offscreen` 平台插件放进 `build\bin\platforms`，并设置
`QT_QPA_PLATFORM=offscreen`。

## 12. 限制

- 粒子间距、`dt` 和 `SPH_HSML` 是编译期量，换间距要重编译求解器；CPU 参考实现的
  `num` 也是编译期常量。
- 当前 workspace 没有“停用某个共享部件”的开关：每个几何部件都参与每个
  simulation，只能改角色/边界条件。要删部件会从所有 simulation 移除（界面会确认）。
- 远程运行依赖本机 OpenSSH（`ssh`/`scp`）和 key/agent；不处理密码，也不自动
  下载远程结果。服务器密码、私钥内容不写入 JSON。
- 后处理当前是软件点云渲染，默认按 30 万点抽样以保证交互；没有视频录制/切片/
  定量曲线导出。PNG 导出的是单帧视图。
- 智能修改是确定性的几何规则（格点/域/厚度/STL 包围盒）；AI 修改才调用外部模型，
  且只允许受约束操作。两者都不会自动调整角色，也不会为了适配而缩放 STL。
- AI 修改需要用户提供 API/网络；密钥保存在本机 QSettings（或环境变量），不随
  workspace 分发。模型输出必须先预览确认。
- 远程运行使用本机 `ssh`/`scp` 和 key/agent，不支持在对话框里输入密码；远程脚本
  面向 Linux/POSIX shell。测试只验证命令构造和对话框，不连接真实服务器；上传路径、
  调度器和结果取回仍需要在目标集群上验收。
- 没有面积/体积分数（FAVOR），曲面边界仍以半格台阶近似。
- STL 必须是封闭、法向朝外的实体；孔洞可用 `seal` 权宜封住，但不要把它当网格修复。
- 体素化内存约为 `格点数 × 1 byte`（峰值更高），超大域会先被校验拦下或给出警告。
- 界面没有撤销/重做；删除部件或 simulation 前会确认。
