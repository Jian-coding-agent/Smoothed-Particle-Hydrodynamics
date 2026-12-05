# Workspace v2：Model / Boundary / Solver / Target 分离设计

> 状态：设计稿，仅文档；本轮不修改代码。
>
> 决策：**直接切 v2，不保留 v1 运行时兼容**。旧 workspace 需要手工迁移或重新生成。

## 1. 问题：不是文件多，而是变化轴混了

当前实现把四个本来独立变化的维度塞进了两个文件：

| 当前字段 | 当前位置 | 实际属于 |
|---|---|---|
| `boundary_conditions.<part>.role` | `simulation.json` | **Model**：部件是 fluid / elastic / rigid |
| `boundary_conditions.<part>.rho` | `simulation.json` | **Model**：材料密度 |
| `boundary_conditions.<part>.velocity` | `simulation.json` | **Model**：初始速度 |
| `boundary_conditions.<part>.layers` | `simulation.json` | **Boundary**：固体壁面离散层数 |
| `boundary_conditions.<part>.itype` | `simulation.json` | **Solver**：求解器内部粒子类型编码 |
| `initial_conditions.fluid_regions` | `simulation.json` | **Model**：初始流体区域 |
| `deck.hsml`, `deck.dt` | `simulation.json` | **Solver**：数值参数 |
| `server.solver`, `server.local_solver`, `server.solver_args` | `server.json` | **Solver**：求解器二进制与参数 |
| `server.host/user/key/workdir/launcher` | `server.json` | **Target**：在哪台机器、如何提交 |
| `domain_boundaries` | `simulation.json` | **Boundary**：域面与入口/出口 |
| `input.sphbin`, `.bc.json` | simulation 目录 | **Build artifact**：派生结果 |

这带来四个具体问题：

1. 改 solver 参数要动 `server.json`，但 solver 选择和机器选择没有关系；
2. `boundary_conditions` 这个名字让“材料角色”和“入流/出流”看起来是同一层概念；
3. `layers` 和 `itype` 是求解器实现细节，却暴露在物理模型层；
4. 生成的 deck 和源配置同目录，无法判断哪个是手写、哪个是可重建产物。

v2 的目标不是“再加一个边界窗口”，而是让每个文件只有一个变化理由。

## 2. 设计原则

1. **一个文件只拥有一个变化轴**：几何、模型、边界、求解器、目标、构建产物分别拥有者。
2. **源配置不可执行**：`input.sphbin` 不再放在 simulation 目录，生成物只进 `builds/`。
3. **Solver 不依赖 Target**：同一份 solver 配置可以提交到本机、SSH 机器或 Slurm。
4. **Boundary 不拥有材料**：边界只描述域面和壁面处理，不描述“这个部件是 elastic 还是 rigid”。
5. **Solver 不拥有物理角色**：`itype` 是 solver 的编码映射，不是模型语义。
6. **UI 与文件同构**：卡片和对话框对应源文件，避免一个“服务器”对话框里同时编辑 solver 和 SSH。
7. **resolved case 是运行时视图，不是配置源**：`CaseModel` 可以继续存在，但只能由 v2 源文件合成，不能直接保存。

## 3. 目标目录结构

```text
my_workspace/
  workspace.json
  geometry/
    geometry.json              # domain + 部件形状/布局，共享
    gate_downstream.stl
    dam.stl
  simulations/
    baseline/
      simulation.json          # manifest：只引用下面四个文件
      model.json               # spacing + 角色/材料 + 初始流体
      boundaries.json          # 域面 + wall layers + inlet/outlet
      solver.json              # solver 家族/版本/precision/hsml/dt/args
      target.json              # host/user/key/workdir/scheduler
  builds/
    20261201-153000-a1b2c3/
      build.json               # 源 hash + deck hash + 计数
      deck.sphbin
      deck.sphbin.bc.json      # 仅开放边界时存在
  runs/
    20261201-153500-.../
      run.json                 # build id + target id + 提交命令/job id
```

`runs/` 是可选执行记录；`builds/` 是必需派生目录。

## 4. 文件职责

### 4.1 `workspace.json`

只负责 simulation 清单和默认项：

```json
{
  "format": "sph-workspace",
  "version": 2,
  "name": "8hole_gate",
  "default_simulation": "baseline",
  "simulations": ["baseline", "rigid_gates"]
}
```

### 4.2 `geometry/geometry.json`

只负责“形状和空间”，不负责 spacing、角色、材料、数值参数：

```json
{
  "format": "sph-geometry",
  "version": 2,
  "units": "m",
  "domain": {"min": [-0.03, -0.03, -0.03], "max": [3.60, 3.34, 1.00]},
  "parts": [
    {"name": "gate_downstream", "geom": {"type": "stl", "file": "gate_downstream.stl"}},
    {"name": "dam", "geom": {"type": "stl", "file": "dam.stl"}},
    {"name": "wall_floor", "geom": {"type": "box", "min": [-0.03, -0.03, -0.03], "max": [3.60, 3.34, 0.00]}}
  ]
}
```

关键变化：`spacing` 从 geometry 移到 model。这样同一套 CAD 可以用不同粒子分辨率建多个 model，不会被迫改共享几何。

### 4.3 `simulation.json`：manifest

只做引用，不承载配置：

```json
{
  "format": "sph-simulation",
  "version": 2,
  "name": "baseline",
  "model": "model.json",
  "boundaries": "boundaries.json",
  "solver": "solver.json",
  "target": "target.json"
}
```

### 4.4 `model.json`：粒子建模

拥有 spacing、部件角色/材料、初始流体：

```json
{
  "format": "sph-model",
  "version": 2,
  "spacing": 0.01,
  "parts": {
    "gate_downstream": {
      "role": "elastic",
      "material": {"rho": 1000.0},
      "initial_velocity": [0, 0, 0]
    },
    "dam": {
      "role": "elastic",
      "material": {"rho": 1000.0},
      "initial_velocity": [0, 0, 0]
    },
    "wall_floor": {
      "role": "rigid",
      "material": {"rho": 1000.0}
    }
  },
  "initial_fluid": {
    "regions": [
      {
        "name": "water",
        "geom": {"type": "box", "min": [0.01, 0.01, 0.01], "max": [0.70, 3.30, 0.95]},
        "material": {"rho": 1000.0},
        "initial_velocity": [0, 0, 0]
      }
    ]
  }
}
```

约束：

- `parts` 必须覆盖 geometry 中所有部件名；
- `role` 只能是 `fluid` / `elastic` / `rigid`；
- 不出现 `layers`、`itype`、`hsml`、`dt`、host；
- `initial_fluid` 名字不能与 geometry 部件重名。

`role` 是物理角色，不是边界条件；它决定材料行为和默认 solver 编码，但文件本身不拥有 solver。

### 4.5 `boundaries.json`：边界

拥有域面和固体壁面离散，不拥有材料：

```json
{
  "format": "sph-boundaries",
  "version": 2,
  "domain": {
    "xmin": {
      "type": "inlet",
      "inlet": {
        "mode": "velocity",
        "value": 0.5,
        "profile": "uniform",
        "fluid_depth": 0.0,
        "density": 1000.0
      }
    },
    "xmax": {
      "type": "outlet",
      "outlet": {"pressure": 0.0, "fluid_depth": 0.0}
    },
    "ymin": {"type": "wall"},
    "ymax": {"type": "wall"},
    "zmin": {"type": "wall"},
    "zmax": {"type": "wall"}
  },
  "solid_boundaries": {
    "wall_floor": {"layers": 4},
    "dam": {"layers": 0},
    "gate_downstream": {"layers": 0}
  }
}
```

- `solid_boundaries` 是 `layers` 的唯一归属；`layers` 只对 rigid 壁面有意义，elastic
  部件填 0；
- 域面 schema 延续当前开放边界约定：一个 inlet + 一个 outlet，相对面；
- 边界文件不出现 `role`、`rho`、`velocity`。

### 4.6 `solver.json`：求解器数值配置

拥有 solver 家族、precision、hsml/dt、额外参数、itype 映射：

```json
{
  "format": "sph-solver",
  "version": 2,
  "family": "sph_cuda",
  "build": "2026.11.19",
  "precision": "fp64",
  "hsml": 0.01,
  "dt": 1e-5,
  "args": [],
  "output": {"format": "sphbin", "cadence": 500},
  "binary": {
    "local": "C:/build/sph_cuda.exe",
    "remote": "sph_cuda"
  },
  "itype_overrides": {
    "wall_floor": -2.0
  }
}
```

关键决定：

- `precision` 是唯一来源，`--fp32` 由 runner 生成，不再在 `args` 里重复；
- `hsml`/`dt` 是 solver 数值参数，不进 model；
- `itype_overrides` 是 solver 编码，不进 model/boundaries；
- `binary` 属于 solver 构建产物，不属于 target；target 只决定在哪执行。
- 如果同一 model 要跑 Windows 本机和 Linux 集群，使用两个 solver profile
  （例如 `solver-win.json` / `solver-linux.json`），不要往 target 里塞 solver 字段。

### 4.7 `target.json`：执行目标

只拥有机器和调度器：

```json
{
  "format": "sph-target",
  "version": 2,
  "mode": "ssh",
  "host": "gpu-a.example.com",
  "port": 22,
  "user": "sph",
  "ssh_key": "",
  "workdir": "/data/sph/8hole_gate/baseline",
  "scheduler": {
    "type": "slurm",
    "partition": "gpu",
    "account": "",
    "submit_args": ["--gres=gpu:1", "--time=01:00:00"],
    "env": {"CUDA_VISIBLE_DEVICES": "0"}
  },
  "notes": "A100 node"
}
```

- 不出现 solver 路径、solver 参数、hsml/dt；
- 改名 `target.json` 是有意的：避免继续把“服务器”当成“求解器配置”的容器。

## 5. 依赖方向

```text
geometry ──> model
    │           │
    └──────────> boundaries
                │
solver ─────────┼──> build(geometry, model, boundaries, solver)
                │
target ─────────┴──> run(build, target, solver.binary)
```

- `build` **不依赖 target**：同一份 deck 可以本机跑、SSH 跑、Slurm 跑；
- `target` 不依赖 model/boundary；
- `solver` 不依赖 host；
- 源文件不依赖 deck。

## 6. 构建产物与来源追踪

`builds/<build-id>/`：

```json
{
  "format": "sph-build",
  "version": 2,
  "build_id": "20261201-153000-a1b2c3",
  "simulation": "baseline",
  "created": "2026-12-01T15:30:00+08:00",
  "generator": "sph_preprocessor/2.0",
  "sources": {
    "geometry_sha256": "...",
    "model_sha256": "...",
    "boundaries_sha256": "...",
    "solver_sha256": "..."
  },
  "deck": {
    "file": "deck.sphbin",
    "sha256": "...",
    "particles": 3577828
  },
  "boundary_contract": {
    "file": "deck.sphbin.bc.json",
    "sha256": "..."
  },
  "counts": {"fluid": 2194500, "elastic": 468000, "rigid": 915328}
}
```

- `build.json` 是唯一可以回答“这个 deck 从哪来”的地方；
- 不再在 simulation 目录里手写或覆盖 `input.sphbin`；
- `target`/`run` 记录引用 build id，不再引用 simulation 的隐式 deck 路径。

`runs/<run-id>/run.json` 可选，记录 build、target、提交命令、job id、时间；不把 run 状态写回任何源文件。

## 7. 校验责任

| 层 | 校验内容 | 不允许知道 |
|---|---|---|
| Geometry | domain、部件名、STL 存在、盒体有效 | 角色、solver、host |
| Model | parts 覆盖、role、rho、initial fluid、spacing | layers、itype、hsml、host |
| Boundaries | 面类型、inlet/outlet 相对性、layers、domain 范围 | role、rho、solver |
| Solver | precision、hsml、dt、args、itype、binary | host、domain |
| Target | host/user/key/workdir/scheduler | hsml、role、boundary |
| Cross/build | spacing↔hsml、开放面 vs wall 部件、入口湿区、可生成性 | 无 |

Cross validator 是唯一允许同时看多个 spec 的层，输出带 `domain` 标签的 issues：

```text
[model]    parts 缺少 geometry 部件 "dam"
[boundary] xmin 是 inlet，但 geometry 在 xmin 面上有 wall_left
[solver]   hsml 0.01 与 model.spacing 0.02 不一致
[target]   ssh 模式缺少 ssh_key 且未配置 agent
```

## 8. UI 信息架构

左侧改为五块卡片，和文件同构：

```text
Workspace
  8hole_gate · 2 SIM · baseline

Model
  7 parts · 1 fluid · spacing 0.010 m          [编辑…]

Boundary
  x− inlet 0.5 m/s → x+ outlet                 [编辑…]

Solver
  sph_cuda · fp64 · h=0.01 · dt=1e-5           [编辑…]

Target
  local / gpu-a · slurm · /data/...             [编辑…]
```

对话框拆分：

- **Model dialog**：spacing、部件 role/material、初始流体；
- **Boundary dialog**：域面 + inlet/outlet + 每部件 `layers`；
- **Solver dialog**：binary、precision、hsml/dt、args、输出节奏、itype 高级映射；
- **Target dialog**：host/user/key/workdir/scheduler；
- **Build dialog**：选择 simulation，生成 build，显示 deck/BC hash 和计数；
- **Run dialog**：选择 build + target，上传 build 目录并提交。

属性检查器只编辑 Model 的部件属性；`layers` 移到 Boundary；`itype` 移到 Solver 的 Advanced 区，默认不显示。

## 9. C++ 接口边界（设计目标）

```cpp
struct GeometrySpec;
struct ModelSpec;
struct BoundarySpec;
struct SolverSpec;
struct TargetSpec;
struct SimulationManifest;

struct ResolvedCase {
    GeometrySpec geometry;
    ModelSpec model;
    BoundarySpec boundaries;
    SolverSpec solver;
};

struct BuildArtifact {
    QString buildDir;
    QString deckPath;
    QString boundaryContractPath;
    QJsonObject manifest;
};

struct Issue { Level level; QString domain; QString message; };

BuildArtifact buildDeck(const ResolvedCase&, const BuildOptions&, QString* error);
RunResult runBuild(const BuildArtifact&, const TargetSpec&, const SolverSpec&, QString* error);
```

- `ResolvedCase` 是只读运行时视图；
- 不再存在“保存 CaseModel 就写 simulation.json”的路径；
- UI 保存分别调用 `saveModel/SaveBoundaries/SaveSolver/SaveTarget`；
- `BuildArtifact` 不可手改。

## 10. 外部求解器契约（沿用并收紧）

Build 目录中的 deck 与 `.bc.json` 是执行输入：

```text
builds/<id>/deck.sphbin
builds/<id>/deck.sphbin.bc.json
builds/<id>/build.json
```

外部求解器只读 build 目录，不读 workspace：

1. 校验 `build.json` 的 `deck.sha256`；
2. 读取 `.bc.json`；
3. 在 inlet 面注入、outlet 面删除；
4. 按 `solver.json` 的 precision/hsml/dt 运行；
5. 结果写到 run 目录。

`target` 只用于把 build 目录送到机器和执行命令，不改变 deck 内容。外部求解器不读
`model.json` / `boundaries.json` / `target.json`，只读 build 目录；这样求解器侧接口稳定，
模型和机器都可以换。

## 11. v2 直接切换，不保留 v1 兼容

按你的选择，v2 loader **不接受** v1：

```text
sph_preprocessor: workspace v1 is no longer supported.
Expected: simulation.json format sph-simulation version 2.
See docs/WORKSPACE_V2.md.
```

旧字段的一次性手工映射（只作为迁移说明，不做兼容代码）：

| v1 字段 | v2 目标 |
|---|---|
| `boundary_conditions.<p>.role` | `model.json` `parts.<p>.role` |
| `boundary_conditions.<p>.rho` | `model.json` `parts.<p>.material.rho` |
| `boundary_conditions.<p>.velocity` | `model.json` `parts.<p>.initial_velocity` |
| `boundary_conditions.<p>.layers` | `boundaries.json` `solid_boundaries.<p>.layers` |
| `boundary_conditions.<p>.itype` | `solver.json` `itype_overrides.<p>` |
| `initial_conditions.fluid_regions` | `model.json` `initial_fluid.regions` |
| `deck.hsml`, `deck.dt` | `solver.json` `hsml`, `dt` |
| `simulation.json` 的 `domain_boundaries` | `boundaries.json` `domain` |
| `server.json` 的 `solver/local_solver/solver_args` | `solver.json` `binary/args` |
| `server.json` 的 host/user/key/workdir/launcher | `target.json` |
| `geometry.json` 的 `spacing` | `model.json` `spacing` |
| simulation 目录的 `input.sphbin` | `builds/<id>/deck.sphbin` |

旧 workspace 需要手工迁移或重新生成；不做自动转换、不做双格式读写。

## 12. 测试矩阵

| 测试 | 验证 |
|---|---|
| Geometry roundtrip | domain/parts 不变，无 role/solver 字段 |
| Model roundtrip | spacing/roles/initial fluid 不变，无 layers/itype |
| Boundary roundtrip | 域面/相对性/layers 不变，无 role/rho |
| Solver roundtrip | precision/hsml/dt/itype/binary 不变，无 host |
| Target roundtrip | host/scheduler 不变，无 solver 字段 |
| Cross validator | spacing vs hsml、开放面 vs wall、覆盖缺失 |
| Build provenance | source hashes、deck hash、BC hash、counts |
| Build immutability | 生成不修改源目录 |
| Boundary contract | inlet/outlet、profile、pressure、sha256 |
| Runner command | direct/Slurm/PBS 只读 build+target+solver |
| v1 rejection | 明确报错，不尝试猜测 |

## 13. 实施阶段（后续，不在本轮）

1. **Schema freeze**：落 v2 fixtures，先写测试，不接 UI。
2. **Spec + IO**：五类 spec 的读写与 cross validator；移除 v1 loader。
3. **ResolvedCase/build**：`CaseModel` 降级为 resolved view；generator 改成只吃 resolved case；build 目录与 provenance。
4. **UI split**：Model/Boundary/Solver/Target 四卡片和对话框；属性检查器去掉 layers/itype。
5. **Run**：run dialog 选择 build+target；上传 build 目录；solver 配置只从 solver.json 来。
6. **删除旧路径**：`server.json` 不再含 solver；simulation 目录不再允许 `input.sphbin`；更新文档和截图。

## 14. 验收标准

- 改 `solver.json` 不会修改 `model.json` / `boundaries.json` / `target.json`；
- 改 inlet/outlet 不会修改 solver/target；
- 换 target 不需要重新生成 deck；
- 重新生成 deck 不修改 simulation 源目录；
- 任意一个 deck 都能通过 `build.json` 追溯到四个源文件 hash；
- UI 的 Target 对话框里看不到 solver 路径/参数；
- UI 的 Solver 对话框里看不到 host/workdir；
- Boundary 对话框里看不到 role/rho；
- v1 workspace 打开时明确失败，不产生半迁移状态。

## 15. 非目标

- 不做 v1/v2 双读写，也不在 loader 里猜旧格式；
- 不把 deck 当成可手改的源文件；
- 不让 target 知道 hsml/dt/role/rho；
- 不让 solver 知道 host/workdir；
- 不把 `layers` 放回 Model 或 Solver；
- 不把 `itype` 暴露成普通物理属性。
