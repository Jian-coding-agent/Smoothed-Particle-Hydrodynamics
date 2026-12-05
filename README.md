# Smoothed Particle Hydrodynamics (SPH)

**A 3D SPH fluid–structure interaction solver: a reference CPU implementation and a validated CUDA port.**

English documentation

---

This repository contains a weakly compressible SPH solver with Riemann-solver
pair interactions, a total-Lagrangian solid with Kelvin–Voigt friction, and a
mirror-Riemann fluid–structure coupling.  It comes in two forms:

* **`cpu/`** — the original single-translation-unit C++/OpenMP reference solver
  (`1.cpp`, double precision).  This is the correctness baseline.
* **`cuda/`** — a CUDA port of the same physics, templated on the scalar type so
  that one binary runs in **fp64** (default) or **fp32**, selected at run time.

Both read the same `input.dat` (237,298 particles: 101,250 fluid, 60,320 solid
and 75,728 wall particles; 11.1 M neighbour pairs at t = 0) and step with a
fixed `dt = 1e-5`.  The CPU reference writes `result<N>.dat` every 50 steps; the
CUDA port writes the self-describing `result<N>.sphbin` every 500 steps.

## Performance

Measured on an NVIDIA RTX 5080 (`sm_120`), CUDA 13.3, 237,298 particles:

| implementation | precision | ms/step | vs 32-thread CPU | accuracy |
|---|---|---:|---:|---|
| `cpu/` | fp64 | 163 | 1x | reference |
| `cuda/` | fp64 | **5.01** | **33x** | matches the reference to the printed precision |
| `cuda/` | fp32 | **1.64** | **100x** | solid `p` median 0.01 Pa, `x` within 1e-6 m |

The CPU figure is the wall clock of a 500-step run (81.4 s incl. 10 result files)
on the same machine: 16-core Ryzen 9 9950X, 32 OpenMP threads.  Two runs of the
CUDA build with identical settings produce **byte-identical** `result*.dat`, in both
precisions.  The CPU reference does not: its OpenMP dynamic schedule changes the
summation order, so `p` varies by up to ~1e-3 Pa between runs -- that is the noise
floor any GPU-vs-CPU comparison has to be read against
([`docs/algorithm-cpu-vs-gpu.md`](docs/algorithm-cpu-vs-gpu.md) sec. 7.6).

> The CUDA figures above are from the fixed-case build (237 298 particles, text
> I/O).  The current port is runtime-sized -- counts and the neighbour grid come
> from the deck -- and reads/writes a self-describing binary container; the
> new-case (1 203 508 particles) measurements are in
> [`cuda/docs/BINARY_IO.md`](cuda/docs/BINARY_IO.md).

## How it works

The port keeps the reference scheme unchanged and reorganises it for the GPU:

* every pair interaction is evaluated in **gather** form (one thread per
  particle), which makes the per-step work a handful of kernels with no
  atomics;
* a uniform cell list provides the neighbour candidates, with the exact distance
  test used only for survivors of a float pre-filter (compiled out in the fp32
  build, where the exact test is already float);
* solid/solid pairs are **precomputed once** in reference configuration (the
  total-Lagrangian formulation makes them constant), turning the two solid
  kernels into flat slot-major (ELL) loops;
* the result writer formats with `std::to_chars` on worker threads.

See [`cuda/docs/DESIGN.md`](cuda/docs/DESIGN.md) for the full derivation,
including the reference behaviours that had to be reproduced exactly.

## Validation

Against the reference `result0..9.dat` (500 steps):

* `x0 x1 x2`, `rho`, `mass`, `itype`, `X0`, `rho0` — **no differences** at the
  printed precision;
* `p` — max abs **1e-3**;  `vx` — max abs **1e-9**.

Against a pristine CPU run to 3000 steps (past fluid/plate contact at step 566):
`p` max abs **1e-2**, `vx` **1e-9** (the CPU's own run-to-run spread is the same
size).  After one step, intermediate arrays agree to 2.2e-15 … 2.5e-8; the
CUDA build is also clean under `compute-sanitizer` (`memcheck`, `initcheck`,
`racecheck`, `synccheck`).

The static solid pair list has its own regression test — a rigid translation of
the solid must not change the list nor any stress:

```bat
python cuda\tools\check_rigid_translation.py --exe cuda\build\sph_cuda.exe --input input.dat
```

## Quick start

### CUDA version

Requirements: NVIDIA GPU (`sm_70` or newer), CUDA 13.x, MSVC 2019/2022/2026 with
the C++ workload, CMake ≥ 3.24.

```bat
cd cuda
build.bat
```

Then run from the **repository root**, because the solver reads `input.dat` from
the current directory:

```bat
set SPH_MAXSTEP=500
cuda\build\sph_cuda.exe          :: fp64
cuda\build\sph_cuda.exe --fp32   :: single precision
```

This writes `result0.sphbin` … (one file every 500 steps by default; set
`SPH_OUTCADENCE=N` for another cadence, or 0 for no frames) into the current
directory.  `cuda\build\sph_cuda.exe --help` lists the other options, and
`cuda\README.md` documents the environment switches, including `SPH_RANKS=K` (or
`SPH_RANKS=auto`) for the multi-GPU driver.  With more than one rank the results
are **byte-identical** to the single-GPU run -- that is the validation standard
the driver is tested against.

### CPU reference

Requirements: Visual Studio 2019 (v142) or newer with the C++ workload, and
CMake ≥ 3.20.

```bat
cd cpu
build.bat
cd ..
set SPH_MAXSTEP=500
cpu\build\Release\SPH.exe
```

The CPU run is much slower (about 105 s for 500 steps at 32 threads).  Use
`SPH_THREADS` to limit the thread count and `SPH_MAXSTEP` to stop early.

## Making a deck from CAD

The `Input_3D` preprocessor places particles with one hand-written loop nest per
block, so every new case is a C++ edit.  `tools/geom2deck.py` takes the same
information a CFD preprocessor takes -- a domain, a spacing, a fluid region and
a set of STL parts or boxes -- voxelises the parts onto the particle lattice and
writes the deck, ordered fluid | solid | wall:

```bat
python cases\make_8hole_gate.py                          :: the case as 56 boxes
python tools\geom2deck.py cases\8hole_gate.json --sphbin input.sphbin
python tools\geom2deck.py cases\8hole_gate.json --check ref.sphbin
python tools\test_geom2deck.py                           :: self-test
```

The 8-hole deck it generates is the one `1.cpp` produces: 3,715,828 particles in
the same lattice cells, and the text deck has the same bytes and the same set of
lines (only the order inside a block differs).  500 solver steps of the two decks
agree to 2.4e-7 m per particle.  [`docs/GEOMETRY_INPUT.md`](docs/GEOMETRY_INPUT.md)
(Chinese) covers the case-file format, the role -> itype mapping, the measured
accuracy on curved surfaces, and the limitations -- the particle lattice has no
FAVOR-style area/volume fractions, so a solid boundary is a half-spacing
staircase.

CAD usually arrives as STEP rather than STL.  [`tools/step2stl.py`](tools/step2stl.py)
converts an AP203/AP214 B-rep whose faces are planes or cylinders and whose edges
are lines, circles or ellipses (milled and bent-sheet parts, not free-form
surfaces):

```bat
python tools\step2stl.py part.stp --out part.stl      :: --info for statistics only
```

It refuses B_SPLINE/TORUS faces instead of approximating them, checks that every
mesh edge is shared by exactly two triangles, and writes outward normals; the
STEP file's own units are kept, so a millimetre part needs `"scale": 0.001` in
the case JSON.  On the sample tooth strip (`cases/drip_microchannel/chi/`) a
55-face B-rep becomes 2 248 triangles, watertight, 14.90 mm3 of solid inside a
28.04 mm3 bounding box.

## C++/Qt pre/postprocessor

[`tools/preprocessor`](tools/preprocessor/) is a **pure C++17 / Qt 6** desktop
workbench -- no Python is involved at build or run time.  It has a **前处理** tab
and a **后处理** tab.  Pre-processing is organized as a **workspace**:

```
workspace/
  workspace.json
  geometry/geometry.json      shared domain, spacing, 3D bodies and layout
    gate_*.stl, dam.stl     elastic bodies (sample workspace)
  simulations/<name>/         per-case boundary conditions and initial fluid
    simulation.json
    server.json               compute server / SSH / launcher target
```

The GUI switches between named simulations, edits shared geometry once, previews
fluid/elastic/rigid parts in 3D, validates the result, and writes `.sphbin` or
text decks in a background thread.  The property inspector has a rule-based
**智能修改几何** action that snaps boxes to the particle lattice, clamps them into
the domain, repairs reversed/thin boxes and fits STL bounding boxes, with a
one-step undo.  An optional **AI 修改…** skill sends the selected part/domain context
to an OpenAI-compatible chat-completions API, accepts only a constrained JSON
operation list, and previews the result before applying.  API URL/model/key are
configured in the UI; the key stays in local QSettings or `SPH_LLM_API_KEY`, never
in the workspace.  The **边界条件** card sets one opposite inlet/outlet face pair
(velocity or flow rate, uniform or parabolic profile, fluid depth, outlet
pressure); generation writes a `<deck>.bc.json` contract for the external
solver, which performs the actual particle injection and deletion.  The
Workspace card also has **运行…**: it uses Windows OpenSSH
to select a remote folder, upload the `.sphbin` deck and an optional solver binary,
then launch directly / via Slurm / via PBS on the current simulation's server.
Each simulation keeps its own part roles,
`layers`/`itype`/`rho`/`velocity`, initial fluid regions and `hsml`/`dt`; the
domain, spacing and CAD layout stay common.  Each simulation also has its own
`server.json` (local or SSH, workdir, local/remote solver, direct/Slurm/PBS
launcher, env), editable from the Workspace card.  The same card's **运行…**
dialog browses the remote directory over OpenSSH, uploads the generated `.sphbin`
and solver, and launches it directly or through Slurm/PBS.  It needs an SSH
key/agent and a Linux-compatible solver binary; remote results are not
downloaded automatically.

The **后处理** tab opens `result*.sphbin` (4-field CUDA results) or
`result*.dat` (4/14-column text), plays frames, colors the point cloud by
pressure/velocity/density/itype, edits the color range and exports the current
view as PNG.  Large animations are loaded one frame at a time with a configurable
display-point budget.

![SPH Workbench pre-processing](tools/preprocessor/docs/preprocessor-main.png)

![SPH Workbench post-processing](tools/preprocessor/docs/preprocessor-post.png)

```bat
tools\preprocessor\build.bat
tools\preprocessor\run.bat
```

The build script uses Qt's MinGW kit (set `QTDIR` if it is not under
`C:\Qt\6.10.1\mingw_64`), compiles the GUI, CLI and UI test, and deploys the Qt
runtime next to the executables.  It opens
[`cases/8hole_gate_workspace`](cases/8hole_gate_workspace/) by default, which
contains `baseline`, `rigid_gates` and `one-gate` simulations over the same
geometry, each with its own `server.json`.
See [`tools/preprocessor/README.md`](tools/preprocessor/README.md) for the
workspace schema, workflow, server fields, pre/post-processing usage, validation
rules and limitations.  The old single-file `cases/8hole_gate.json` format remains
readable.

To jump straight to results from a terminal:

```bat
sph_preprocessor.exe --post path\to\result_dir
```

The C++ generator is a direct port of the `geom2deck.py` lattice/flood-fill
logic.  The legacy 8-hole case still produces the same **byte-for-byte**
`.sphbin` and 211 MB text deck as the Python tool; both the box and STL paths
were checked.  The checked-in workspace is now a one-gate variant: its
`baseline` deck totals 3,577,828 particles (2,194,500 fluid, 468,000 elastic,
915,328 rigid).  `build\bin\sph_deck_cli.exe` exposes the same
generator with `--workspace DIR [--simulation NAME]` or a legacy case JSON.

## Repository layout

```
input.dat                shared input deck (237,298 particles, ~21 MB)
cpu/                     reference solver: 1.cpp, CMake project, build scripts
cuda/                    CUDA port: src/, CMakeLists.txt, build.bat
  docs/DESIGN.md         design, porting notes, validation, performance analysis
  docs/CHECKPOINT.md     single-GPU restart container and what it carries
tools/
  geom2deck.py           build a deck from CAD (STL) or boxes
  test_geom2deck.py      self-test for the above
  preprocessor/          C++17/Qt 6 pre/post workbench: workspace, 3D preview, results
cases/
  8hole_gate.json        legacy single-file 8-hole gate case
  8hole_gate_workspace/  workspace: shared geometry (elastic STLs) + simulations + servers
  make_8hole_gate.py     regenerates the legacy JSON from parameters
docs/
  CUDA_PORT_ANALYSIS.md  source analysis and porting plan
  GEOMETRY_INPUT.md      geometry-driven particle placement (Chinese)
```

## Documentation

| document | contents |
|---|---|
| [`cuda/docs/DESIGN.md`](cuda/docs/DESIGN.md) | algorithm mapping, precision template, validation, measured performance, remaining work |
| [`docs/CUDA_PORT_ANALYSIS.md`](docs/CUDA_PORT_ANALYSIS.md) | analysis of `1.cpp` and the initial porting plan |
| [`docs/algorithm-cpu-vs-gpu.md`](docs/algorithm-cpu-vs-gpu.md) | how each implementation computes a step, why the GPU is faster, performance across machines |
| [`cuda/README.md`](cuda/README.md) | CUDA build, run options, diagnostics |
| [`cuda/docs/CHECKPOINT.md`](cuda/docs/CHECKPOINT.md) | restart container, what it stores, why a result file cannot resume |
| [`docs/GEOMETRY_INPUT.md`](docs/GEOMETRY_INPUT.md) | geometry-driven particle placement (Chinese) |
| [`tools/preprocessor/README.md`](tools/preprocessor/README.md) | C++/Qt workbench: workspace, server, generation, post-processing and tests |
| [`cpu/README.md`](cpu/README.md) | CPU project, build matrix, troubleshooting |
| [`cpu/QUICKSTART.txt`](cpu/QUICKSTART.txt) | one-page CPU quick start |

## Notes

* **The CUDA port follows a newer version of the case than `cpu/1.cpp`.**  The
  port reflects a fluid particle at `z > 1.0` and re-enables the solid wall clamp
  (`SPH_SOLDBOX`, default bounds of the 3.7M case); `1.cpp` is still the old case
  (it clamps the solid at step 193 and writes text every 50 steps).  The port's
  correctness baseline is therefore the *physics*, not a byte-for-byte match with
  the committed `1.cpp` past the first 500 steps; the diff that defines the new
  case should be committed with it.
* `result*.sphbin` column 4 (the pressure) is the value the step *used*, i.e. it
  is one update older than `x`, `vx` and `rho` in the same record.  `p` is
  therefore not `c0^2 (rho - 1000)`; this reproduces the reference solver exactly.
* The 500-step reference results (`result0..9.dat`, ~200 MB) are **not** stored
  in the repository.  Regenerate them with the CPU solver and compare with
  `cpu\tools\CompareResults.exe <workdir> <reference-dir>`.
* The build scripts target Windows/MSVC; the CUDA sources themselves are
  ordinary CUDA C++.
* `input.dat` is a 14-column text deck; the solver reads and writes it relative
  to the working directory.
* Reviews of the port live in `review/Claude/`; the findings they raise are
  tracked there (and, once fixed, in `cuda/docs/DESIGN.md`).

## License

MIT — see [LICENSE](LICENSE).
