# Reproduce the two-phase dam break end to end.
#
#   pwsh -File cases\dambreak_2p\run.ps1 -Out _local\dam2p\run3
#
# Needs the three-phase build (hsml 5 mm, dt 5 us):
#   _local\vid\build-3p4\sph_cuda.exe
# and the same command with SPH_PHASE3=0 / SPH_TVF=0 for the single-phase
# control; see the README for the exact environment of both runs.

param(
    [string]$Out = "_local\dam2p\run3",
    [string]$Exe = "_local\vid\build-3p4\sph_cuda.exe",
    [switch]$SinglePhase
)

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
Set-Location $root

$deck = "cases\dambreak_2p\input.sphbin"
$hydro = "cases\dambreak_2p\input_hydro.sphbin"
$exePath = Join-Path $root $Exe

# 1. deck + hydrostatic initial density --------------------------------------
python tools\geom2deck.py cases\dambreak_2p\case.json --sphbin $deck --hsml 0.005 --dt 5e-6
python cases\dambreak_2p\init_hydrostatic.py --deck $deck --out $hydro --level 0.40 --c 48

New-Item -ItemType Directory -Force $Out | Out-Null
Copy-Item $hydro (Join-Path $Out "input.sphbin") -Force

# 2. run ---------------------------------------------------------------------
$env:SPH_WALL_BC = "adami"
$env:SPH_REINIT_EVERY = "0"
$env:SPH_MAXSTEP = "200000"       # 1.0 s at dt = 5 us
$env:SPH_OUTCADENCE = "1000"      # one frame every 5 ms -> 200 frames
$env:SPH_OUT_F32 = "1"
$env:SPH_STEPTIME = "1"
if ($SinglePhase) {
    $env:SPH_PHASE3 = "0"
    $env:SPH_TVF = "0"
} else {
    $env:SPH_PHASE3 = "1"
    $env:SPH_TVF = "1"            # light-phase density summation + transport velocity
}

Push-Location $Out
& $exePath input.sphbin --fp32
Pop-Location

# 3. metrics -----------------------------------------------------------------
if ($SinglePhase) {
    python cases\dambreak_2p\analyze.py --deck cases\dambreak_1p\input.sphbin `
        --dir $Out --out (Join-Path $Out "metrics.csv")
} else {
    python cases\dambreak_2p\analyze.py --deck $deck `
        --dir $Out --out (Join-Path $Out "metrics.csv")
}
