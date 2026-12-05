# run_chain.ps1 — run the three long cases SEQUENTIALLY (one owns the GPU at a
# time; 3-way parallelism made each step 10x slower).  Pump and turbine resume
# from their checkpoints automatically; turbine_v2 has no checkpoint (free
# rotor) and restarts from zero.
# usage: pwsh -File cases\run_chain.ps1

$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $MyInvocation.MyCommand.Path      # cases/

Write-Host '=== chain: pump 60 s ==='
& (Join-Path $root 'run60.ps1') -Case pump
if ($LASTEXITCODE -ne 0) { throw "pump failed ($LASTEXITCODE)" }

Write-Host '=== chain: turbine 60 s ==='
& (Join-Path $root 'run60.ps1') -Case turbine
if ($LASTEXITCODE -ne 0) { throw "turbine failed ($LASTEXITCODE)" }

Write-Host '=== chain: turbine_v2 15 s (free rotor, no checkpoint) ==='
$dir = Join-Path $root 'turbine_v2_case'
Set-Location $dir
Remove-Item result*.sphbin -ErrorAction SilentlyContinue
$env:SPH_ROTOR = '0.18,0.03,0.15,0,1,0,0'
$env:SPH_ROTOR_FREE = '1'
$env:SPH_ROTOR_FRICTION = '0.004'
$env:SPH_ROTOR_TAG = '-3'
$env:SPH_MAXSTEP = '3000000'
$env:SPH_OUTCADENCE = '2000'
$env:SPH_OUT_F32 = '1'
$env:SPH_STEPTIME = '1'
$env:SPH_SOLDBOX = 'off'
Remove-Item Env:SPH_CKPT -ErrorAction SilentlyContinue
Remove-Item Env:SPH_CKPT_IN -ErrorAction SilentlyContinue
Remove-Item Env:SPH_CKPT_EVERY -ErrorAction SilentlyContinue
& (Join-Path $root '..\_local\vid\build-fine2\sph_cuda.exe') input.sphbin --fp32
exit $LASTEXITCODE
