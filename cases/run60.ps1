# run60.ps1 — run (or resume) one 60 s case: pump or turbine.
# usage: pwsh -File cases\run60.ps1 -Case pump|turbine
param([Parameter(Mandatory = $true)][ValidateSet('pump', 'turbine')][string]$Case)

$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $MyInvocation.MyCommand.Path      # cases/
$dir = Join-Path $root ($Case + '_case')
$exe = Join-Path $root '..\_local\vid\build-fine\sph_cuda.exe'
Set-Location $dir

$target = 12000000          # 60 s at dt = 5e-6
$chk = "60s_$Case.chk"
$done = 0
if (Test-Path $chk) {
    $done = [int64](python -c "import struct;print(struct.unpack('<q', open(r'$chk','rb').read()[40:48])[0])")
}
$remaining = $target - $done
if ($remaining -le 0) {
    Write-Host "60s_${Case}: already complete ($done steps in $chk)"
    exit 0
}

$env:SPH_ROTOR_TAG = '-3'
$env:SPH_MAXSTEP = "$remaining"
$env:SPH_OUTCADENCE = '10000'     # 0.05 s per frame -> 1200 frames
$env:SPH_OUT_F32 = '1'
$env:SPH_STEPTIME = '1'
$env:SPH_SOLDBOX = 'off'
$env:SPH_CKPT = $chk
$env:SPH_CKPT_EVERY = '50000'    # every 0.25 s of physics
if ($Case -eq 'pump') { $env:SPH_ROTOR = '0,0.03,0,0,1,0,80' }
else                  { $env:SPH_ROTOR = '0.20,0.03,0.15,0,1,0,-12.0' }
if ($done -gt 0) {
    $env:SPH_CKPT_IN = $chk
    Write-Host "60s_${Case}: resuming from step $done ($remaining steps left)"
}
else {
    Remove-Item Env:SPH_CKPT_IN -ErrorAction SilentlyContinue
    Remove-Item result*.sphbin -ErrorAction SilentlyContinue
    Write-Host "60s_${Case}: fresh start, $remaining steps"
}
& $exe input.sphbin --fp32
exit $LASTEXITCODE
