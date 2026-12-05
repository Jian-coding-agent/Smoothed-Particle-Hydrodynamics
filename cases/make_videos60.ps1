# make_videos60.ps1 — post-processing for the long runs:
#   filter frames (fluid + rotor) -> threejs-video 1.0.0 -> mp4
# usage: pwsh -File cases\make_videos60.ps1 [-Case pump|turbine|turbine_v2|all]
param([string]$Case = 'all')

$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $MyInvocation.MyCommand.Path          # cases/
$tool = Join-Path $root '..\tools\threejs-video\make_video.py'
$py = 'python'

function Make-One($name, $caseDir, $vmin, $vmax, $box, $title) {
    Write-Host "=== $name ==="
    $frames = Join-Path $root "..\_local\vid\frames3d60_$name"
    & $py (Join-Path $root 'filter_frames.py') $caseDir $frames (Join-Path $caseDir 'input.sphbin')
    if ($LASTEXITCODE -ne 0) { throw "filter failed for $name" }
    $shots = Join-Path $root "..\_local\vid\shots3d60_$name"
    $video = Join-Path $root "..\粒子动画-$title-60s-3D.mp4"
    & $py $tool run --src $frames --out $shots --video $video `
        --keep auto --range manual --vmin $vmin --vmax $vmax `
        --w 1920 --h 1080 --box $box --fps 60 --workers 2
    if ($LASTEXITCODE -ne 0) { throw "render failed for $name" }
    Write-Host "done: $video"
}

switch ($Case) {
    'pump' { Make-One 'pump' (Join-Path $root 'pump_case') 0 50000 `
              '-0.30,-0.005,-0.30,0.30,0.065,0.30' '水泵' }
    'turbine' { Make-One 'turbine' (Join-Path $root 'turbine_case') 0 8000 `
              '-0.30,-0.005,-0.05,0.55,0.065,0.90' '水轮机' }
    'turbine_v2' { Make-One 'turbine_v2' (Join-Path $root 'turbine_v2_case') 0 8000 `
              '-0.45,-0.005,-0.05,0.70,0.065,0.90' '水轮机-自由转轮' }
    'all' {
        Make-One 'pump' (Join-Path $root 'pump_case') 0 50000 `
              '-0.30,-0.005,-0.30,0.30,0.065,0.30' '水泵'
        Make-One 'turbine' (Join-Path $root 'turbine_case') 0 8000 `
              '-0.30,-0.005,-0.05,0.55,0.065,0.90' '水轮机'
        Make-One 'turbine_v2' (Join-Path $root 'turbine_v2_case') 0 8000 `
              '-0.45,-0.005,-0.05,0.70,0.065,0.90' '水轮机-自由转轮'
    }
    default { throw "unknown case $Case" }
}
