<#
  滴灌微水道算例 -- 一键运行脚本

  用法（在仓库根目录或任意目录都可以）：
      powershell -ExecutionPolicy Bypass -File cases\drip_microchannel\run.ps1
      ... -WallBC legacy        # 换壁面条件（默认 adami）
      ... -Steps 200000         # 步数（默认 200000 = 0.4 s）
      ... -Precision fp32
      ... -NoBuild              # 已有 cuda\build_micro\sph_cuda.exe 时跳过编译

  产物：_runs\drip_<壁面条件>\ 下的 result*.sphbin、post.csv、profile.png
#>
param(
    [ValidateSet("adami", "legacy", "dbp")] [string]$WallBC = "adami",
    [int]$Steps = 200000,
    [ValidateSet("fp32", "fp64")] [string]$Precision = "fp32",
    [int]$Cadence = 2500,
    [double]$Nu = 1e-6,
    [double]$Eta = 0.0,
    [double]$GridMargin = 0.002,
    [string]$OutDir = "",
    [switch]$NoBuild
)

$ErrorActionPreference = "Stop"
$root = Resolve-Path (Join-Path $PSScriptRoot "..\..")
$case = Join-Path $PSScriptRoot "case.json"
$deck = Join-Path $PSScriptRoot "deck.sphbin"
$exe = Join-Path $root "cuda\build_micro\sph_cuda.exe"

# 微尺度几何是编译期常量（hsml=1e-4, dt=2e-6, c0=12），必须用 micro 版本
if (-not $NoBuild -and -not (Test-Path $exe)) {
    Write-Host "[1/4] 编译微尺度求解器 (cuda\build_micro.bat) ..."
    & cmd /c "`"$root\cuda\build_micro.bat`""
    if (-not (Test-Path $exe)) { throw "编译失败：$exe 不存在" }
}

if (-not (Test-Path $deck)) {
    Write-Host "[2/4] 生成 deck ..."
    python (Join-Path $root "tools\geom2deck.py") $case --sphbin $deck `
        --hsml 1e-4 --dt 2e-6
    if (-not (Test-Path $deck)) { throw "deck 生成失败" }
}

if ($OutDir -eq "") { $OutDir = Join-Path $root "_runs\drip_$WallBC" }
New-Item -ItemType Directory -Force -Path $OutDir | Out-Null
Copy-Item $deck (Join-Path $OutDir "deck.sphbin") -Force

# 短算例也能出约 40 帧，便于后处理
$effCadence = [math]::Min($Cadence, [math]::Max(1, [int]($Steps / 40)))

Write-Host "[3/4] 运行：$Steps 步，$WallBC 壁面条件，nu=$Nu，eta=$Eta"
Push-Location $OutDir
$env:SPH_MAXSTEP   = "$Steps"
$env:SPH_OUTCADENCE = "$effCadence"
$env:SPH_OUT_F32   = "1"
$env:SPH_ETA       = "$Eta,$Eta"
$env:SPH_NU        = "$Nu"
$env:SPH_GRID_MARGIN = "$GridMargin"
$env:SPH_WALL_BC   = $WallBC
try {
    & cmd /c "`"$exe`" deck.sphbin --$Precision > run.log 2>&1"
    if ($LASTEXITCODE -ne 0) { throw "求解器返回 $LASTEXITCODE，见 run.log" }
} finally {
    Pop-Location
}

Write-Host "[4/4] 后处理 ..."
$discard = [math]::Round([math]::Min(0.12, 0.25 * $Steps * 2e-6), 4)
python (Join-Path $PSScriptRoot "post.py") $OutDir --discard $discard `
    --csv (Join-Path $OutDir "post.csv") --png (Join-Path $OutDir "profile.png") |
    Tee-Object -FilePath (Join-Path $OutDir "post.log")
if ($LASTEXITCODE -ne 0) { Write-Warning "后处理返回 $LASTEXITCODE（短算例可忽略）" }
Write-Host "完成：$OutDir"
