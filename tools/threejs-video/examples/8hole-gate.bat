@echo off
chcp 65001 >nul
setlocal
rem ============================================================
rem  3.7M 8 孔闸门：1080p / 60fps
rem  把下面三行改成自己的目录即可；SRC 里要有 result*.sphbin
rem ============================================================
set "SRC=D:\runs\run_30s"
set "OUT=D:\shots\8hole-3p7m"
set "VIDEO=D:\shots\8hole-3p7m.mp4"

if not exist "%SRC%" (
  echo 找不到源目录：%SRC%
  echo 请先编辑本脚本里的 SRC / OUT / VIDEO 三行。
  pause
  exit /b 2
)

call "%~dp0..\make-video.bat" run ^
  --src "%SRC%" ^
  --out "%OUT%" ^
  --video "%VIDEO%" ^
  --batch 20 --mem 2 ^
  --keep auto ^
  --w 1920 --h 1080 --dpr 1 --size 3.2 ^
  --theta 3.62 --phi 1.26 --radius 7.5 ^
  --range manual --vmin -5000 --vmax 5000 ^
  --box -0.03,-0.03,-0.03,3.60,3.34,1.00 ^
  --ax x(m),y(m),z(m) --val p ^
  --fps 60 --crf 10

pause
