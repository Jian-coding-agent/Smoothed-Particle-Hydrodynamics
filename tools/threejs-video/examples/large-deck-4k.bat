@echo off
chcp 65001 >nul
setlocal
rem ============================================================
rem  16M 级 deck：4K 超采样 -> 1080p，60fps
rem  16M 帧 float32 单帧约 256 MB，所以 --batch 压到 4，--mem 4。
rem  如果 result 是 float64（512 MB/帧），把 --batch 改成 2。
rem  --keep auto 会按 header 的 ntotal+solnum 丢掉壁面点（16M 通常只剩 8-11M）。
rem ============================================================
set "SRC=D:\runs\run_16m"
set "OUT=D:\shots\16m"
set "VIDEO=D:\shots\16m-60fps.mp4"

if not exist "%SRC%" (
  echo 找不到源目录：%SRC%
  echo 请先编辑本脚本里的 SRC / OUT / VIDEO 三行。
  pause
  exit /b 2
)

rem  机位 / 色标 / 边框跟具体 deck 有关，第一次先跑 --from 0 --to 1 两张看构图，
rem  再把 --theta / --phi / --radius / --box 补成和参考视频一致的值。
call "%~dp0..\make-video.bat" run ^
  --src "%SRC%" ^
  --out "%OUT%" ^
  --video "%VIDEO%" ^
  --batch 4 --mem 4 ^
  --keep auto ^
  --w 1920 --h 1080 --dpr 2 --size 3.2 ^
  --range auto ^
  --ax x(m),y(m),z(m) --val p ^
  --fps 60 --crf 10

pause
