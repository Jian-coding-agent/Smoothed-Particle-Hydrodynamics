@echo off
rem three.js 粒子动画渲染器 —— Windows 入口
rem 用法：make-video.bat <render|encode|run|doctor|selftest> [参数...]
setlocal
set "HERE=%~dp0"
set "PY=python"
where py >nul 2>nul
if not errorlevel 1 (
  py -3 -c "import sys" >nul 2>nul
  if not errorlevel 1 set "PY=py -3"
)
%PY% "%HERE%make_video.py" %*
exit /b %errorlevel%
