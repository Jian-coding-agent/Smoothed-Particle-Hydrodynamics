@echo off
chcp 65001 >nul
call "%~dp0make-video.bat" selftest %*
pause
