@echo off
chcp 65001 >nul
setlocal
cd /d "%~dp0..\.."
if not exist "%~dp0build\bin\sph_preprocessor.exe" (
  call "%~dp0build.bat"
  if errorlevel 1 exit /b 1
)

rem The build step deploys the Qt DLLs next to the exe.  These PATH entries are
rem only a fallback for a tree built without windeployqt.
if not defined QTDIR set "QTDIR=C:\Qt\6.10.1\mingw_64"
if exist "%QTDIR%\bin" set "PATH=%QTDIR%\bin;%PATH%"
if exist "C:\Qt\Tools\mingw1310_64\bin" set "PATH=C:\Qt\Tools\mingw1310_64\bin;%PATH%"

rem Launch detached with stdio redirected to a log.  This also avoids a console
rem window and makes the launch reliable from shells that do not provide a
rem console for a Windows-subsystem GUI process.
set "LOGDIR=%LOCALAPPDATA%\SPH\PreProcessor"
if not exist "%LOGDIR%" mkdir "%LOGDIR%" >nul 2>nul
start "" /b cmd /c ""%~dp0build\bin\sph_preprocessor.exe" > "%LOGDIR%\gui.log" 2>&1"
endlocal
