@echo off
chcp 65001 >nul
setlocal
cd /d "%~dp0"

rem Point QTDIR at your Qt 6 MinGW kit if it is not the default location.
if "%QTDIR%"=="" set "QTDIR=C:\Qt\6.10.1\mingw_64"
if not exist "%QTDIR%\bin\qmake.exe" (
  echo [SPH] Qt 6 MinGW kit not found at "%QTDIR%".
  echo Set QTDIR to the folder containing bin\qmake.exe and run this script again.
  pause
  exit /b 1
)

for %%I in ("%QTDIR%\..\..") do set "QTROOT=%%~fI"
set "MINGW=%QTROOT%\Tools\mingw1310_64"
set "NINJA=%QTROOT%\Tools\Ninja\ninja.exe"
if not exist "%MINGW%\bin\g++.exe" (
  echo [SPH] MinGW not found at "%MINGW%".
  pause
  exit /b 1
)
if not exist "%NINJA%" (
  echo [SPH] Ninja not found at "%NINJA%".
  pause
  exit /b 1
)

set "PATH=%QTDIR%\bin;%MINGW%\bin;%QTROOT%\Tools\Ninja;%PATH%"
set "CMAKE=cmake"
where cmake >nul 2>nul
if errorlevel 1 (
  if exist "C:\Program Files\CMake\bin\cmake.exe" (
    set "CMAKE=C:\Program Files\CMake\bin\cmake.exe"
  ) else (
    echo [SPH] CMake not found. Install CMake or put it on PATH.
    pause
    exit /b 1
  )
)

"%CMAKE%" -S "%~dp0." -B "%~dp0build" -G Ninja ^
  -DCMAKE_BUILD_TYPE=Release ^
  -DCMAKE_PREFIX_PATH="%QTDIR%" ^
  -DCMAKE_CXX_COMPILER="%MINGW%\bin\g++.exe" ^
  -DCMAKE_MAKE_PROGRAM="%NINJA%"
if errorlevel 1 (
  echo [SPH] CMake configure failed.
  pause
  exit /b 1
)

"%CMAKE%" --build "%~dp0build" --config Release -j 8
if errorlevel 1 (
  echo [SPH] Build failed.
  pause
  exit /b 1
)

if exist "%QTDIR%\bin\windeployqt.exe" (
  "%QTDIR%\bin\windeployqt.exe" --release --no-translations --compiler-runtime ^
    --no-system-d3d-compiler --no-opengl-sw "%~dp0build\bin\sph_preprocessor.exe"
)
for %%D in (libgcc_s_seh-1.dll libstdc++-6.dll libwinpthread-1.dll) do (
  if exist "%MINGW%\bin\%%D" if not exist "%~dp0build\bin\%%D" (
    copy /Y "%MINGW%\bin\%%D" "%~dp0build\bin\" >nul
  )
)

echo.
echo [SPH] Built: %~dp0build\bin\sph_preprocessor.exe
echo [SPH] UI test: %~dp0build\bin\sph_ui_test.exe
echo [SPH] CLI:     %~dp0build\bin\sph_deck_cli.exe
echo [SPH] Deployed Qt runtime into %~dp0build\bin
endlocal
