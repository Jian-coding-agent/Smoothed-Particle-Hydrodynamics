@echo off
rem ===========================================================================
rem  SPH CUDA -- micro-scale build (drip-irrigation micro-channel cases)
rem
rem  The solver's particle spacing, time step and sound speed are compile-time
rem  constants (cuda/src/sph.h).  A micro-channel deck at a 0.1 mm spacing needs
rem  its own binary:
rem
rem      SPH_HSML = 1.0e-4 m      particle spacing / smoothing length
rem      SPH_DT   = 2.0e-6 s      acoustic CFL  c0*dt/h = 0.24
rem      SPH_C0   = 12 m/s        Mach 0.1 at 1.2 m/s, density error 1.4e-3
rem                               at a 200 Pa head -- the reference 48 m/s
rem                               would need dt = 5e-7
rem
rem  A deck written for these constants must say so: the solver refuses a
rem  .sphbin whose header records another hsml/dt.  Generate with
rem      python tools\geom2deck.py case.json --sphbin deck.sphbin ^
rem             --hsml 1e-4 --dt 2e-6
rem  and run with
rem      set SPH_ETA=0,0
rem      set SPH_NU=1e-6
rem
rem  builds into build_micro\ , leaves build\ (the reference build) alone.
rem  usage:  build_micro.bat [Release|Debug]
rem ===========================================================================
setlocal EnableDelayedExpansion
set "ROOT=%~dp0"
set "CFG=%~1"
if "%CFG%"=="" set "CFG=Release"

set "HSML=1.0e-4"
set "DTV=2.0e-6"
set "C0V=12.0"

echo [1/4] locate Visual Studio
set "VSWHERE=%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe"
if not exist "%VSWHERE%" (
    echo     ERROR: vswhere.exe not found - is Visual Studio installed?
    exit /b 1
)
set "VSINSTALL="
for /f "usebackq tokens=*" %%i in (`"%VSWHERE%" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath`) do set "VSINSTALL=%%i"
if not defined VSINSTALL (
    echo     ERROR: no Visual Studio with the C++ workload found
    exit /b 1
)
echo     %VSINSTALL%

echo [2/4] MSVC x64 environment
call "%VSINSTALL%\VC\Auxiliary\Build\vcvars64.bat" >nul 2>&1
if errorlevel 1 (
    echo     ERROR: vcvars64.bat failed
    exit /b 1
)

echo [3/4] locate ninja
set "NINJA="
if exist "%VSINSTALL%\Common7\IDE\CommonExtensions\Microsoft\CMake\Ninja\ninja.exe" (
    set "NINJA=%VSINSTALL%\Common7\IDE\CommonExtensions\Microsoft\CMake\Ninja\ninja.exe"
) else (
    for /f "delims=" %%i in ('where ninja 2^>nul') do set "NINJA=%%i"
)
if not defined NINJA (
    echo     ERROR: ninja.exe not found ^(install Ninja or CMake^)
    exit /b 1
)

echo [4/4] configure + build (%CFG%) into build_micro
cd /d "%ROOT%"
set "DEFS=-DSPH_HSML=%HSML% -DSPH_DT=%DTV% -DSPH_C0=%C0V%"
cmake -S . -B build_micro -G Ninja -DCMAKE_MAKE_PROGRAM="%NINJA%" ^
      -DCMAKE_BUILD_TYPE=%CFG% ^
      -DCMAKE_CUDA_FLAGS="%DEFS%"
if errorlevel 1 exit /b 1
cmake --build build_micro
if errorlevel 1 exit /b 1

echo.
echo done:  %ROOT%build_micro\sph_cuda.exe
echo        hsml=%HSML% dt=%DTV% c0=%C0V%
endlocal
