@echo off
rem Call after vcvars64 to keep NVTX, CUDA and the vcpkg Qt tools available.
set "VSLANG=1033"
if not defined CUMAP_CUDA if defined CUDA_PATH set "CUMAP_CUDA=%CUDA_PATH%"
if not defined CUMAP_CUDA for %%I in ("%~dp0..\..\third_party\cuNLS-Windows\sdk-src\build\cuda") do set "CUMAP_CUDA=%%~fI"
if not defined CUMAP_CUDA_EXT for %%I in ("%~dp0..\..\work\cudaext") do set "CUMAP_CUDA_EXT=%%~fI"
set "CUDA_PATH=%CUMAP_CUDA%"
set "PATH=%CUMAP_CUDA_EXT%\bin;%CUDA_PATH%\bin;%VCPKG_ROOT%\installed\x64-windows\bin;%PATH%"
set "INCLUDE=%CUMAP_CUDA_EXT%\include;%INCLUDE%"
exit /b 0
