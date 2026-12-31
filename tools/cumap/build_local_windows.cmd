@echo off
setlocal EnableExtensions
rem Run from the checkout in an x64 Native Tools prompt.
rem Requires an x64 Native Tools prompt, vcpkg classic and the indicated SDK.
if /i "%~1"=="cpu" goto :valid
if /i "%~1"=="cuda" goto :valid
if /i "%~1"=="cunls" goto :valid
if /i "%~1"=="base" goto :valid
if /i "%~1"=="studio" goto :valid
echo Usage: build_local_windows.cmd cpu^|cuda^|cunls^|base^|studio [fresh-build-directory]
exit /b 2
:valid
for %%I in ("%~dp0..\..") do set "src=%%~fI"
for %%I in ("%src%\work") do set "work=%%~fI"
set "out=%work%\rebuild-%~1"
if /i "%~1"=="studio" set "out=%work%\studio\native"
if not "%~2"=="" set "out=%~f2"


if not defined VCPKG_ROOT (echo Set VCPKG_ROOT to a vcpkg classic installation. & exit /b 2)
if not defined CUNLS_ROOT set "CUNLS_ROOT=%src%\third_party\cuNLS-Windows\sdk-src\install_output\win64"
if not defined CUMAP_CUDA if defined CUDA_PATH set "CUMAP_CUDA=%CUDA_PATH%"
if not defined CUMAP_CUDA set "CUMAP_CUDA=%src%\third_party\cuNLS-Windows\sdk-src\build\cuda"
if not defined CUMAP_CUDA_EXT set "CUMAP_CUDA_EXT=%work%\cudaext"
set "VSLANG=1033"
where cl.exe >nul 2>nul || (echo Open x64 Native Tools for VS 2022 first. & exit /b 1)
set "CUDA_PATH=%CUMAP_CUDA%"
set "CUDACXX=%CUDA_PATH%\bin\nvcc.exe"
set "PATH=%work%\diagnostics\tls-1\dist;%CUMAP_CUDA_EXT%\bin;%CUDA_PATH%\bin;%VCPKG_ROOT%\installed\x64-windows\bin;%PATH%"
set "INCLUDE=%CUMAP_CUDA_EXT%\include;%INCLUDE%"
set "cfg=-G Ninja -DCMAKE_BUILD_TYPE=Release -DTESTS_ENABLED=ON -DGUI_ENABLED=OFF -DONNX_ENABLED=OFF -DCGAL_ENABLED=OFF -DIPO_ENABLED=OFF -DDOWNLOAD_ENABLED=OFF -DVCPKG_MANIFEST_MODE=OFF -DVCPKG_APPLOCAL_DEPS=OFF -DCMAKE_CXX_FLAGS=/bigobj -DCMAKE_POLICY_DEFAULT_CMP0167=NEW"
set "pin="
if exist "%work%\gpu_build\_deps\faiss-src\faiss\Index.h" set pin=-DFETCHCONTENT_SOURCE_DIR_FAISS="%work%\gpu_build\_deps\faiss-src"
if exist "%work%\gpu_build\_deps\poselib-src\CMakeLists.txt" set pin=%pin% -DFETCHCONTENT_SOURCE_DIR_POSELIB="%work%\gpu_build\_deps\poselib-src"
set flags=-DCUDA_ENABLED=ON -DCMAKE_CUDA_ARCHITECTURES=89 -DCUDAToolkit_ROOT="%CUDA_PATH%"
if exist "%CUMAP_CUDA_EXT%\lib\x64\curand.lib" set flags=%flags% -DCUDA_curand_LIBRARY="%CUMAP_CUDA_EXT%\lib\x64\curand.lib" "-DCMAKE_CUDA_FLAGS=-I%CUMAP_CUDA_EXT:\=/%/include"
if /i "%~1"=="cpu" set "flags=-DCUDA_ENABLED=OFF -DCUNLS_ENABLED=OFF -DOPENGL_ENABLED=OFF"
if /i "%~1"=="cuda" set "flags=%flags% -DCUNLS_ENABLED=OFF"
if /i "%~1"=="cunls" set flags=%flags% -DCUNLS_ENABLED=ON -Dcunls_DIR="%CUNLS_ROOT%\lib\cmake\cunls"
if /i "%~1"=="studio" (
  set flags=%flags% -DCUNLS_ENABLED=ON -Dcunls_DIR="%CUNLS_ROOT%\lib\cmake\cunls" -DGUI_ENABLED=ON -DMVS_ENABLED=ON -DTESTS_ENABLED=OFF -DQT_DEFAULT_MAJOR_VERSION=6 -DCGAL_ENABLED=ON -DONNX_ENABLED=ON -DFETCH_ONNX=ON -DDOWNLOAD_ENABLED=ON
  if not defined CUMAP_ONNX_ROOT if exist "%work%\studio\deps\onnxruntime-win-x64-gpu_cuda12-1.32.0\include\onnxruntime_cxx_api.h" set "CUMAP_ONNX_ROOT=%work%\studio\deps\onnxruntime-win-x64-gpu_cuda12-1.32.0"
)
if /i "%~1"=="studio" if defined CUMAP_ONNX_ROOT set pin=%pin% -DFETCHCONTENT_SOURCE_DIR_ONNXRUNTIME="%CUMAP_ONNX_ROOT%"
if /i "%~1"=="base" (
  set flags=%flags% -DCMAKE_PROJECT_COLMAP_INCLUDE="%src%\cmake\CuMapFaiss.cmake"
  set "src=%work%\clean"
)
cmake -S "%src%" -B "%out%" %cfg% -DCMAKE_TOOLCHAIN_FILE="%VCPKG_ROOT%\scripts\buildsystems\vcpkg.cmake" %pin% %flags% || exit /b 1
if not defined CMAKE_BUILD_PARALLEL_LEVEL set "CMAKE_BUILD_PARALLEL_LEVEL=12"
if /i "%~1"=="studio" (
  findstr /C:"Qt6Widgets_DIR:PATH=" "%out%\CMakeCache.txt" >nul || exit /b 1
  if /i "%~3"=="configure" exit /b 0
)
set "targets=colmap_main"
if /i "%~1"=="studio" set "targets=colmap_main cumap_studio"
cmake --build "%out%" --target %targets% || exit /b 1
echo Build ready in "%out%\src\colmap\exe".
echo Build all test targets with cmake --build "%out%" --parallel 12
