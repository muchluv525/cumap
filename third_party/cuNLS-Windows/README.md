# cuNLS 原生 Windows 静态 SDK

本目录提供 [cuNLS 固定提交](https://github.com/nvidia-isaac/cuNLS/tree/43bb3322832896be9223388e3232f91c69658ec0) 的 [Windows 移植补丁](native.patch)、[依赖脚本](prepare-sdk.ps1) 和 [许可证](LICENSE)。已在干净检出上通过 git apply --check，并运行过 Windows SDK 的稀疏 BA 示例。完整流程尚未在另一台机器上从零复测。

从 VS 2022 x64 Native Tools 中启动 PowerShell，在本目录执行。需要 Git、CMake、Ninja、curl.exe、tar.exe、Windows SDK 和可用 NVIDIA 驱动。以下示例假定目标 GPU 为 SM 89。依赖脚本使用本地移植版的清单校验和，另加 cuRAND 和 NVTX，使 COLMAP 与 cuNLS 可共用一个工具链。已有完整 CUDA 12.8 时可先设置 `$env:CUNLS_CUDA_ROOT`。

```powershell
$src = Join-Path $PWD 'sdk-src'
if (Test-Path $src) { throw 'Use an empty destination' }
git clone https://github.com/nvidia-isaac/cuNLS.git $src
if ($LASTEXITCODE) { throw 'clone failed' }
git -C $src checkout --detach 43bb3322832896be9223388e3232f91c69658ec0
git -C $src apply "$PWD\native.patch"
if ($LASTEXITCODE) { throw 'patch failed' }
New-Item -ItemType Directory -Path "$src\windows" | Out-Null
Copy-Item -LiteralPath .\prepare-sdk.ps1 -Destination "$src\windows\prepare.ps1"
& "$src\windows\prepare.ps1"
if (!$env:CUNLS_CUDA_ROOT) { $env:CUNLS_CUDA_ROOT = "$src\build\cuda" }
$env:CUDA_PATH = $env:CUNLS_CUDA_ROOT
$env:CUMAP_CUDA = $env:CUDA_PATH
$env:CUNLS_ROOT = "$src\install_output\win64"
$env:CUDACXX = "$env:CUDA_PATH\bin\nvcc.exe"
$env:Path = "$env:CUDA_PATH\bin;$env:Path"
cmake -S $src -B "$src\build\win64" -G Ninja -DCMAKE_BUILD_TYPE=Release "-DCMAKE_CUDA_COMPILER=$env:CUDACXX" "-DCUDAToolkit_ROOT=$env:CUDA_PATH" -DCMAKE_CUDA_ARCHITECTURES=89 -DBUILD_SHARED_LIBS=OFF -DBUILD_TESTING=OFF -DCUNLS_ENABLE_CUDSS=OFF -DBUILD_PYTHON_BINDINGS=OFF "-DFETCHCONTENT_SOURCE_DIR_SPDLOG=$src\build\deps\spdlog-1.15.3" "-DCMAKE_INSTALL_PREFIX=$env:CUNLS_ROOT"
if ($LASTEXITCODE) { throw 'configure failed' }
cmake --build "$src\build\win64" --parallel 12 --target cunls
if ($LASTEXITCODE) { throw 'build failed' }
cmake --install "$src\build\win64"
```

CMake 目标为 cunls::cunls。本补丁只包含 SDK 和示例编译所需的修改，关闭了依赖 POSIX 加载器的 cuDSS。请继续参阅 [Windows 构建指南](../../docs/cumap/building-windows.md)。
