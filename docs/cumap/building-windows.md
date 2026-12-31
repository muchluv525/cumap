# Build cuMAP on Windows

These instructions build the native x64 command line and, optionally, cuMAP Studio. The reference machine ran Windows 11 with an RTX 4070 Ti SUPER (SM 89), Visual Studio 2022 (MSVC 19.44), CMake 3.31.6, Ninja and CUDA 12.8.93. The binaries were tested on that machine. The full dependency bootstrap below has not been repeated on a second PC.

Use **x64 Native Tools Command Prompt for VS 2022** with the Desktop development with C++ workload and a Windows SDK installed. Start PowerShell with `powershell -NoProfile` there. Keep the same shell for all steps. You also need Git, Python 3.10+, `curl.exe`, `tar.exe`, a compatible NVIDIA driver and internet access. Stop if any command fails.

## 1. Check out the source and install dependencies

Start in a short, writable directory without spaces. This creates sibling directories for cuMAP, vcpkg and cuNLS. Skip the first clone if you already have the source. The scripts use vcpkg **classic** mode with the dynamic `x64-windows` triplet.

```powershell
git clone https://github.com/muchluv525/cumap.git
git clone https://github.com/microsoft/vcpkg.git
git -C vcpkg checkout --detach 6a10a7d27f507bbdf11c834cd3abd4eac904ed0c
$env:VCPKG_ROOT = (Resolve-Path .\vcpkg).Path
& "$env:VCPKG_ROOT\bootstrap-vcpkg.bat" -disableMetrics
& "$env:VCPKG_ROOT\vcpkg.exe" install --classic --triplet x64-windows `
    boost-graph boost-heap boost-program-options boost-property-map `
    boost-property-tree boost-unordered 'ceres[lapack,suitesparse]' `
    eigen3 gflags glog metis openimageio sqlite3 glew gtest
Set-Location .\cumap
$repo = $PWD.Path
```

This is the vcpkg checkout used for the local build. Its installed packages included Ceres 2.2 with CPU LAPACK and SuiteSparse, Eigen 5.0.1 and Boost 1.90. CMake fetches the project's selected PoseLib and FAISS versions during configuration.

## 2. Build the static cuNLS SDK

The [Windows patch](../../third_party/cuNLS-Windows/native.patch) targets a specific cuNLS revision. The [dependency script](../../third_party/cuNLS-Windows/prepare-sdk.ps1) verifies its downloads and unpacks CUDA 12.8.1 components, including cuRAND and NVTX, into the SDK checkout. To reuse a complete CUDA 12.8 toolkit, set `$env:CUNLS_CUDA_ROOT` to its root before running this block. The Windows SDK build disables the POSIX cuDSS loader.

```powershell
$sdk = [IO.Path]::GetFullPath("$repo\..\cunls-sdk")
$port = "$repo\third_party\cuNLS-Windows"
git clone https://github.com/nvidia-isaac/cuNLS.git $sdk
git -C $sdk checkout --detach 43bb3322832896be9223388e3232f91c69658ec0
git -C $sdk apply "$port\native.patch"
if ($LASTEXITCODE) { throw 'cuNLS patch failed' }
New-Item -ItemType Directory -Force "$sdk\windows" | Out-Null
Copy-Item "$port\prepare-sdk.ps1" "$sdk\windows\prepare.ps1"
& "$sdk\windows\prepare.ps1"
if (!$env:CUNLS_CUDA_ROOT) { $env:CUNLS_CUDA_ROOT = "$sdk\build\cuda" }
$env:CUDA_PATH = $env:CUNLS_CUDA_ROOT
$env:CUDACXX = "$env:CUDA_PATH\bin\nvcc.exe"
$env:CUMAP_CUDA = $env:CUDA_PATH
$env:CUNLS_ROOT = "$sdk\install_output\win64"
$env:Path = "$env:CUDA_PATH\bin;$env:Path"
cmake -S $sdk -B "$sdk\build\win64" -G Ninja -DCMAKE_BUILD_TYPE=Release `
    "-DCMAKE_CUDA_COMPILER=$env:CUDACXX" "-DCUDAToolkit_ROOT=$env:CUDA_PATH" `
    -DCMAKE_CUDA_ARCHITECTURES=89 -DBUILD_SHARED_LIBS=OFF -DBUILD_TESTING=OFF `
    -DCUNLS_ENABLE_CUDSS=OFF -DBUILD_PYTHON_BINDINGS=OFF `
    "-DFETCHCONTENT_SOURCE_DIR_SPDLOG=$sdk\build\deps\spdlog-1.15.3" `
    "-DCMAKE_INSTALL_PREFIX=$env:CUNLS_ROOT"
cmake --build "$sdk\build\win64" --target cunls --parallel 6
cmake --install "$sdk\build\win64"
Get-Item "$env:CUNLS_ROOT\lib\cmake\cunls\cunlsConfig.cmake"
```

If your GPU targets a different architecture, change `CMAKE_CUDA_ARCHITECTURES` in both the SDK command and [the Windows build helper](../../tools/cumap/build_local_windows.cmd) before configuring. Use a fresh build directory after changing the architecture, compiler or toolkit. The separate [CMake presets](../../CMakePresets.json) also default to SM 89 for CUDA builds.

## 3. Build and check the CLI

The reference setup used a [private METIS build](../../tools/cumap/metis/METIS-Windows.md) to keep the METIS and GKlib thread-local declarations consistent. The script needs a fresh output directory. Its DLL comes first on this shell's search path. The vcpkg installation stays intact.

```powershell
python -B tools\cumap\metis\build_metis_tls.py --out work\diagnostics\tls-1
$metis = "$repo\work\diagnostics\tls-1\dist"
$vbin = "$env:VCPKG_ROOT\installed\x64-windows\bin"
$env:Path = "$metis;$env:CUDA_PATH\bin;$vbin;$env:Path"
$env:CMAKE_BUILD_PARALLEL_LEVEL = '6'
& .\tools\cumap\build_local_windows.cmd cunls
$cli = "$repo\work\rebuild-cunls"
& "$cli\src\colmap\exe\cumap.exe" version
& "$cli\src\colmap\exe\cumap.exe" mapper -h
cmake --build $cli --parallel 6
ctest --test-dir $cli -R cumap --output-on-failure
```

The helper builds the command dispatcher and its `colmap.exe` alias first. The additional build includes test targets. Use `--CuMap.mode strict --CuMap.stages ba_local,ba_global,pose` for explicit cuNLS selection in the incremental mapper. In cuNLS builds, this is also the default for `mapper`, while `bundle_adjuster` defaults to `ba_global`. Use `--CuMap.mode off` for Ceres. Builds without cuNLS retain the COLMAP defaults. For a split toolkit, set `CUMAP_CUDA_EXT` to the separate directory containing `include`, `lib\x64\curand.lib` and `bin` and add its DLLs to the runtime path.

## 4. Build and package Studio

Studio adds Qt 6 Widgets and OpenGL, CGAL, downloads and ONNX Runtime. The local build used Qt 6.10 and ONNX Runtime 1.32.0 for CUDA 12. Set `CUMAP_ONNX_ROOT` to an extracted SDK containing `include` and `lib` to skip the ONNX archive download.

```powershell
& "$env:VCPKG_ROOT\vcpkg.exe" install --classic --triplet x64-windows `
    'qtbase[widgets,opengl]' cgal 'curl[sspi]' openssl
& .\tools\cumap\build_local_windows.cmd studio
& .\tools\cumap\package_studio.ps1 -VerifyAll
& .\studio\cuMAP-Studio.exe
```

The [packaging script](../../tools/cumap/package_studio.ps1) reads `work\studio\native\CMakeCache.txt` and stages a local application in `studio\`. It requires **cuDNN 9** and **cuFFT and NVRTC from a full CUDA 12 installation** in addition to the SDK components above. Defaults match the reference machine's cuDNN 9.13 and CUDA 12.4 runtime extras. Pass `-CudnnRoot` and `-CudaRuntimeBin` for other locations. Provide the cuDNN root with its license and DLLs under `bin\12.9` or `bin`, and the CUDA toolkit's `bin` directory with its license in the parent. Keep Qt DLLs and platform plugins from one installation.

The package includes a file manifest in `studio\dependencies.csv`. Review the third-party licenses before redistribution. Learned features also require the corresponding model weights.
