# SPDX-License-Identifier: BSD-3-Clause
#requires -Version 5.1
# Stage a native Studio release from one build. No app or installer is run.
# Reuse unchanged runtime files and leave unrelated files in OutDir untouched.
[CmdletBinding()]
param(
    [string]$BuildDir = (Join-Path $PSScriptRoot '..\..\work\studio\native'),
    [string]$OutDir = (Join-Path $PSScriptRoot '..\..\studio'),
    [string]$MetisDirectory = (Join-Path $PSScriptRoot '..\..\work\diagnostics\tls-1\dist'),
    [string]$Dumpbin,
    [switch]$VerifyAll,
    [string]$OnnxRuntimeRoot,
    [string]$CudnnRoot = (Join-Path $env:ProgramFiles 'NVIDIA\CUDNN\v9.13'),
    [string]$CudaRuntimeBin = (Join-Path $env:ProgramFiles 'NVIDIA GPU Computing Toolkit\CUDA\v12.4\bin')
)
$ErrorActionPreference = 'Stop'
Set-StrictMode -Version Latest
$root = (Get-Item -LiteralPath "$PSScriptRoot\..\..").FullName
$build = (Get-Item -LiteralPath $BuildDir).FullName
$out = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($OutDir).TrimEnd('\')
$exeDir = Join-Path $build 'src\colmap\exe'
$manifestPath = Join-Path $out 'dependencies.csv'
$qtConf = Join-Path $out 'qt.conf'
# Keep generated files separate from source, frozen binaries and build trees.
if ($out -eq $root) { throw 'Use a separate directory for Studio.' }
foreach ($protected in @("$root\bin", $build, "$root\src", "$root\third_party", "$root\tools", "$root\benchmark", "$root\work\bench")) {
    if (($out + '\').StartsWith($protected + '\', [StringComparison]::OrdinalIgnoreCase)) {
        throw "Choose a separate Studio output directory, outside $protected"
    }
}

$qtPaths = @'
[Paths]
Prefix=.
Plugins=.
Translations=translations
'@
if ((Test-Path -LiteralPath $qtConf) -and
    ((Get-Content -LiteralPath $qtConf -Raw) -replace '\r', '').Trim() -ne ($qtPaths -replace '\r', '').Trim()) {
    throw "The existing $qtConf has custom Qt search paths. Use a separate output directory."
}

$cache = @{}
foreach ($line in [IO.File]::ReadLines("$build\CMakeCache.txt")) {
    if ($line -match '^(\w+):[^=]+=(.+)$') { $cache[$Matches[1]] = $Matches[2].Replace('/', '\') }
}
if ($cache.CMAKE_BUILD_TYPE -ne 'Release' -or $cache.GUI_ENABLED -ne 'ON' -or
    $cache.CUNLS_ENABLED -ne 'ON' -or $cache.VCPKG_TARGET_TRIPLET -ne 'x64-windows') {
    throw 'Expected a Release x64-windows Studio build with GUI and cuNLS enabled.'
}
$triplet = Join-Path $cache.VCPKG_INSTALLED_DIR $cache.VCPKG_TARGET_TRIPLET
$vcpkgBin = Join-Path $triplet 'bin'
$plugins = Join-Path $triplet 'Qt6\plugins'
$onnxEnabled = $cache['ONNX_ENABLED'] -in 'ON', 'TRUE', 'YES', '1'
$cgalEnabled = $cache['CGAL_ENABLED'] -in 'ON', 'TRUE', 'YES', '1'
$downloadEnabled = $cache['DOWNLOAD_ENABLED'] -in 'ON', 'TRUE', 'YES', '1'
$qtVersion = (Get-Item -LiteralPath "$vcpkgBin\Qt6Core.dll").VersionInfo.FileVersion
$cudaBin = $cache.CUDAToolkit_BIN_DIR
$extraCuda = [IO.Path]::GetFullPath((Join-Path (Split-Path -Parent $cache.CUDA_curand_LIBRARY) '..\..\bin'))
$metis = (Get-Item -LiteralPath $MetisDirectory).FullName
$provenance = Get-Content -LiteralPath "$metis\provenance.json" -Raw | ConvertFrom-Json
if ((Get-FileHash -LiteralPath "$metis\metis.dll").Hash -ne $provenance.'metis.dll_sha256') {
    throw 'The private METIS TLS build does not match its provenance.'
}
if (-not $Dumpbin) {
    $Dumpbin = Join-Path (Split-Path -Parent $cache.CMAKE_CXX_COMPILER) 'dumpbin.exe'
}
if (-not (Get-Command $Dumpbin -ErrorAction SilentlyContinue)) { throw "Missing dumpbin: $Dumpbin" }

# Prefer the redistributable CRT from the compiler's own VS installation.
$search = @($metis, $cudaBin, $extraCuda, $vcpkgBin)
if ($cache.CMAKE_CXX_COMPILER -match '^(.+\\VC)\\Tools\\MSVC\\(\d+\.\d+)\.') {
    $vcRoot = $Matches[1]
    $toolset = $Matches[2]
    $redist = Get-ChildItem -LiteralPath "$vcRoot\Redist\MSVC" -Directory |
        Where-Object { $_.Name -like "$toolset.*" } | Sort-Object Name -Descending | Select-Object -First 1
    if ($redist) {
        $search += @(Get-ChildItem -LiteralPath "$($redist.FullName)\x64" -Directory |
            Where-Object { $_.Name -match '^Microsoft\.VC\d+\.(CRT|OpenMP)$' } |
            Select-Object -ExpandProperty FullName)
    }
}
$files = @{}
$queue = [Collections.Generic.Queue[string]]::new()
function Add-StudioFile([string]$Source, [string]$Relative) {
    if ($files.ContainsKey($Relative)) { return }
    $item = Get-Item -LiteralPath $Source
    if ($item.PSIsContainer) { throw "Expected file: $Source" }
    if (($item.Name -like 'Qt6*.dll' -or $Source.StartsWith("$plugins\", [StringComparison]::OrdinalIgnoreCase)) -and
        $item.VersionInfo.FileVersion -ne $qtVersion) {
        throw "Expected Qt $qtVersion, found $($item.VersionInfo.FileVersion) in $Source"
    }
    $files[$Relative] = $item
    if ($item.Extension -in '.exe', '.dll') { $queue.Enqueue($Relative) }
}
foreach ($name in 'colmap.exe', 'cumap.exe', 'cuMAP-Studio.exe') {
    Add-StudioFile "$exeDir\$name" $name
}
if ((Get-FileHash -LiteralPath "$exeDir\colmap.exe").Hash -ne (Get-FileHash -LiteralPath "$exeDir\cumap.exe").Hash) {
    throw 'CLI aliases differ. Rebuild colmap_main before packaging.'
}
foreach ($name in 'Qt6Core.dll', 'Qt6Widgets.dll', 'Qt6Gui.dll', 'Qt6OpenGL.dll', 'Qt6OpenGLWidgets.dll') {
    Add-StudioFile "$vcpkgBin\$name" $name
}
foreach ($plugin in 'platforms\qwindows.dll', 'imageformats\qjpeg.dll', 'imageformats\qgif.dll', 'imageformats\qico.dll') {
    Add-StudioFile "$plugins\$plugin" $plugin
}
foreach ($plugin in 'styles\qmodernwindowsstyle.dll', 'imageformats\qsvg.dll', 'imageformats\qtiff.dll',
                     'imageformats\qwebp.dll', 'imageformats\qtga.dll', 'iconengines\qsvgicon.dll') {
    if (Test-Path -LiteralPath "$plugins\$plugin") { Add-StudioFile "$plugins\$plugin" $plugin }
}
foreach ($qm in 'qtbase_zh_CN.qm','qt_zh_CN.qm') {
    if (Test-Path -LiteralPath "$triplet\Qt6\translations\$qm") {
        Add-StudioFile "$triplet\Qt6\translations\$qm" "translations\$qm"
    }
}

# Include runtime-loaded cuNLS dependencies even when delay imports are omitted
# by the linker. CUDA driver and Windows OpenGL libraries stay system-provided.
foreach ($name in 'cudart64_12.dll', 'cublas64_12.dll', 'cublasLt64_12.dll',
                  'cusolver64_11.dll', 'cusparse64_12.dll', 'nvJitLink_120_0.dll') {
    Add-StudioFile "$cudaBin\$name" $name
}
Add-StudioFile "$metis\metis.dll" 'metis.dll'

if ($onnxEnabled) {
    # Mirror cmake/FindDependencies.cmake. Select one SDK for both the
    # core DLL and its dynamically loaded CUDA provider. The fetched build
    # tree can lack the license files, so use the original SDK directory.
    if (-not $OnnxRuntimeRoot) { $OnnxRuntimeRoot = $cache['FETCHCONTENT_SOURCE_DIR_ONNXRUNTIME'] }
    if (-not $OnnxRuntimeRoot) {
        $OnnxRuntimeRoot = "$build\_deps\onnxruntime-src"
        if (-not (Test-Path -LiteralPath "$OnnxRuntimeRoot\lib\onnxruntime.dll" -PathType Leaf)) {
            $OnnxRuntimeRoot = "$root\work\studio\deps\onnxruntime-win-x64-gpu_cuda12-1.32.0"
        }
    }
    $sdk = (Get-Item -LiteralPath $OnnxRuntimeRoot).FullName
    $ortVersion = (Get-Item -LiteralPath "$sdk\lib\onnxruntime.dll").VersionInfo.FileVersion
    if (-not $ortVersion) { throw "Missing ONNX Runtime version in $sdk" }
    # TensorRT is excluded upstream and needs a separate NVIDIA runtime.
    foreach ($name in 'onnxruntime.dll', 'onnxruntime_providers_shared.dll', 'onnxruntime_providers_cuda.dll') {
        $dll = Get-Item -LiteralPath "$sdk\lib\$name"
        if ($dll.VersionInfo.FileVersion -ne $ortVersion) {
            throw "Mixed ONNX Runtime versions in $sdk. Expected $ortVersion for $name."
        }
        Add-StudioFile $dll.FullName $name
    }
    Add-StudioFile "$sdk\LICENSE" 'licenses\onnxruntime\LICENSE'
    Add-StudioFile "$sdk\ThirdPartyNotices.txt" 'licenses\onnxruntime\ThirdPartyNotices.txt'

    # cuDNN loads its engines and heuristic library by name. Keep all eight
    # components together even when dumpbin reports only the dispatch DLL.
    $cudnn = (Get-Item -LiteralPath $CudnnRoot).FullName
    $cudnnBin = "$cudnn\bin\12.9"
    if (-not (Test-Path -LiteralPath "$cudnnBin\cudnn64_9.dll" -PathType Leaf)) {
        $cudnnBin = "$cudnn\bin"
    }
    foreach ($name in 'cudnn64_9.dll', 'cudnn_adv64_9.dll', 'cudnn_cnn64_9.dll',
                      'cudnn_engines_precompiled64_9.dll', 'cudnn_engines_runtime_compiled64_9.dll',
                      'cudnn_graph64_9.dll', 'cudnn_heuristic64_9.dll', 'cudnn_ops64_9.dll') {
        Add-StudioFile "$cudnnBin\$name" $name
    }
    Add-StudioFile "$cudnn\LICENSE" 'licenses\cuDNN.txt'

    # The split build toolkit lacks cuFFT and NVRTC. Resolve these from one
    # CUDA 12 installation without adding its older cuBLAS/cuDNN to $search.
    $runtimeBin = (Get-Item -LiteralPath $CudaRuntimeBin).FullName
    $builtins = @(Get-ChildItem -LiteralPath $runtimeBin -File -Filter 'nvrtc-builtins64_12*.dll')
    if ($builtins.Count -ne 1) {
        throw "Expected exactly one CUDA 12 NVRTC builtins DLL in $runtimeBin."
    }
    foreach ($name in 'cufft64_11.dll', 'nvrtc64_120_0.dll', $builtins[0].Name) {
        Add-StudioFile "$runtimeBin\$name" $name
    }
    Add-StudioFile "$runtimeBin\..\LICENSE" 'licenses\CUDA-onnx.txt'
    Write-Output "Including ONNX Runtime $ortVersion (CUDA), cuDNN from $cudnnBin and cuFFT/NVRTC from $runtimeBin."
}

# CGAL is header-only on this triplet. Seed its number libraries and the
# downloader's runtime libraries when built as DLLs. The import walk below
# also handles versioned names and transitive imports, including zlib.
if ($cgalEnabled) {
    foreach ($name in 'gmp-10.dll', 'gmpxx-4.dll', 'mpfr-6.dll') {
        if ([IO.File]::Exists("$vcpkgBin\$name")) { Add-StudioFile "$vcpkgBin\$name" $name }
    }
}
if ($downloadEnabled) {
    foreach ($name in 'libcurl.dll', 'libcrypto-3-x64.dll') {
        if ([IO.File]::Exists("$vcpkgBin\$name")) { Add-StudioFile "$vcpkgBin\$name" $name }
    }
}
while ($queue.Count) {
    $key = $queue.Dequeue()
    $dependencies = & $Dumpbin /nologo /dependents $files[$key].FullName
    if ($LASTEXITCODE -ne 0) { throw "Cannot read imports from $key" }
    foreach ($line in $dependencies) {
        if ($line -notmatch '^\s+([\w.+-]+\.dll)\s*$') { continue }
        $name = $Matches[1]
        if ($files.ContainsKey($name) -or $name -match '^(api-ms-|ext-ms-|nvcuda\.dll$|nvapi64\.dll$)') { continue }
        foreach ($dir in $search) {
            if ([IO.File]::Exists("$dir\$name")) {
                Add-StudioFile "$dir\$name" $name
                break
            }
        }
        if ($files.ContainsKey($name)) { continue }
        if ($name -match '^(msvcp|vcruntime|vcomp|concrt)14\d' -or
            -not [IO.File]::Exists("$env:SystemRoot\System32\$name")) {
            throw "Unresolved runtime dependency $name required by $key"
        }
    }
}

# Include notices for the linked SDKs, bundled code and resolved vcpkg ports.
Add-StudioFile "$root\LICENSE" 'COLMAP-license.txt'
Add-StudioFile "$($cache.cunls_DIR)\..\..\..\..\..\LICENSE" 'cuNLS-license.txt'
Add-StudioFile "$metis\LICENSE-METIS.txt" 'LICENSE-METIS.txt'
Add-StudioFile "$metis\LICENSE-GKlib.txt" 'LICENSE-GKlib.txt'
Add-StudioFile "$metis\provenance.json" 'licenses\metis-provenance.json'
Add-StudioFile "$cudaBin\..\LICENSE" 'licenses\CUDA.txt'
if (Test-Path -LiteralPath "$extraCuda\..\LICENSE") {
    Add-StudioFile "$extraCuda\..\LICENSE" 'licenses\CUDA-extra.txt'
}
foreach ($lib in 'FAISS','POSELIB') {
    $source = $cache["FETCHCONTENT_SOURCE_DIR_$lib"]
    if (-not $source) { $source = "$build\_deps\$($lib.ToLowerInvariant())-src" }
    if (Test-Path -LiteralPath "$source\LICENSE") { Add-StudioFile "$source\LICENSE" "licenses\$lib.txt" }
}
foreach ($lib in 'LSD','PoissonRecon','SiftGPU','VLFeat') {
    Add-StudioFile "$root\src\thirdparty\$lib\LICENSE" "licenses\$lib.txt"
}
$ports = @{ qtbase = $true; eigen3 = $true }
if ($cgalEnabled) { $ports['cgal'] = $true }
if ($downloadEnabled) {
    $ports['curl'] = $true
    $ports['openssl'] = $true
}
$lists = Join-Path $cache.VCPKG_INSTALLED_DIR 'vcpkg\info'
foreach ($list in Get-ChildItem -LiteralPath $lists -Filter '*_x64-windows.list') {
    foreach ($line in [IO.File]::ReadLines($list.FullName)) {
        if ($line -match '^x64-windows/(?:bin|Qt6/plugins)/(.+\.dll)$') {
            $relative = $Matches[1].Replace('/', '\')
            if ($files.ContainsKey($relative) -and $files[$relative].FullName.StartsWith("$triplet\", [StringComparison]::OrdinalIgnoreCase)) {
                $ports[$list.Name.Split('_')[0]] = $true
                break
            }
        }
    }
}
foreach ($port in $ports.Keys) {
    $notice = "$triplet\share\$port\copyright"
    if (Test-Path -LiteralPath $notice -PathType Leaf) { Add-StudioFile $notice "licenses\vcpkg\$port.txt" }
    else { Write-Warning "No vcpkg copyright file for $port" }
}

# Avoid copying and re-hashing gigabytes of identical CUDA DLLs on each relink.
# A clean -VerifyAll run checks the source and destination hashes unconditionally.
$previous = @{}
if (-not $VerifyAll -and (Test-Path -LiteralPath $manifestPath -PathType Leaf)) {
    foreach ($row in Import-Csv -LiteralPath $manifestPath) {
        if ($row.PSObject.Properties['ModifiedUtc']) { $previous[$row.File] = $row }
    }
}
$copied = 0
$manifest = foreach ($relative in ($files.Keys | Sort-Object)) {
    $source = $files[$relative]
    $target = Join-Path $out $relative
    $old = $previous[$relative]
    $digest = $null
    if ($old -and $source.Extension -ne '.exe' -and $relative -ne 'metis.dll' -and
        $old.ModifiedUtc -eq $source.LastWriteTimeUtc.Ticks -and $old.Size -eq $source.Length -and
        [IO.File]::Exists($target)) {
        $current = Get-Item -LiteralPath $target
        if ($current.Length -eq $source.Length -and $current.LastWriteTimeUtc -eq $source.LastWriteTimeUtc) {
            $digest = $old.SHA256
        }
    }
    if (-not $digest) {
        $digest = (Get-FileHash -LiteralPath $source.FullName).Hash
        if (-not [IO.File]::Exists($target) -or (Get-FileHash -LiteralPath $target).Hash -ne $digest) {
            [void][IO.Directory]::CreateDirectory((Split-Path -Parent $target))
            Copy-Item -LiteralPath $source.FullName -Destination $target -Force
            if ((Get-FileHash -LiteralPath $target).Hash -ne $digest) { throw "Copy mismatch: $relative" }
            $copied++
        }
    }
    [pscustomobject]@{
        File = $relative
        Version = $source.VersionInfo.FileVersion
        SHA256 = $digest
        Size = $source.Length
        ModifiedUtc = $source.LastWriteTimeUtc.Ticks
    }
}
if (-not (Test-Path -LiteralPath $qtConf)) {
    [IO.File]::WriteAllText($qtConf, $qtPaths, [Text.Encoding]::ASCII)
}
$conf = Get-Item -LiteralPath $qtConf
$manifest += [pscustomobject]@{
    File = $conf.Name
    Version = ''
    SHA256 = (Get-FileHash -LiteralPath $qtConf).Hash
    Size = $conf.Length
    ModifiedUtc = $conf.LastWriteTimeUtc.Ticks
}
$manifest | Export-Csv -NoTypeInformation -Encoding UTF8 -LiteralPath $manifestPath
Write-Output "Studio ready at $out\cuMAP-Studio.exe (Qt $qtVersion, $($manifest.Count) files, $copied copied)."
Write-Output 'Use colmap.exe or cumap.exe for the console. Keep the NVIDIA driver installed.'
Write-Output 'Review third-party redistribution terms before distributing outside this machine.'
