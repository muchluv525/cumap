# Run from PowerShell in any directory. All outputs stay in this checkout.
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$downloads = Join-Path $root 'build\downloads'
$deps = Join-Path $root 'build\deps'
$cuda = Join-Path $root 'build\cuda'
New-Item -ItemType Directory -Force -Path $downloads, $deps, $cuda | Out-Null

function Get-VerifiedFile([string]$Uri, [string]$Name, [string]$Sha) {
    $dest = Join-Path $downloads $Name
    if (!(Test-Path -LiteralPath $dest) -or (Get-FileHash -LiteralPath $dest -Algorithm SHA256).Hash -ne $Sha) {
        & curl.exe -fsSL --retry 3 --connect-timeout 25 $Uri -o "$dest.part"
        if ($LASTEXITCODE -ne 0) { throw "Download failed for $Name" }
        if ((Get-FileHash -LiteralPath "$dest.part" -Algorithm SHA256).Hash -ne $Sha) {
            throw "SHA256 mismatch for $Name"
        }
        Move-Item -LiteralPath "$dest.part" -Destination $dest -Force
    }
    Write-Host "SHA256 OK  $Name"
    return $dest
}

function Expand-Dependency([string]$Archive, [string]$Target, [int]$Strip) {
    & tar.exe -xf $Archive -C $Target --strip-components $Strip
    if ($LASTEXITCODE -ne 0) { throw "Extraction failed for $Archive" }
}

$spdlog = Get-VerifiedFile 'https://codeload.github.com/gabime/spdlog/zip/refs/tags/v1.15.3' 'spdlog.zip' 'B74274C32C8BE5DBA70B7006C1D41B7D3E5FF0DFF8390C8B6390C1189424E094'
$gtest = Get-VerifiedFile 'https://codeload.github.com/google/googletest/zip/03597a01ee50ed33e9dfd640b249b4be3799d395' 'gtest.zip' 'EDD885A1AB32B6999515A880F669EFADB80B3F880215F315985FA3F6ECA7C4D3'
Expand-Dependency $spdlog $deps 0
Expand-Dependency $gtest $deps 0
if ($env:CUNLS_CUDA_ROOT) {
    if (!(Test-Path -LiteralPath "$env:CUNLS_CUDA_ROOT\bin\nvcc.exe")) { throw 'CUNLS_CUDA_ROOT does not contain bin\nvcc.exe' }
    Write-Host "Using existing CUDA at $env:CUNLS_CUDA_ROOT"
    return
}

$base = 'https://developer.download.nvidia.com/compute/cuda/redist'
$manifest = Get-VerifiedFile "$base/redistrib_12.8.1.json" 'redistrib_12.8.1.json' '249E28A83008D711D5F72880541C8BE6253F6D61608461DE4FCB715554A6CF17'
$list = Get-Content -Raw -LiteralPath $manifest | ConvertFrom-Json
foreach ($name in 'cuda_nvcc','cuda_cudart','cuda_cccl','libcublas','libcusolver','libcusparse','libnvjitlink','libcurand','cuda_nvtx') {
    $item = $list.$name.'windows-x86_64'
    if (!$item.sha256 -or !$item.relative_path) { throw "Missing Windows redistributable $name" }
    $file = Get-VerifiedFile "$base/$($item.relative_path)" "$name.zip" $item.sha256
    Expand-Dependency $file $cuda 1
}
& "$cuda\bin\nvcc.exe" --version
if ($LASTEXITCODE -ne 0) { throw 'Project-local nvcc failed' }
