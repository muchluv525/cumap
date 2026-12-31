# SPDX-License-Identifier: BSD-3-Clause
# Stage a local installation for this computer. Third-party licenses must be
# checked before redistribution. No system files or drivers are copied.
[CmdletBinding()]
param(
  [Parameter(Mandatory)][string]$Executable,
  [Parameter(Mandatory)][string]$Output,
  [Parameter(Mandatory)][string]$VcpkgBin,
  [Parameter(Mandatory)][string]$CudaBin,
  [string]$ExtraCudaBin,
  [string]$MetisDirectory,
  [string]$Dumpbin = 'dumpbin.exe'
)
$ErrorActionPreference='Stop'
$exe = Get-Item -LiteralPath $Executable
if (Test-Path -LiteralPath $Output) { throw "Choose a fresh output directory: $Output" }
$dest = New-Item -ItemType Directory -Path $Output
$search = @($CudaBin,$ExtraCudaBin,$VcpkgBin) | Where-Object { $_ -and (Test-Path -LiteralPath $_) }
if ($MetisDirectory) {
  $meta = Get-Content -Raw -LiteralPath (Join-Path $MetisDirectory 'provenance.json') | ConvertFrom-Json
  $hash = (Get-FileHash -LiteralPath (Join-Path $MetisDirectory 'metis.dll')).Hash
  if ($hash -ne $meta.'metis.dll_sha256') {throw "Unexpected METIS DLL digest"}
  foreach($name in 'LICENSE-METIS.txt','LICENSE-GKlib.txt') {
    Copy-Item -LiteralPath (Join-Path $MetisDirectory $name) -Destination $dest.FullName
  }
  $search = @($MetisDirectory) + @($search)
}
$queue = [System.Collections.Generic.Queue[string]]::new()
$queue.Enqueue($exe.FullName)
$seen = @{}
$manifest = @()
while($queue.Count -gt 0) {
  $path=$queue.Dequeue()
  $file=Get-Item -LiteralPath $path
  if ($seen.ContainsKey($file.Name)) {continue}
  $seen[$file.Name]=$true
  $target=Join-Path $dest.FullName $file.Name
  Copy-Item -LiteralPath $file.FullName -Destination $target
  $manifest += [pscustomobject]@{File=$file.Name;Version=$file.VersionInfo.FileVersion;SHA256=(Get-FileHash -LiteralPath $target).Hash}
  $deps=& $Dumpbin /nologo /dependents $file.FullName
  if($LASTEXITCODE -ne 0){throw "Cannot read dependencies of $path"}
  foreach($line in $deps) {
    if ($line -notmatch '^\s+([A-Za-z0-9._+-]+\.dll)\s*$'){continue}
    $name=$Matches[1]
    if ($name -match '^(api-ms-|ext-ms-|nv[cC]uda\.dll$)' -or $seen.ContainsKey($name)) {continue}
    foreach($dir in $search) {
      $dep=Join-Path $dir $name
      if(Test-Path -LiteralPath $dep){ $queue.Enqueue($dep); break }
    }
  }
  if ($file.Name -like 'cusolver*.dll' -or $file.Name -like 'cusparse*.dll') {
    foreach($dll in Get-ChildItem -LiteralPath $CudaBin -Filter '*.dll') {
      if($dll.Name -match '^(nvJitLink|cublasLt|cublas|cusparse)') { $queue.Enqueue($dll.FullName) }
    }
  }
}
if ($exe.Name -eq 'cumap.exe') {
  $alias = Join-Path $dest.FullName 'colmap.exe'
  Copy-Item -LiteralPath (Join-Path $dest.FullName $exe.Name) -Destination $alias
  $manifest += [pscustomobject]@{File='colmap.exe';Version=$exe.VersionInfo.FileVersion;SHA256=(Get-FileHash -LiteralPath $alias).Hash}
}
Copy-Item -LiteralPath (Join-Path $PSScriptRoot '..\..\LICENSE') -Destination (Join-Path $dest.FullName 'COLMAP-license.txt')
$manifest | Sort-Object File | Export-Csv -NoTypeInformation -Encoding UTF8 -LiteralPath (Join-Path $dest.FullName 'dependencies.csv')
Write-Output "Staged $($manifest.Count) files at $($dest.FullName)"
