$ErrorActionPreference = "Stop"

$Root = Split-Path -Parent $PSScriptRoot
$OutDir = Join-Path $Root "build\native"
New-Item -ItemType Directory -Force -Path $OutDir | Out-Null

$VsDevCmd = "${env:ProgramFiles(x86)}\Microsoft Visual Studio\2022\BuildTools\Common7\Tools\VsDevCmd.bat"
if (!(Test-Path -LiteralPath $VsDevCmd)) {
    throw "Could not find VsDevCmd.bat. Install Visual Studio Build Tools or update native\build_native.ps1."
}

$Nvcc = "${env:ProgramFiles}\NVIDIA GPU Computing Toolkit\CUDA\v12.9\bin\nvcc.exe"
if (!(Test-Path -LiteralPath $Nvcc)) {
    $Nvcc = "nvcc"
}

$Bench = Join-Path $PSScriptRoot "bench_w4a16.cu"
$Kernels = Join-Path $PSScriptRoot "w4a16_kernels.cu"
$Exe = Join-Path $OutDir "bench_w4a16.exe"

$Command = "`"$Nvcc`" -std=c++17 -O3 -lineinfo -arch=sm_89 `"$Bench`" `"$Kernels`" -lcublas -o `"$Exe`""
cmd /c "`"$VsDevCmd`" -arch=x64 -host_arch=x64 >nul && $Command"

Write-Host "built $Exe"
