param([string]$Kernel)
$ErrorActionPreference = 'Stop'
. G:\xr\config\BuildPaths.ps1 -Checkout $PSScriptRoot -Variant phase0 | Out-Null
$env:DRAWBLOOD_BGPU = Join-Path $env:XR_WORK_DIR 'bgpu'
. G:\xr\config\BuildPaths.ps1 -Checkout $PSScriptRoot -Variant phase2 | Out-Null
$env:BLOOD_JOBS = '4'
$env:BLOOD_CACHE_DIR = Join-Path $env:XR_WORK_DIR 'cache'
$env:LOCALAPPDATA = Join-Path $env:XR_WORK_DIR 'local'
$inputs = @()
if ($Kernel) { $inputs += (Resolve-Path -LiteralPath $Kernel).Path }
scanopy run -- python "$PSScriptRoot\tools\compile_gpu.py" @inputs
exit $LASTEXITCODE
