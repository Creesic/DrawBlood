param([string]$Kernel, [ValidateSet('predict','separate_rounding')][string]$Entry = 'predict')
$ErrorActionPreference = 'Stop'
. G:\xr\config\BuildPaths.ps1 -Checkout $PSScriptRoot -Variant phase0 | Out-Null
$env:DRAWBLOOD_BGPU = Join-Path $env:XR_WORK_DIR 'bgpu'
# Share the source checkout and content-addressed GPU compiler with Phase 2.
. G:\xr\config\BuildPaths.ps1 -Checkout $PSScriptRoot -Variant phase2 | Out-Null
$env:BLOOD_JOBS = '4'
$env:BLOOD_CACHE_DIR = Join-Path $env:XR_WORK_DIR 'cache'
$env:LOCALAPPDATA = Join-Path $env:XR_WORK_DIR 'local'
$inputs = @()
if ($Kernel) { $inputs = @($Entry, (Resolve-Path -LiteralPath $Kernel).Path) }
scanopy run -- python -B "$PSScriptRoot\tools\float_gpu.py" @inputs
exit $LASTEXITCODE
