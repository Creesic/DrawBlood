param([switch]$Reuse)
$ErrorActionPreference = 'Stop'
. G:\xr\config\BuildPaths.ps1 -Checkout $PSScriptRoot -Variant phase0 | Out-Null
$env:DRAWBLOOD_BGPU = Join-Path $env:XR_WORK_DIR 'bgpu'
$env:DRAWBLOOD_SPV = Join-Path $env:XR_OUT_DIR 'spv'
if (!$Reuse) {
    scanopy run -- pwsh -NoProfile -File "$PSScriptRoot\phase0.ps1" -Target spv
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}
. G:\xr\config\BuildPaths.ps1 -Checkout $PSScriptRoot -Variant phase1 | Out-Null
$env:BLOOD_JOBS = '4'
$env:BLOOD_CACHE_DIR = Join-Path $env:XR_WORK_DIR 'cache'
$env:LOCALAPPDATA = Join-Path $env:XR_WORK_DIR 'local'
scanopy run -- python "$PSScriptRoot\tools\vulkan.py"
exit $LASTEXITCODE
