param([string]$Capture, [switch]$BuildOnly, [switch]$Verify, [switch]$Animated)
$ErrorActionPreference = 'Stop'
. G:\xr\config\BuildPaths.ps1 -Checkout $PSScriptRoot -Variant phase0 | Out-Null
$env:DRAWBLOOD_BGPU = Join-Path $env:XR_WORK_DIR 'bgpu'
. G:\xr\config\BuildPaths.ps1 -Checkout $PSScriptRoot -Variant phase2 | Out-Null
$env:BLOOD_JOBS = '4'
$env:BLOOD_CACHE_DIR = Join-Path $env:XR_WORK_DIR 'cache'
$env:LOCALAPPDATA = Join-Path $env:XR_WORK_DIR 'local'
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
if (!$Capture) {
    $Capture = Get-ChildItem 'G:\xr\work\buddy-*\job-blood\motion-contact\soft\sit_and_stand.pose' |
        Sort-Object LastWriteTime -Descending | Select-Object -First 1 -ExpandProperty DirectoryName
}
if (!$Capture) { throw 'Supply -Capture with the output directory from Buddy motion-contact.' }
$inputs = @((Resolve-Path -LiteralPath $Capture).Path)
if ($BuildOnly) { $inputs += '--build-only' }
if ($Verify) { $inputs += '--verify' }
if ($Animated) { $inputs += '--animated' }
scanopy run -- python -B "$PSScriptRoot\tools\buddy_live.py" @inputs
exit $LASTEXITCODE
