param(
    [ValidateSet('all','spv','msl','check')][string]$Target = 'all',
    [switch]$Cold
)
$ErrorActionPreference = 'Stop'
$Target = $Target.ToLowerInvariant()
. G:\xr\config\BuildPaths.ps1 -Checkout $PSScriptRoot -Variant phase0 | Out-Null
$env:BLOOD_JOBS = '4'
$env:LOCALAPPDATA = Join-Path $env:XR_WORK_DIR 'local'
$env:BLOOD_CACHE_DIR = Join-Path $env:XR_WORK_DIR 'cache'
if ($Cold) {
    $env:BLOOD_CACHE_DIR = Join-Path $env:XR_WORK_DIR "cold-$([guid]::NewGuid())"
}
scanopy run -- python "$PSScriptRoot\tools\probe.py" $Target
exit $LASTEXITCODE
