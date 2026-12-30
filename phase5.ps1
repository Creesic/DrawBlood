param([string]$Capture, [switch]$Benchmark, [switch]$Preview)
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
if ($Benchmark) { $inputs += '--benchmark' }
scanopy run -- python -B "$PSScriptRoot\tools\buddy_gpu.py" @inputs
if ($LASTEXITCODE) { exit $LASTEXITCODE }
if ($Preview) {
    $report = if ($Benchmark) { 'benchmark.json' } else { 'replay.json' }
    scanopy run -- pwsh -NoProfile -File "$PSScriptRoot\tools\buddy_preview.ps1" -Capture $inputs[0] -Report "$env:XR_OUT_DIR\buddy\$report"
}
exit $LASTEXITCODE
