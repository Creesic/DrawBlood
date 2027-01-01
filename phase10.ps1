[CmdletBinding()]
param(
    [string]$Buddy = (Join-Path (Split-Path $PSScriptRoot) 'buddy'),
    [switch]$BuildOnly,
    [switch]$Verify,
    [switch]$LaunchOnly,
    [switch]$Tissue,
    [switch]$Graphics,
    [switch]$Splats,
    [switch]$BloodOnly
)
$ErrorActionPreference = 'Stop'
if ($Graphics -and $Splats -and !$BloodOnly) { throw 'Choose one desktop renderer.' }
if ($BloodOnly) { $Graphics = $true }
$env:BUDDY_DRAWBLOOD_SURFACE = if ($BloodOnly) { '1' } else { $null }
if ($Graphics -or $Splats) { $Tissue = $true }
$env:BUDDY_DRAWBLOOD_SPLATS = $null
$env:BUDDY_DRAWBLOOD_MESH = $null
$env:BUDDY_DRAWBLOOD_GRAPHICS = if ($Graphics) { '1' } else { $null }
if (($LaunchOnly -and ($Verify -or $BuildOnly)) -or ($Verify -and $BuildOnly)) {
    throw 'Choose one of -BuildOnly, -Verify or -LaunchOnly.'
}
$Buddy = (Resolve-Path -LiteralPath $Buddy).Path
if (!(Test-Path -LiteralPath "$Buddy\companion\src\render\drawblood.rs")) {
    throw 'Buddy needs the live DrawBlood mesh adapter in companion/src/render.'
}
if (!$LaunchOnly) {
    . G:\xr\config\BuildPaths.ps1 -Checkout $PSScriptRoot -Variant phase0 | Out-Null
    $env:DRAWBLOOD_BGPU = Join-Path $env:XR_WORK_DIR bgpu
    . G:\xr\config\BuildPaths.ps1 -Checkout $PSScriptRoot -Variant phase2 | Out-Null
    $env:BLOOD_JOBS = '4'
    $env:BLOOD_CACHE_DIR = Join-Path $env:XR_WORK_DIR cache
    $env:LOCALAPPDATA = Join-Path $env:XR_WORK_DIR local
    if (!$Splats -or $BloodOnly) {
        $shaders = Join-Path $env:XR_OUT_DIR desktop
        scanopy run -- python -B "$PSScriptRoot\tools\buddy_desktop.py" $shaders
        if ($LASTEXITCODE) { throw 'Desktop shader compilation failed.' }
    }
}
. G:\xr\config\BuildPaths.ps1 -Checkout $Buddy -Variant phase10 | Out-Null
Set-Location -LiteralPath $Buddy
if ($Tissue) {
    # Share the release dependencies with the same checkout's mesh build.
    # Keep model files, shader staging, logs and settings separate.
    $target = $env:CARGO_TARGET_DIR
    $variant = if ($BloodOnly -and $Splats) { 'phase14' } elseif ($BloodOnly) { 'phase14-mesh' }
               elseif ($Splats) { 'phase13' } elseif ($Graphics) { 'phase12' } else { 'phase11' }
    . G:\xr\config\BuildPaths.ps1 -Checkout $Buddy -Variant $variant | Out-Null
    $env:CARGO_TARGET_DIR = $target
    $env:DRAWBLOOD_ROOT = $PSScriptRoot
    $env:BLOOD_CACHE_DIR = Join-Path $env:XR_WORK_DIR cache
    $env:LOCALAPPDATA = Join-Path $env:XR_WORK_DIR local
    $env:BUDDY_FLESH_FIELD = '1'
    $env:BUDDY_DRAWBLOOD = $env:XR_OUT_DIR
    $env:BUDDY_DRAWBLOOD_MIXED = $null
    $env:BUDDY_DRAWBLOOD_STEPS = $null
    $env:BUDDY_DRAWBLOOD_FACTOR = $null
    $env:BUDDY_FIELD_CLUSTER = $null
    $env:BUDDY_HYBRID_FOLD = $null
    $env:BUDDY_LIVE_FOLD = $null
} else {
    $env:BUDDY_FLESH_FIELD = $null
    $env:BUDDY_DRAWBLOOD = $null
}
$out = $env:XR_OUT_DIR
$meshFiles = 'desktop.json','desktop_morph.spv','desktop_skin.spv'
if (!$LaunchOnly) {
    $env:CMAKE = 'C:\Users\Tera\bin\cmake-throttled.cmd'
    $env:CMAKE_BUILD_PARALLEL_LEVEL = '7'
    $env:CL_MPCount = '4'
    $env:MSBUILDDISABLENODEREUSE = '1'
    $process = Get-Process -Id $PID
    $affinity = $process.ProcessorAffinity
    $priority = $process.PriorityClass
    try {
        $process.ProcessorAffinity = [IntPtr][int64]0xFFF00000L
        $process.PriorityClass = 'BelowNormal'
        if ($Tissue) {
            scanopy run -- python -B .\tools\drawblood\build.py --integrator original
            if ($LASTEXITCODE) { throw 'Blood tissue compilation or validation failed.' }
        }
        if ($BloodOnly) {
            scanopy run -- python -B "$PSScriptRoot\tools\buddy_surface.py" $Buddy
            if ($LASTEXITCODE) { throw 'Blood adaptive surface compilation or validation failed.' }
        }
        if ($Graphics) {
            if (!(Select-String -LiteralPath .\companion\src\render\drawblood.rs -Pattern 'BUDDY_DRAWBLOOD_GRAPHICS' -Quiet)) {
                throw 'Buddy needs the Phase 12 desktop graphics adapter.'
            }
            scanopy run -- python -B "$PSScriptRoot\tools\buddy_graphics.py" $Buddy
            if ($LASTEXITCODE) { throw 'Blood graphics compilation or validation failed.' }
            foreach ($file in $meshFiles) {
                Copy-Item -LiteralPath "$shaders\$file" -Destination $out
            }
            $shaders = $out
            $meshFiles += 'graphics.json','body.spv','skin.spv','block.spv','plain.spv'
        }
        if ($Splats) {
            if (!(Select-String -LiteralPath .\companion\src\layer.rs -Pattern 'BUDDY_DRAWBLOOD_SPLATS' -Quiet)) {
                throw 'Buddy needs the Phase 13 desktop splat adapter.'
            }
            scanopy run -- python -B "$PSScriptRoot\tools\buddy_splats.py" $Buddy
            if ($LASTEXITCODE) { throw 'Blood splat compilation or validation failed.' }
            $shaders = $out
            if (!$Graphics) { $meshFiles = @() }
            $meshFiles += 'splats.json','place.spv','disc.spv','deep.spv','share.spv','all.spv','light.spv','shrink.spv','settle.spv'
        }
        $flags = @()
        if ($BloodOnly) {
            $meshFiles += 'surface.json','surface.spv'
            $flags += '--no-default-features'
            $features = scanopy run -- cargo tree --locked -p companion @flags --features drawblood -e features -i wgpu
            if ($LASTEXITCODE -or $features -match 'wgpu feature "wgsl"' -or !($features -match 'wgpu feature "spirv"')) {
                throw 'Expected SPIR-V input with WGSL disabled in the application.'
            }
            $features | Set-Content -LiteralPath "$out\wgpu-features.txt"
        }
        scanopy run -- cargo build --release --locked -j 5 -p companion @flags --features drawblood --bin companion
        if ($LASTEXITCODE) { throw 'Companion release build failed.' }
        if ($Verify -and $Splats) {
            $report = Join-Path $out ('verify-' + [guid]::NewGuid().ToString('N'))
            New-Item -ItemType Directory -Path $report | Out-Null
            $env:BUDDY_MESH_REPORT = $report
            $env:BUDDY_DRAWBLOOD_SPLATS = $shaders
            scanopy run -- cargo test --release --locked -j 5 -p companion --features drawblood --lib splats::tests::blood_desktop_splats -- --ignored --exact --nocapture
            if ($LASTEXITCODE -or !(Test-Path -LiteralPath "$report\splats-report.json")) {
                throw "Buddy splat comparison failed or did not run. Check $report"
            }
            Write-Output "Splat comparison: $report\splats-report.json"
            if ($BloodOnly -and !(Test-Path -LiteralPath "$report\splats-contact.png")) {
                throw 'Missing independent Blood surface comparison.'
            }
        }
        if ($Verify -and (!$Splats -or $BloodOnly)) {
            $env:BUDDY_DRAWBLOOD_SPLATS = $null
            $env:BUDDY_DRAWBLOOD_MESH = $shaders
            if ($Tissue) {
                $report = Join-Path $out ('verify-' + [guid]::NewGuid().ToString('N'))
                New-Item -ItemType Directory -Path $report | Out-Null
            }
            $env:BUDDY_MESH_REPORT = if ($Graphics) { $report } else { $out }
            scanopy run -- cargo test --release --locked -j 5 -p companion --features drawblood --lib render::drawblood::live_mesh_matches_buddy -- --ignored --exact --nocapture
            if ($LASTEXITCODE) { throw 'Buddy mesh comparison failed.' }
            if ($Graphics -and !(Test-Path -LiteralPath "$report\mesh-4.png")) {
                throw 'Missing Buddy graphics comparison output.'
            }
            if ($Tissue) {
                $env:BUDDY_MESH_REPORT = $report
                scanopy run -- cargo test --release --locked -j 5 -p companion --features drawblood --lib flesh::tests::desktop_blood_tissue -- --ignored --exact --nocapture
                if ($LASTEXITCODE -or !(Test-Path -LiteralPath "$report\tissue.json")) {
                    throw "Buddy tissue comparison failed or did not run. Check $report"
                }
                Write-Output "Tissue comparison: $report\tissue.json"
            }
        }
    } finally {
        $process.ProcessorAffinity = $affinity
        $process.PriorityClass = $priority
    }
    $app = Join-Path $out ('desktop-' + [guid]::NewGuid().ToString('N'))
    New-Item -ItemType Directory -Path "$app\assets\model","$app\shaders" | Out-Null
    Copy-Item -LiteralPath "$env:CARGO_TARGET_DIR\release\companion.exe" -Destination $app
    foreach ($file in $meshFiles) {
        Copy-Item -LiteralPath "$shaders\$file" -Destination "$app\shaders"
    }
    if ($Tissue) {
        Copy-Item -LiteralPath "$out\field.json" -Destination "$app\shaders"
        foreach ($stage in 'carry','start','strain','go','tell','blend','show','even','wake','predict','thick','damp') {
            Copy-Item -LiteralPath "$out\$stage.spv" -Destination "$app\shaders"
        }
    }
    # Buddy locates assets by avatar.vrm, then prefers phalia.splats when present.
    if ($Splats) { Copy-Item -LiteralPath assets\phalia.splats -Destination "$app\assets" }
    foreach ($file in 'avatar.vrm','icon.png','flesh.dll') {
        Copy-Item -LiteralPath "assets\$file" -Destination "$app\assets"
    }
    Copy-Item -LiteralPath assets\moves -Destination "$app\assets" -Recurse
    foreach ($file in 'mmm_v6_soma_fp32.onnx','onnxruntime.dll','sprong.pack','staystill.pack','walk.json') {
        Copy-Item -LiteralPath "assets\model\$file" -Destination "$app\assets\model"
    }
    Split-Path $app -Leaf | Set-Content -LiteralPath "$out\current.txt"
} else {
    $name = Get-Content -LiteralPath "$out\current.txt" -First 1
    if ($name -notmatch '^desktop-[0-9a-f]{32}$') { throw 'Invalid desktop build.' }
    $app = Join-Path $out $name
}
Write-Output "Buddy desktop build: $app"
if ($BuildOnly -or $Verify) { return }
# Keep the app's mutex, settings and character data independent of installed Buddy.
$env:LOCALAPPDATA = Join-Path $env:XR_WORK_DIR profile
$settings = Join-Path $env:LOCALAPPDATA Buddy
New-Item -ItemType Directory -Force -Path $settings | Out-Null
if (!(Test-Path -LiteralPath "$settings\settings.json")) {
    @{tall=500; flesh=$true; notices=$false; screen_light=$false; company='Never'; move_aside='Off'} |
        ConvertTo-Json | Set-Content -LiteralPath "$settings\settings.json"
}
$bundle = Join-Path $app shaders
if ($Splats) { $env:BUDDY_DRAWBLOOD_SPLATS = $bundle }
if (!$Splats -or $BloodOnly) { $env:BUDDY_DRAWBLOOD_MESH = $bundle }
if ($Tissue) { $env:BUDDY_DRAWBLOOD = $bundle }
$env:BUDDY_BLOOD_GPU = $null
$env:BUDDY_TRIAL = $null
$log = Join-Path $app ('desktop-' + (Get-Date -Format yyyyMMdd-HHmmss-fff))
$child = Start-Process -FilePath (Get-Command scanopy.exe).Source -WorkingDirectory $app -ArgumentList @('run','--',"$app\companion.exe") -WindowStyle Hidden -RedirectStandardError "$log.log" -RedirectStandardOutput "$log.txt" -PassThru
Write-Output "Buddy desktop log: $log.log"
Write-Output "Launcher PID: $($child.Id)"
