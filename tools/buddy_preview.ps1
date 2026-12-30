param([Parameter(Mandatory)][string]$Capture, [Parameter(Mandatory)][string]$Report)
$ErrorActionPreference = 'Stop'
$env:BUDDY_RENDER = (Resolve-Path "$PSScriptRoot\..\..\buddy\tools\flesh-bench\portable\character\avatar").Path
$run = Get-Content -LiteralPath $Report -Raw | ConvertFrom-Json
$dir = $run.work
$dest = Split-Path -Parent $Report
$pose = Get-FileHash -LiteralPath "$Capture\sit_and_stand.pose"
if ($pose.Hash -ne $run.inputs.'sit_and_stand.pose') { throw 'The clip differs from the recorded GPU run.' }
Push-Location -LiteralPath $dir
try {
    scanopy run -- rustc --edition=2024 -C opt-level=3 -C codegen-units=2 "$PSScriptRoot\buddy_preview.rs" -o "$dir\preview.exe"
    if ($LASTEXITCODE) { throw 'Preview build failed' }
    Set-Location -LiteralPath $Capture
    scanopy run -- "$dir\preview.exe" "$dir\audit\history.bin" "$dir\movie.rgb"
    if ($LASTEXITCODE) { throw 'Preview rasterization failed' }
    Set-Location -LiteralPath $dir
    $filters = @(
        "drawtext=fontfile='C\:/Windows/Fonts/segoeuib.ttf':text='Buddy':x=46:y=32:fontsize=45:fontcolor=0x11283D"
        "drawtext=fontfile='C\:/Windows/Fonts/segoeui.ttf':text='Recorded motion    /    60 Hz':x=46:y=944:fontsize=25:fontcolor=0x254459"
        "drawtext=fontfile='C\:/Windows/Fonts/segoeuib.ttf':text='Tissue displacement':x=846:y=38:fontsize=36:fontcolor=white"
        "drawtext=fontfile='C\:/Windows/Fonts/segoeui.ttf':text='3 000 points    /    RTX 4090':x=846:y=944:fontsize=25:fontcolor=0xBDD1DF"
        "drawbox=x=1320:y=949:w=18:h=18:color=0x44D3D8:t=fill"
        "drawtext=fontfile='C\:/Windows/Fonts/segoeui.ttf':text='0 mm':x=1348:y=944:fontsize=24:fontcolor=white"
        "drawbox=x=1442:y=949:w=18:h=18:color=0xFF9038:t=fill"
        "drawtext=fontfile='C\:/Windows/Fonts/segoeui.ttf':text='20+ mm':x=1470:y=944:fontsize=24:fontcolor=white"
        "scale=1280:800:flags=lanczos"
    ) -join ','
    scanopy run -- ffmpeg -y -v error -filter_threads 3 -f rawvideo -pix_fmt rgb24 -s 1600x1000 -r 30 -i movie.rgb -vf $filters -an -vcodec libx264 -threads 4 -pix_fmt yuv420p -crf 16 -movflags +faststart "$dest\Buddy-4090.mp4"
    if ($LASTEXITCODE) { throw 'Encoding failed' }
    Write-Output "$dest\Buddy-4090.mp4"
} finally {
    Pop-Location
}
