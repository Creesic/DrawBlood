param([string]$Capture, [switch]$BuildOnly, [switch]$Verify)
$ErrorActionPreference = 'Stop'
& "$PSScriptRoot\phase8.ps1" @PSBoundParameters -Animated
exit $LASTEXITCODE
