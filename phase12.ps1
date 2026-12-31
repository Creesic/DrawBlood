[CmdletBinding()]
param(
    [string]$Buddy,
    [switch]$BuildOnly,
    [switch]$Verify,
    [switch]$LaunchOnly
)
$ErrorActionPreference = 'Stop'
& "$PSScriptRoot\phase10.ps1" @PSBoundParameters -Tissue -Graphics
