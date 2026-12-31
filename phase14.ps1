[CmdletBinding()]
param(
    [string]$Buddy,
    [switch]$BuildOnly,
    [switch]$Verify,
    [switch]$LaunchOnly,
    [switch]$Mesh
)
$ErrorActionPreference = 'Stop'
$useSplats = !$Mesh
$PSBoundParameters.Remove('Mesh') | Out-Null
& "$PSScriptRoot\phase10.ps1" @PSBoundParameters -Splats:$useSplats -BloodOnly
