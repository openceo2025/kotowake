[CmdletBinding()]
param(
    [Parameter(ValueFromRemainingArguments = $true)]
    [string[]] $PytestArgument
)

$ErrorActionPreference = 'Stop'
$repoRoot = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
$expectedRoot = 'C:\dev\kotowake'

if (-not [string]::Equals($repoRoot, $expectedRoot, [StringComparison]::OrdinalIgnoreCase)) {
    throw "This runner is pinned to $expectedRoot but was invoked from $repoRoot."
}

$wslOutput = & wsl.exe -d Ubuntu-22.04 --cd /mnt/c/dev/kotowake -- bash scripts/test-all-wsl.sh @PytestArgument
$exitCode = $LASTEXITCODE
$wslOutput | Write-Output
exit $exitCode
