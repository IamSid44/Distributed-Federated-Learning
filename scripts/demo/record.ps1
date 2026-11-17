# Recorded backup of the demo acts.
#   .\scripts\demo\record.ps1 -Act 2          record act 2 headless (no dashboard, no pauses) and save runs\_demo\backup\act2
#   .\scripts\demo\record.ps1 -Act all        record acts 1 to 5, one after the other
#   .\scripts\demo\record.ps1 -Replay 2 [-Speed 5]   replay the saved backup of act 2 into the dashboard
[CmdletBinding(PositionalBinding=$false)]
param(
    [string]$Act = "",
    [string]$Replay = "",
    [double]$Speed = 5,
    [Parameter(ValueFromRemainingArguments = $true)] [string[]]$Rest
)
$root = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
$py = Join-Path $root ".venv\Scripts\python.exe"
if (-not (Test-Path $py)) { $py = "python" }
Set-Location $root
if ($Replay) { & $py -u scripts/demo/demo.py replay $Replay --speed $Speed @Rest; exit $LASTEXITCODE }
if (-not $Act) { Write-Host "give -Act 1..5|all or -Replay 1..5"; exit 2 }
$acts = if ($Act -eq "all") { 1..5 } else { @($Act) }
$worst = 0
foreach ($a in $acts) {
    & $py -u scripts/demo/demo.py record $a @Rest
    if ($LASTEXITCODE -gt $worst) { $worst = $LASTEXITCODE }
}
exit $worst
