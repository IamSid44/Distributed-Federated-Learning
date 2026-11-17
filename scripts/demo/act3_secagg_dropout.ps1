# Act 3 of the live demo. Usage:  .\scripts\demo\act3_secagg_dropout.ps1 [-Rounds N] [-Clients N] [-Profile laptop|cluster] [extra demo.py flags]
# Env vars work too (DEMO_ROUNDS, DEMO_CLIENTS, DEMO_PROFILE, DEMO_NO_PAUSE=1, ...); see scripts/demo/README.md.
[CmdletBinding(PositionalBinding=$false)]
param(
    [int]$Rounds = 0,
    [int]$Clients = 0,
    [string]$Profile = "",
    [Parameter(ValueFromRemainingArguments = $true)] [string[]]$Rest
)
$root = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
$py = Join-Path $root ".venv\Scripts\python.exe"
if (-not (Test-Path $py)) { $py = "python" }
Set-Location $root
$argv = @("scripts/demo/demo.py", "act3")
if ($Rounds -gt 0) { $argv += @("--rounds", $Rounds) }
if ($Clients -gt 0) { $argv += @("--clients", $Clients) }
if ($Profile) { $argv += @("--profile", $Profile) }
if ($Rest) { $argv += $Rest }
& $py -u @argv
exit $LASTEXITCODE
