# Run a list of python module command lines one after another, each logging to runs\<label>.log.
# Optionally wait first until a file exists (another lane's result).
#   powershell -File scripts\queue_lanes.ps1 -WaitFor "runs\x.done" -Jobs "e12|dfl.unlearning --seeds 0 1 2;e9|dfl.grid experiments/e9/grid.yaml"
# Jobs are separated by ';', label and command by '|'. Writes runs\<lane>.done at the end.
param(
    [string]$Jobs,
    [string]$Lane = "lane",
    [string]$WaitFor = ""
)
$ErrorActionPreference = "Continue"
$root = Split-Path -Parent $PSScriptRoot
$py = Join-Path (Split-Path -Parent $root) "Distributed-Federated-Learning\.venv\Scripts\python.exe"
if (-not (Test-Path $py)) { $py = Join-Path $root ".venv\Scripts\python.exe" }
Set-Location $root
if ($WaitFor) { while (-not (Test-Path $WaitFor)) { Start-Sleep -Seconds 30 } }
foreach ($job in ($Jobs -split ";" | Where-Object { $_.Trim() })) {
    $label, $cmd = $job.Trim() -split "\|", 2
    $argv = @("-u", "-m") + ($cmd.Trim() -split " +")
    & $py @argv *> (Join-Path $root "runs\$label.log")
}
New-Item -ItemType File -Force (Join-Path $root "runs\$Lane.done") | Out-Null
