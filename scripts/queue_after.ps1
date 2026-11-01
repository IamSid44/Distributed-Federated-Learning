# After a process exits, run python module command lines one by one, each logging to runs\<label>.log.
#   powershell -File scripts\queue_after.ps1 -WaitPid 1234 -Jobs "e5=dfl.deploy.experiments e5","e0=dfl.deploy.experiments e0"
param(
    [int]$WaitPid = 0,
    [string[]]$Jobs
)
$ErrorActionPreference = "Continue"
$root = Split-Path -Parent $PSScriptRoot
$py = Join-Path (Split-Path -Parent $root) "Distributed-Federated-Learning\.venv\Scripts\python.exe"
if (-not (Test-Path $py)) { $py = Join-Path $root ".venv\Scripts\python.exe" }
if ($WaitPid -gt 0) {
    while (Get-Process -Id $WaitPid -ErrorAction SilentlyContinue) { Start-Sleep -Seconds 30 }
}
Set-Location $root
$Jobs = $Jobs | ForEach-Object { $_ -split "," } | Where-Object { $_ }  # -File passes "a,b" as one string
foreach ($job in $Jobs) {
    $label, $cmd = $job -split "=", 2
    $argv = @("-u", "-m") + ($cmd -split " ")
    & $py @argv *> (Join-Path $root "runs\$label.log")
}
