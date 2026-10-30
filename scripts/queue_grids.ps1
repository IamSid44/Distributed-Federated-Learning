# Run experiment grids one after another, after an optional process finishes.
#   powershell -File scripts\queue_grids.ps1 -WaitPid 1234 -Grids experiments/e6/grid.yaml,experiments/e4/grid.yaml
# Each grid logs to runs\<grid dir name>.log. Finished runs are skipped, so re-running resumes.
param(
    [int]$WaitPid = 0,
    [string[]]$Grids
)
$ErrorActionPreference = "Continue"
$root = Split-Path -Parent $PSScriptRoot
$py = Join-Path (Split-Path -Parent $root) "Distributed-Federated-Learning\.venv\Scripts\python.exe"
if (-not (Test-Path $py)) { $py = Join-Path $root ".venv\Scripts\python.exe" }
if ($WaitPid -gt 0) {
    while (Get-Process -Id $WaitPid -ErrorAction SilentlyContinue) { Start-Sleep -Seconds 30 }
}
Set-Location $root
# With -File, "a,b" arrives as one string: split it here.
$Grids = $Grids | ForEach-Object { $_ -split "," } | Where-Object { $_ }
foreach ($g in $Grids) {
    $name = Split-Path -Leaf (Split-Path -Parent $g)
    & $py -u -m dfl.grid $g *> (Join-Path $root "runs\$name.log")
}
