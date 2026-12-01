# Waits until every named task has written its report.
# Exit 0 = all reports exist; 4 = time ran out (the output names the tasks still missing).
# Usage (Claude runs it in the background, then ends its turn):
#   powershell.exe -NoProfile -ExecutionPolicy Bypass -File .agy\watch_tasks.ps1 -Tasks T01,T02
param(
    [Parameter(Mandatory = $true)][string[]]$Tasks,
    [int]$TimeoutMinutes = 360
)
$kit = $PSScriptRoot
$root = Split-Path $kit -Parent
$useGit = Test-Path (Join-Path $root '.git')
# With -File, "T01,T02" arrives as one string.
$list = @(($Tasks -join ',') -split ',' | ForEach-Object { $_.Trim() } | Where-Object { $_ })

function Get-ReportPath([string]$t) {
    $id = $t.ToLower()
    if ($useGit) { Join-Path $kit "worktrees\$id\.tmp\REPORT.md" } else { Join-Path $kit "runs\$id\REPORT.md" }
}

$deadline = (Get-Date).AddMinutes($TimeoutMinutes)
while ($true) {
    $missing = @($list | Where-Object { -not (Test-Path (Get-ReportPath $_)) })
    if ($missing.Count -eq 0) {
        Write-Host "All reports written: $($list -join ', ')"
        foreach ($t in $list) { Write-Host "  $(Get-ReportPath $t)" }
        exit 0
    }
    if ((Get-Date) -gt $deadline) {
        Write-Host "Time ran out after $TimeoutMinutes minutes. Still no report from: $($missing -join ', ')"
        exit 4
    }
    Start-Sleep -Seconds 60
}
