# Removes a finished task's worktree and branch (git) or its run folder (no git). Run after merging.
# git refuses to delete a branch that is not merged, so unmerged work is never lost; pass -KeepBranch to keep it anyway.
param(
    [Parameter(Mandatory = $true)][string]$Task,
    [switch]$KeepBranch
)
$kit = $PSScriptRoot
$root = Split-Path $kit -Parent
$id = $Task.ToLower()
Set-Location $root
if (Test-Path (Join-Path $root '.git')) {
    $wt = Join-Path $kit "worktrees\$id"
    if (Test-Path $wt) { git worktree remove $wt }
    if (-not $KeepBranch) { git branch -d "agy/$id" }
} else {
    Remove-Item (Join-Path $kit "runs\$id") -Recurse -Force -ErrorAction SilentlyContinue
}
