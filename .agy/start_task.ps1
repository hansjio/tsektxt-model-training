# Starts an Antigravity worker on one task file: in its own git worktree and branch when the project
# is a git repository, else in the project folder itself (then only one task at a time).
# Usage: powershell.exe -NoProfile -ExecutionPolicy Bypass -File .agy\start_task.ps1 -Task T01 [-Resume] [-Base main] [-Model name]
param(
    [Parameter(Mandatory = $true)][string]$Task,
    [string]$Model = '',
    [switch]$Resume,
    [string]$Base = ''
)
$kit = $PSScriptRoot
$root = Split-Path $kit -Parent
$taskFile = Get-ChildItem (Join-Path $kit 'tasks') -Filter "$Task*.md" -ErrorAction SilentlyContinue | Select-Object -First 1
if (-not $taskFile) { throw "No task file matching .agy\tasks\$Task*.md. Nothing was changed." }

$agyCmd = Get-Command 'agy.exe' -CommandType Application -ErrorAction SilentlyContinue | Select-Object -First 1
$agyExe = if ($agyCmd) { $agyCmd.Path } else { Join-Path $env:LOCALAPPDATA 'agy\bin\agy.exe' }
if (-not (Test-Path -LiteralPath $agyExe -PathType Leaf)) { throw "Antigravity CLI not found at '$agyExe'. Nothing was changed." }

$id = $Task.ToLower()
Set-Location $root
if (Test-Path (Join-Path $root '.git')) {
    $branch = "agy/$id"
    $wt = Join-Path $kit "worktrees\$id"
    $baseBranch = if ($Base) { $Base } else { (git rev-parse --abbrev-ref HEAD).Trim() }
    if (-not (Test-Path $wt)) {
        git show-ref --verify --quiet "refs/heads/$branch"
        if ($LASTEXITCODE -eq 0) { git worktree add $wt $branch | Out-Null }
        else { git worktree add -b $branch $wt $baseBranch | Out-Null }
        if (-not (Test-Path $wt)) { throw "git worktree add failed for $branch. Nothing was started." }
    }
    $runDir = Join-Path $wt '.tmp'
    $taskRel = '.tmp/TASK.md'
    $reportRel = '.tmp/REPORT.md'
    $where = "branch $branch in $wt (from $baseBranch)"
} else {
    $wt = $root
    $runDir = Join-Path $kit "runs\$id"
    $taskRel = ".agy/runs/$id/TASK.md"
    $reportRel = ".agy/runs/$id/REPORT.md"
    $where = "$root (no git: run one task at a time)"
}

New-Item -ItemType Directory -Force $runDir | Out-Null
Remove-Item (Join-Path $runDir 'REPORT.md') -ErrorAction SilentlyContinue
$body = (Get-Content (Join-Path $kit 'COMMON.md') -Raw) + "`r`n" + (Get-Content $taskFile.FullName -Raw)
$body = $body.Replace('{{REPORT}}', $reportRel)
[IO.File]::WriteAllText((Join-Path $runDir 'TASK.md'), $body, (New-Object System.Text.UTF8Encoding($false)))

# Trust exactly this folder in the Antigravity CLI, so the worker does not stop to ask.
$settings = Join-Path $env:USERPROFILE '.gemini\antigravity-cli\settings.json'
if (Test-Path $settings) {
    $json = Get-Content $settings -Raw | ConvertFrom-Json
    $trusted = @($json.trustedWorkspaces | Where-Object { $_ })
    if ($trusted -notcontains $wt) {
        Copy-Item $settings "$settings.bak-agykit" -Force
        if ($json.PSObject.Properties.Name -contains 'trustedWorkspaces') { $json.trustedWorkspaces = $trusted + $wt }
        else { $json | Add-Member -NotePropertyName trustedWorkspaces -NotePropertyValue @($wt) }
        # UTF-8 without a byte-order mark: Antigravity rejects a settings file that starts with one.
        [IO.File]::WriteAllText($settings, ($json | ConvertTo-Json -Depth 20), (New-Object System.Text.UTF8Encoding($false)))
    }
}

$launcher = Join-Path $runDir 'launch_agy.ps1'
$prompt = "Read the task file $taskRel in this folder and carry it out exactly, step by step. When done, write your report to $reportRel as the task file describes."
if ($Resume) {
    # Close the cut-off session's window; its launcher path is unique to this task.
    Get-CimInstance Win32_Process -Filter "Name='powershell.exe'" -ErrorAction SilentlyContinue |
        Where-Object { $_.CommandLine -and $_.CommandLine.Contains($launcher) } |
        ForEach-Object {
            Get-CimInstance Win32_Process -Filter "ParentProcessId=$($_.ProcessId)" | ForEach-Object { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }
            Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue
        }
    $prompt = "Read the task file $taskRel in this folder. An earlier session started this task and was cut off. First look at what is already done (git status, git diff and git log, or the files the task names). Keep what is correct, finish the rest, run the checks the task names, and write $reportRel."
}

$modelArg = if ($Model) { "--model '$($Model.Replace("'", "''"))' " } else { '' }
@"
Set-Location '$($wt.Replace("'", "''"))'
`$Host.UI.RawUI.WindowTitle = 'Antigravity - $Task'
& '$($agyExe.Replace("'", "''"))' $modelArg-i '$($prompt.Replace("'", "''"))'
"@ | Set-Content -Path $launcher -Encoding UTF8

# Window style 7 = minimized without taking the keyboard focus.
$shell = New-Object -ComObject WScript.Shell
[void]$shell.Run("powershell -NoExit -ExecutionPolicy Bypass -File `"$launcher`"", 7, $false)
Write-Host "Started $Task on $where"
