# Antigravity kit for another project (the thesis)

The same setup the trading project uses: Claude plans and checks, Antigravity does the heavy work in its own copy of the project, and Claude is woken when the reports are written.

## One-time setup (owner, about 5 minutes)
1. Copy this whole folder into the thesis project and rename it `.agy` (so the project has `<thesis>\.agy\start_task.ps1`). Make an empty `.agy\tasks` folder.
2. Git is strongly recommended (each task gets its own copy and branch, nothing overwrites your work, and you can undo). If the thesis folder is not a git repository yet, in PowerShell inside the thesis folder: `git init`, then `git add -A`, then `git commit -m "Start"`. Without git the kit still works, but only one task at a time, writing straight into your files.
3. Add these lines to the thesis's `.gitignore` and commit it:
   ```
   .agy/worktrees/
   .agy/runs/
   .tmp/
   ```
4. Open `CLAUDE_SNIPPET.md` and paste its contents into the thesis project's `CLAUDE.md` (create the file if there is none).
5. Antigravity must be signed in (`%LOCALAPPDATA%\agy\bin\agy.exe` is the same program the trading project uses).

## What to tell the thesis Claude session
> Read `.agy/README.md` and the "Delegating to Antigravity" section of `CLAUDE.md`. From now on, anything that would use a lot of Claude usage (literature searches, drafting, data work, formatting, long rewrites) goes to Antigravity as a task file; you plan, launch, check and merge. Start by proposing the first two or three tasks.

## Commands (Claude runs these; you can too)
- Start: `powershell.exe -NoProfile -ExecutionPolicy Bypass -File .agy\start_task.ps1 -Task T01`
- Wait for reports: `powershell.exe -NoProfile -ExecutionPolicy Bypass -File .agy\watch_tasks.ps1 -Tasks T01,T02`
- Continue after a quota stop: `... start_task.ps1 -Task T01 -Resume`
- Clean up after merging: `... remove_task.ps1 -Task T01`

Worker windows open minimized on the taskbar; click one to watch it. Each worker's report lands in `.agy\worktrees\<id>\.tmp\REPORT.md` (or `.agy\runs\<id>\REPORT.md` without git).

## Good tasks for Antigravity
Literature search on a question (with DOIs), a first draft of a section from your outline, cleaning a dataset and writing the analysis script, making figures, reformatting references, a proofreading pass that lists changes, checking every citation in a chapter.

## Keep for Claude or yourself
The thesis argument, what the results mean, final wording of key claims, and checking: a worker's citation or number is a claim until someone opens the source or reruns the command.
