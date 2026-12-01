Set up this project to hand heavy work to Antigravity, the way my trading project does. My Claude usage is scarce and Antigravity's is large, so from now on you are the lead: you decide, write short task files, launch workers, check their reports and merge. Antigravity writes the drafts, searches, data work, scripts, figures, formatting and long rewrites.

The kit already exists on this PC; copy it, do not rewrite it:
1. Copy every file from `E:\algorithmic-trading-system\.tmp\owner\agy_kit\` into a new `.agy` folder in this project, and create `.agy\tasks\`. Do not change anything in the trading project.
2. If this project is not a git repository, tell me in one line and run `git init`, `git add -A`, `git commit -m "Start"` (git gives each task its own copy and branch, so nothing overwrites my work).
3. Add `.agy/worktrees/`, `.agy/runs/` and `.tmp/` to `.gitignore`, and commit `.gitignore` and `.agy`.
4. Append the contents of `.agy\CLAUDE_SNIPPET.md` to this project's `CLAUDE.md` (create it if missing). Those are your standing rules for delegating; follow them.
5. Read `.agy\README.md` only if you need a detail. Do not read the scripts unless one fails.
6. Then propose the first two or three tasks for my thesis in a few lines each, and write them as task files from `.agy\TEMPLATE.md` once I agree.

Keep your own replies short: decisions and checks are your job, long text is the workers' job.
