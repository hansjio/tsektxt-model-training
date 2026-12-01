# Rules for every task (read first)

You are a worker on the owner's thesis project. Claude (the lead) wrote the task below, will check your work, and decides what goes into the thesis.

1. Do exactly the task. Change only files in the areas on its "Allow" line; nothing in "Must not". If a decision in the task is wrong or impossible, do not work around it: say so in the report.
2. **Never invent anything.** No made-up sources, quotes, page numbers, data, results or statistics. Every source you cite you actually opened: give the full reference plus a DOI or link. Anything you could not check is marked `UNVERIFIED` in the text and listed in the report.
3. Numbers come from a command or a file you ran or read; list the command so the lead can rerun it.
4. Keep the owner's writing style and the document's existing format, headings and citation style. Do not rewrite text the task did not ask you to touch.
5. No "Co-Authored-By" or "Generated with" lines anywhere.
6. If this folder is a git repository: commit your work on the current branch when done, with a short message. Never push, merge, switch branch, reset or delete other work.
7. If you are stuck, write the report starting with `BLOCKED:` and what you need, then stop.
8. When done, write the report to `{{REPORT}}` (at most 40 lines):
   - what you did, decision by decision;
   - files changed;
   - sources used, each with its DOI or link, and which ones you could not verify;
   - commands you ran and their real results (failures included);
   - open questions for the owner.

---
