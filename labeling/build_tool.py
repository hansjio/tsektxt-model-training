"""Build a self-contained offline labeling page (labeler.html) from batch.csv.

    python labeling/build_tool.py
    python labeling/build_tool.py --batch .tmp/labeling/batch.csv --out .tmp/labeling/labeler.html

Pure Python standard library. No external scripts, fonts, or network requests on load.
"""
import argparse
import csv
import json
from pathlib import Path

DEFAULT_BATCH = Path("data/external/labeling/batch.csv")
DEFAULT_OUT = Path("data/external/labeling/labeler.html")

SKIP_REASONS = [
    "opinion or no claim",
    "post gone or text differs",
    "fully English",
    "off topic",
    "outside Feb 8 - May 9 2022",
    "unsure",
]

HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Taglish Post Labeler (Offline)</title>
<style>
  :root {
    --bg: #f6f7f9;
    --card: #ffffff;
    --ink: #1b2430;
    --muted: #5b6778;
    --border: #d8dee6;
    --accent: #1d4ed8;
    --ok: #15803d;
    --ok-bg: #dcfce7;
    --bad: #b91c1c;
    --bad-bg: #fee2e2;
    --skip: #92400e;
    --skip-bg: #fef3c7;
    --warn-bg: #fff7ed;
    --warn-border: #fdba74;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0;
    padding: 16px;
    font-family: system-ui, -apple-system, "Segoe UI", Roboto, sans-serif;
    background: var(--bg);
    color: var(--ink);
    line-height: 1.5;
  }
  .wrap { max-width: 880px; margin: 0 auto; }
  .card {
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 16px 20px;
    margin-bottom: 14px;
  }
  .row { display: flex; flex-wrap: wrap; gap: 10px; align-items: center; }
  .between { justify-content: space-between; }
  .reminder {
    background: var(--warn-bg);
    border: 1px solid var(--warn-border);
    border-radius: 8px;
    padding: 10px 14px;
    font-size: 14px;
    margin-bottom: 14px;
  }
  h1 { font-size: 19px; margin: 0 0 8px; }
  h2 { font-size: 15px; margin: 0 0 8px; color: var(--muted); }
  label.small { font-size: 13px; font-weight: 600; color: var(--muted); display: block; margin-bottom: 4px; }
  input[type="text"], input[type="url"], input[type="number"], select, textarea {
    font: inherit;
    padding: 8px 10px;
    border: 1px solid var(--border);
    border-radius: 6px;
    background: #fff;
    color: var(--ink);
  }
  input[type="url"], textarea { width: 100%; }
  textarea { min-height: 64px; resize: vertical; }
  button, .btn-link {
    font: inherit;
    font-weight: 600;
    padding: 8px 14px;
    border: 1px solid var(--border);
    border-radius: 7px;
    background: #fff;
    color: var(--ink);
    cursor: pointer;
    text-decoration: none;
    display: inline-block;
  }
  button:hover, .btn-link:hover { background: #f1f5f9; }
  button:disabled { opacity: 0.45; cursor: not-allowed; }
  .annotator-group { display: inline-flex; gap: 6px; }
  .annotator-btn.active { background: var(--accent); color: #fff; border-color: var(--accent); }
  .badge {
    display: inline-block;
    padding: 2px 9px;
    border-radius: 999px;
    font-size: 12px;
    font-weight: 600;
    background: #e2e8f0;
    color: #334155;
  }
  .badge.core { background: #dbeafe; color: #1e40af; }
  .badge.spare { background: #f1f559; background: #ede9fe; color: #5b21b6; }
  .badge.done { background: var(--ok-bg); color: var(--ok); }
  .badge.draft { background: var(--skip-bg); color: var(--skip); }
  .post-text {
    background: #f8fafc;
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 14px 16px;
    font-size: 16px;
    white-space: pre-wrap;
    word-break: break-word;
    margin: 12px 0;
  }
  .links-box { display: flex; flex-wrap: wrap; gap: 10px; align-items: center; margin-top: 8px; }
  .fc-box {
    margin-top: 10px;
    padding: 10px 12px;
    border-radius: 8px;
    background: #f8fafc;
    border: 1px dashed #94a3b8;
    font-size: 14px;
  }
  .fc-box strong { display: block; margin-bottom: 4px; }
  .label-buttons { display: flex; flex-wrap: wrap; gap: 10px; margin: 12px 0; }
  .btn-credible.active { background: var(--ok); color: #fff; border-color: var(--ok); }
  .btn-not-credible.active { background: var(--bad); color: #fff; border-color: var(--bad); }
  .btn-skip.active { background: var(--skip); color: #fff; border-color: var(--skip); }
  .status-msg { font-size: 13px; margin: 6px 0; min-height: 20px; }
  .status-msg.err { color: var(--bad); font-weight: 600; }
  .status-msg.ok { color: var(--ok); font-weight: 600; }
  .field { margin-top: 12px; }
  .hidden { display: none; }
  .nav-jump { width: 84px; }
  .progress-text { font-weight: 700; font-size: 15px; }
  .sub { font-size: 13px; color: var(--muted); }
  .file-label {
    display: inline-block;
    padding: 8px 14px;
    border: 1px solid var(--border);
    border-radius: 7px;
    background: #fff;
    font-weight: 600;
    cursor: pointer;
  }
  .file-label:hover { background: #f1f5f9; }
</style>
</head>
<body>
<div class="wrap">
  <div class="reminder">
    <strong>Reminder:</strong> Work alone, go in order, and click <strong>Export CSV</strong> after every session to save a backup file (<code>labels_a1.csv</code> or <code>labels_a2.csv</code>).
  </div>

  <div class="card">
    <div class="row between">
      <div>
        <h1>Taglish Election Post Labeler</h1>
        <div class="sub">Offline single-post labeling tool &middot; Autosaves to this browser</div>
      </div>
      <div id="progress-display" class="progress-text">done 0 of 0 core</div>
    </div>

    <div class="row between" style="margin-top: 12px;">
      <div class="row">
        <div class="annotator-group" role="group" aria-label="Choose annotator">
          <button type="button" id="btn-a1" class="annotator-btn">Annotator 1</button>
          <button type="button" id="btn-a2" class="annotator-btn">Annotator 2</button>
        </div>
        <input type="text" id="annotator-name" placeholder="Your name" aria-label="Annotator name">
      </div>
      <div class="row">
        <button type="button" id="btn-export">Export CSV</button>
        <label class="file-label" for="import-file">Import CSV</label>
        <input type="file" id="import-file" accept=".csv,text/csv" class="hidden">
      </div>
    </div>
    <div id="io-status" class="status-msg"></div>
  </div>

  <div class="card" id="post-card">
    <div class="row between">
      <div class="row">
        <strong id="post-order">Post #1</strong>
        <span id="post-tier" class="badge core">Core</span>
        <span id="post-meta" class="sub"></span>
      </div>
      <span id="post-status-badge" class="badge">Not labeled</span>
    </div>

    <div id="post-text" class="post-text"></div>

    <div class="links-box">
      <a id="link-open-post" class="btn-link" href="#" target="_blank" rel="noopener noreferrer">Open post</a>
      <a id="link-search-fc" class="btn-link" href="#" target="_blank" rel="noopener noreferrer">Search fact-checks &amp; COMELEC</a>
      <a id="link-search-web" class="btn-link" href="#" target="_blank" rel="noopener noreferrer">Search Google</a>
    </div>

    <div id="factcheck-box" class="fc-box hidden">
      <strong>Where to look (not the answer)</strong>
      <a id="link-factcheck" href="#" target="_blank" rel="noopener noreferrer"></a>
    </div>
  </div>

  <div class="card">
    <h2>Your decision (no hints, decide independently)</h2>
    <div class="label-buttons">
      <button type="button" id="btn-credible" class="btn-credible">1 = Credible</button>
      <button type="button" id="btn-not-credible" class="btn-not-credible">0 = Not credible</button>
      <button type="button" id="btn-skip" class="btn-skip">Skip</button>
      <button type="button" id="btn-clear">Clear</button>
    </div>

    <div id="evidence-field" class="field">
      <label class="small" for="evidence-url">Evidence URL (required for 1 or 0; must start with http)</label>
      <input type="url" id="evidence-url" placeholder="https://...">
    </div>

    <div id="skip-field" class="field hidden">
      <label class="small" for="skip-reason">Skip reason (required for Skip)</label>
      <select id="skip-reason">
        <option value="">-- Choose a skip reason --</option>
      </select>
    </div>

    <div class="field">
      <label class="small" for="notes-input">Notes (optional)</label>
      <textarea id="notes-input" placeholder="Optional note about the claim or source"></textarea>
    </div>

    <div id="validation-msg" class="status-msg"></div>

    <div class="row between" style="margin-top: 14px;">
      <div class="row">
        <button type="button" id="btn-back">Back</button>
        <button type="button" id="btn-next">Next</button>
        <button type="button" id="btn-next-unlabeled">Next unlabeled</button>
      </div>
      <div class="row">
        <label class="sub" for="jump-input">Jump to #</label>
        <input type="number" id="jump-input" class="nav-jump" min="1">
        <button type="button" id="btn-jump">Go</button>
      </div>
    </div>
  </div>
</div>

<script id="posts-data" type="application/json">__POSTS_JSON__</script>
<script id="config-data" type="application/json">__CONFIG_JSON__</script>
<script>
(function () {
  "use strict";

  const POSTS = JSON.parse(document.getElementById("posts-data").textContent);
  const CFG = JSON.parse(document.getElementById("config-data").textContent);
  const CORE_COUNT = CFG.core_count;
  const SKIP_REASONS = CFG.skip_reasons;
  const FACTCHECK_SITES = "(site:verafiles.org OR site:tsek.ph OR site:rappler.com OR site:comelec.gov.ph)";
  const STORAGE_ACTIVE_ANNOTATOR = "tsektxt_labeler_v1_active_annotator";

  function storageKey(annotator) {
    return "tsektxt_labeler_v1_a" + annotator;
  }

  function safeHttpUrl(u) {
    const s = String(u || "").trim();
    return /^https?:\/\/\S+/i.test(s) ? s : "";
  }

  function isValidHttpStart(u) {
    const s = String(u || "").trim();
    return /^https?:\/\/\S+/i.test(s);
  }

  function firstWords(text, n) {
    return String(text || "").trim().split(/\s+/).filter(Boolean).slice(0, n).join(" ");
  }

  function isCore(post) {
    const v = String(post.core || "").trim().toLowerCase();
    return v === "1" || v === "true" || v === "yes";
  }

  function isCounted(rec) {
    if (!rec) return false;
    if (rec.label === "1" || rec.label === "0") {
      return isValidHttpStart(rec.label_source);
    }
    if (rec.label === "skip") {
      return Boolean(String(rec.skip_reason || "").trim());
    }
    return false;
  }

  let activeAnnotator = localStorage.getItem(STORAGE_ACTIVE_ANNOTATOR) === "2" ? "2" : "1";
  let state = loadState(activeAnnotator);

  function defaultState() {
    return { name: "", currentIdx: 0, records: {} };
  }

  function loadState(annotator) {
    try {
      const raw = localStorage.getItem(storageKey(annotator));
      if (!raw) return defaultState();
      const parsed = JSON.parse(raw);
      return {
        name: typeof parsed.name === "string" ? parsed.name : "",
        currentIdx: Number.isInteger(parsed.currentIdx) ? Math.max(0, Math.min(parsed.currentIdx, Math.max(0, POSTS.length - 1))) : 0,
        records: parsed.records && typeof parsed.records === "object" ? parsed.records : {},
      };
    } catch (_) {
      return defaultState();
    }
  }

  function saveState() {
    localStorage.setItem(STORAGE_ACTIVE_ANNOTATOR, activeAnnotator);
    localStorage.setItem(storageKey(activeAnnotator), JSON.stringify(state));
  }

  const el = {
    btnA1: document.getElementById("btn-a1"),
    btnA2: document.getElementById("btn-a2"),
    nameInput: document.getElementById("annotator-name"),
    progress: document.getElementById("progress-display"),
    ioStatus: document.getElementById("io-status"),
    postOrder: document.getElementById("post-order"),
    postTier: document.getElementById("post-tier"),
    postMeta: document.getElementById("post-meta"),
    postStatusBadge: document.getElementById("post-status-badge"),
    postText: document.getElementById("post-text"),
    linkOpenPost: document.getElementById("link-open-post"),
    linkSearchFc: document.getElementById("link-search-fc"),
    linkSearchWeb: document.getElementById("link-search-web"),
    fcBox: document.getElementById("factcheck-box"),
    linkFactcheck: document.getElementById("link-factcheck"),
    btnCredible: document.getElementById("btn-credible"),
    btnNotCredible: document.getElementById("btn-not-credible"),
    btnSkip: document.getElementById("btn-skip"),
    btnClear: document.getElementById("btn-clear"),
    evidenceField: document.getElementById("evidence-field"),
    evidenceUrl: document.getElementById("evidence-url"),
    skipField: document.getElementById("skip-field"),
    skipReason: document.getElementById("skip-reason"),
    notesInput: document.getElementById("notes-input"),
    validationMsg: document.getElementById("validation-msg"),
    btnBack: document.getElementById("btn-back"),
    btnNext: document.getElementById("btn-next"),
    btnNextUnlabeled: document.getElementById("btn-next-unlabeled"),
    jumpInput: document.getElementById("jump-input"),
    btnJump: document.getElementById("btn-jump"),
    btnExport: document.getElementById("btn-export"),
    importFile: document.getElementById("import-file"),
  };

  for (const reason of SKIP_REASONS) {
    const opt = document.createElement("option");
    opt.value = reason;
    opt.textContent = reason;
    el.skipReason.appendChild(opt);
  }
  el.jumpInput.max = String(Math.max(1, POSTS.length));

  function currentPost() {
    return POSTS[state.currentIdx] || null;
  }

  function getRec(postId) {
    return state.records[postId] || { label: "", label_source: "", skip_reason: "", notes: "", labelled_at: "" };
  }

  function updateRec(patch) {
    const post = currentPost();
    if (!post) return;
    const prev = getRec(post.post_id);
    const next = Object.assign({}, prev, patch);
    if (isCounted(next)) {
      next.labelled_at = new Date().toISOString();
    } else if (!next.label) {
      next.labelled_at = "";
    }
    if (!next.label && !next.label_source && !next.skip_reason && !next.notes) {
      delete state.records[post.post_id];
    } else {
      state.records[post.post_id] = next;
    }
    saveState();
    renderDecisionAndProgress();
  }

  function renderProgress() {
    let coreDone = 0;
    let sparesDone = 0;
    for (const p of POSTS) {
      if (isCounted(state.records[p.post_id])) {
        if (isCore(p)) coreDone += 1;
        else sparesDone += 1;
      }
    }
    const spareText = sparesDone > 0 ? " (+" + sparesDone + " spares)" : "";
    el.progress.textContent = "done " + coreDone + " of " + CORE_COUNT + " core" + spareText;
  }

  function renderDecisionAndProgress() {
    renderProgress();
    const post = currentPost();
    if (!post) return;
    const rec = getRec(post.post_id);

    el.btnCredible.classList.toggle("active", rec.label === "1");
    el.btnNotCredible.classList.toggle("active", rec.label === "0");
    el.btnSkip.classList.toggle("active", rec.label === "skip");

    el.evidenceUrl.value = rec.label_source || "";
    el.skipReason.value = rec.skip_reason || "";
    el.notesInput.value = rec.notes || "";

    el.skipField.classList.toggle("hidden", rec.label !== "skip");
    el.evidenceField.classList.toggle("hidden", rec.label === "skip");

    el.validationMsg.className = "status-msg";
    el.validationMsg.textContent = "";

    if (isCounted(rec)) {
      el.postStatusBadge.className = "badge done";
      el.postStatusBadge.textContent = rec.label === "skip" ? "Skipped (" + rec.skip_reason + ")" : "Done (" + rec.label + ")";
      el.validationMsg.className = "status-msg ok";
      el.validationMsg.textContent = "Saved and counted.";
    } else if (rec.label === "1" || rec.label === "0") {
      el.postStatusBadge.className = "badge draft";
      el.postStatusBadge.textContent = "Needs evidence URL";
      el.validationMsg.className = "status-msg err";
      el.validationMsg.textContent = "Enter an evidence URL starting with http before this label counts.";
    } else if (rec.label === "skip") {
      el.postStatusBadge.className = "badge draft";
      el.postStatusBadge.textContent = "Needs skip reason";
      el.validationMsg.className = "status-msg err";
      el.validationMsg.textContent = "Select a skip reason before this skip counts.";
    } else {
      el.postStatusBadge.className = "badge";
      el.postStatusBadge.textContent = "Not labeled";
    }
  }

  function renderAll() {
    el.btnA1.classList.toggle("active", activeAnnotator === "1");
    el.btnA2.classList.toggle("active", activeAnnotator === "2");
    el.nameInput.value = state.name || "";

    const post = currentPost();
    if (!post) {
      el.postOrder.textContent = "No posts loaded";
      el.postText.textContent = "";
      renderProgress();
      return;
    }

    el.postOrder.textContent = "Post #" + post.order + " of " + POSTS.length;
    const coreFlag = isCore(post);
    el.postTier.className = "badge " + (coreFlag ? "core" : "spare");
    el.postTier.textContent = coreFlag ? "Core" : "Spare";
    el.postMeta.textContent = [post.post_id, post.platform, post.post_date].filter(Boolean).join(" · ");
    el.postText.textContent = post.text || "";

    const postUrl = safeHttpUrl(post.url);
    el.linkOpenPost.href = postUrl || "#";
    el.linkOpenPost.classList.toggle("hidden", !postUrl);

    const snippet = firstWords(post.text, 12);
    el.linkSearchFc.href = "https://www.google.com/search?q=" + encodeURIComponent(FACTCHECK_SITES + " " + snippet);
    el.linkSearchWeb.href = "https://www.google.com/search?q=" + encodeURIComponent(snippet);

    const fcUrl = safeHttpUrl(post.factcheck_link);
    if (fcUrl) {
      el.fcBox.classList.remove("hidden");
      el.linkFactcheck.href = fcUrl;
      el.linkFactcheck.textContent = fcUrl;
    } else {
      el.fcBox.classList.add("hidden");
      el.linkFactcheck.href = "#";
      el.linkFactcheck.textContent = "";
    }

    el.btnBack.disabled = state.currentIdx <= 0;
    el.btnNext.disabled = state.currentIdx >= POSTS.length - 1;
    el.jumpInput.value = String(post.order);
    renderDecisionAndProgress();
  }

  function switchAnnotator(num) {
    if (num === activeAnnotator) return;
    activeAnnotator = num;
    state = loadState(activeAnnotator);
    saveState();
    el.ioStatus.textContent = "";
    renderAll();
  }

  function csvCell(v) {
    const s = String(v == null ? "" : v);
    if (/[",\r\n]/.test(s)) {
      return '"' + s.replace(/"/g, '""') + '"';
    }
    return s;
  }

  function exportCsv() {
    const cols = ["post_id", "annotator", "annotator_name", "label", "label_source", "skip_reason", "notes", "labelled_at"];
    const lines = [cols.join(",")];
    let exportedCount = 0;
    for (const p of POSTS) {
      const rec = state.records[p.post_id];
      if (!isCounted(rec)) continue;
      exportedCount += 1;
      const row = [
        p.post_id,
        activeAnnotator,
        state.name || "",
        rec.label,
        rec.label === "skip" ? "" : (rec.label_source || "").trim(),
        rec.label === "skip" ? (rec.skip_reason || "") : "",
        rec.notes || "",
        rec.labelled_at || "",
      ];
      lines.push(row.map(csvCell).join(","));
    }
    const blob = new Blob(["\ufeff" + lines.join("\r\n") + "\r\n"], { type: "text/csv;charset=utf-8;" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = "labels_a" + activeAnnotator + ".csv";
    document.body.appendChild(a);
    a.click();
    document.body.removeChild(a);
    setTimeout(() => URL.revokeObjectURL(url), 1000);
    el.ioStatus.className = "status-msg ok";
    el.ioStatus.textContent = "Exported " + exportedCount + " completed posts to labels_a" + activeAnnotator + ".csv.";
  }

  function parseCsv(text) {
    const clean = String(text || "").replace(/^\ufeff/, "");
    const rows = [];
    let row = [];
    let cell = "";
    let inQuotes = false;
    for (let i = 0; i < clean.length; i++) {
      const ch = clean[i];
      if (inQuotes) {
        if (ch === '"') {
          if (clean[i + 1] === '"') { cell += '"'; i += 1; }
          else { inQuotes = false; }
        } else {
          cell += ch;
        }
      } else {
        if (ch === '"') { inQuotes = true; }
        else if (ch === ",") { row.push(cell); cell = ""; }
        else if (ch === "\r") {
          if (clean[i + 1] === "\n") i += 1;
          row.push(cell); rows.push(row); row = []; cell = "";
        } else if (ch === "\n") {
          row.push(cell); rows.push(row); row = []; cell = "";
        } else {
          cell += ch;
        }
      }
    }
    if (cell.length > 0 || row.length > 0) {
      row.push(cell);
      rows.push(row);
    }
    if (rows.length === 0) return [];
    const header = rows[0].map((h) => h.trim());
    const out = [];
    for (let i = 1; i < rows.length; i++) {
      if (rows[i].length === 1 && rows[i][0] === "") continue;
      const obj = {};
      for (let j = 0; j < header.length; j++) {
        obj[header[j]] = rows[i][j] != null ? rows[i][j] : "";
      }
      out.push(obj);
    }
    return out;
  }

  function handleImport(file) {
    if (!file) return;
    const reader = new FileReader();
    reader.onload = function () {
      try {
        const rows = parseCsv(reader.result);
        if (!rows.length) {
          el.ioStatus.className = "status-msg err";
          el.ioStatus.textContent = "CSV file has no rows.";
          return;
        }
        const fileAnnotators = new Set(rows.map((r) => String(r.annotator || "").trim()).filter(Boolean));
        if (fileAnnotators.size > 1 || (fileAnnotators.size === 1 && !fileAnnotators.has(activeAnnotator))) {
          el.ioStatus.className = "status-msg err";
          el.ioStatus.textContent = "Import blocked: file is for Annotator " + Array.from(fileAnnotators).join(",") + ", but Annotator " + activeAnnotator + " is selected.";
          return;
        }
        const validIds = new Set(POSTS.map((p) => p.post_id));
        let imported = 0;
        for (const r of rows) {
          const pid = String(r.post_id || "").trim();
          if (!pid || !validIds.has(pid)) continue;
          if (r.annotator_name && !state.name) state.name = r.annotator_name;
          const lbl = String(r.label || "").trim().toLowerCase();
          if (lbl !== "0" && lbl !== "1" && lbl !== "skip") continue;
          state.records[pid] = {
            label: lbl,
            label_source: String(r.label_source || "").trim(),
            skip_reason: String(r.skip_reason || "").trim(),
            notes: String(r.notes || ""),
            labelled_at: String(r.labelled_at || "") || new Date().toISOString(),
          };
          imported += 1;
        }
        saveState();
        renderAll();
        el.ioStatus.className = "status-msg ok";
        el.ioStatus.textContent = "Imported " + imported + " rows for Annotator " + activeAnnotator + ".";
      } catch (err) {
        el.ioStatus.className = "status-msg err";
        el.ioStatus.textContent = "Could not import CSV: " + err.message;
      } finally {
        el.importFile.value = "";
      }
    };
    reader.readAsText(file, "utf-8");
  }

  el.btnA1.addEventListener("click", () => switchAnnotator("1"));
  el.btnA2.addEventListener("click", () => switchAnnotator("2"));
  el.nameInput.addEventListener("input", () => {
    state.name = el.nameInput.value;
    saveState();
  });

  el.btnCredible.addEventListener("click", () => {
    updateRec({ label: "1", skip_reason: "" });
    if (!isValidHttpStart(el.evidenceUrl.value)) el.evidenceUrl.focus();
  });
  el.btnNotCredible.addEventListener("click", () => {
    updateRec({ label: "0", skip_reason: "" });
    if (!isValidHttpStart(el.evidenceUrl.value)) el.evidenceUrl.focus();
  });
  el.btnSkip.addEventListener("click", () => {
    updateRec({ label: "skip" });
    if (!el.skipReason.value) el.skipReason.focus();
  });
  el.btnClear.addEventListener("click", () => {
    updateRec({ label: "", label_source: "", skip_reason: "", notes: "", labelled_at: "" });
  });

  el.evidenceUrl.addEventListener("input", () => updateRec({ label_source: el.evidenceUrl.value }));
  el.skipReason.addEventListener("change", () => updateRec({ skip_reason: el.skipReason.value }));
  el.notesInput.addEventListener("input", () => updateRec({ notes: el.notesInput.value }));

  el.btnBack.addEventListener("click", () => {
    if (state.currentIdx > 0) {
      state.currentIdx -= 1;
      saveState();
      renderAll();
    }
  });
  el.btnNext.addEventListener("click", () => {
    if (state.currentIdx < POSTS.length - 1) {
      state.currentIdx += 1;
      saveState();
      renderAll();
    }
  });
  el.btnNextUnlabeled.addEventListener("click", () => {
    for (let step = 1; step <= POSTS.length; step++) {
      const idx = (state.currentIdx + step) % POSTS.length;
      if (!isCounted(state.records[POSTS[idx].post_id])) {
        state.currentIdx = idx;
        saveState();
        renderAll();
        return;
      }
    }
    el.validationMsg.className = "status-msg ok";
    el.validationMsg.textContent = "All posts in this batch are labeled or skipped.";
  });
  function doJump() {
    const num = parseInt(el.jumpInput.value, 10);
    if (!Number.isFinite(num) || num < 1 || num > POSTS.length) return;
    state.currentIdx = num - 1;
    saveState();
    renderAll();
  }
  el.btnJump.addEventListener("click", doJump);
  el.jumpInput.addEventListener("keydown", (e) => { if (e.key === "Enter") doJump(); });

  el.btnExport.addEventListener("click", exportCsv);
  el.importFile.addEventListener("change", (e) => handleImport(e.target.files[0]));

  renderAll();
})();
</script>
</body>
</html>
"""


def escape_json_for_html(obj):
    """Serialize obj to JSON with HTML-significant characters escaped for safe <script> embedding."""
    raw = json.dumps(obj, ensure_ascii=False)
    return (
        raw.replace("&", "\\u0026")
        .replace("<", "\\u003c")
        .replace(">", "\\u003e")
        .replace("\u2028", "\\u2028")
        .replace("\u2029", "\\u2029")
    )


def build_html(batch_rows, core_count=None):
    """Return self-contained HTML string for batch_rows."""
    allowed_fields = ("order", "core", "post_id", "url", "text", "platform", "post_date", "factcheck_link")
    posts = [{k: r.get(k, "") for k in allowed_fields} for r in batch_rows]
    if core_count is None:
        core_count = sum(1 for r in posts if str(r.get("core", "")).strip().lower() in ("1", "true", "yes"))
    cfg = {"core_count": core_count, "skip_reasons": SKIP_REASONS}
    return HTML_TEMPLATE.replace("__POSTS_JSON__", escape_json_for_html(posts)).replace(
        "__CONFIG_JSON__", escape_json_for_html(cfg)
    )


def main():
    ap = argparse.ArgumentParser(description="Build offline labeler.html from batch.csv.")
    ap.add_argument("--batch", default=str(DEFAULT_BATCH), help="Path to batch.csv")
    ap.add_argument("--out", default=str(DEFAULT_OUT), help="Output path for labeler.html")
    ap.add_argument("--core", type=int, default=None, help="Override core post count (default: inferred from batch.csv)")
    args = ap.parse_args()

    with open(args.batch, newline="", encoding="utf-8-sig") as f:
        batch_rows = list(csv.DictReader(f))

    html_doc = build_html(batch_rows, core_count=args.core)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(html_doc, encoding="utf-8")
    print(f"Wrote {out_path} ({len(batch_rows)} posts)")


if __name__ == "__main__":
    main()
