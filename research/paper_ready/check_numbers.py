"""Check every number in PAPER_READY.md against T16_paper_text.md and Table G source files."""

from __future__ import annotations

import json
import re
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
PAPER_READY_PATH = Path(__file__).resolve().parent / "PAPER_READY.md"
T16_PATH = REPO_ROOT / "research" / "T16_paper_text.md"

NUM_RE = re.compile(r"[+-]?\d+(?:,\d{3})*(?:\.\d+)?")

MODEL_NAMES = ("roberta-tagalog", "mbert", "xlmr", "baseline-tfidf")


def extract_table_g_files(t16_text: str) -> list[Path]:
    """Extract file paths named in Table G (Table 14) of T16_paper_text.md."""
    start = t16_text.find("## (G) Number Sources Table")
    end = t16_text.find("## References", start)
    section = t16_text[start:end] if start != -1 and end != -1 else t16_text
    raw_paths = re.findall(r"`([^`]+?\.(?:json|md))`", section)
    resolved: list[Path] = []
    for raw in raw_paths:
        if "<model>" in raw:
            for model in MODEL_NAMES:
                candidate = REPO_ROOT / raw.replace("<model>", model)
                if candidate.exists():
                    resolved.append(candidate)
        else:
            candidate = REPO_ROOT / raw
            if candidate.exists():
                resolved.append(candidate)
    # Include lead verification source files explicitly named in Table G
    for extra in (
        REPO_ROOT / ".tmp" / "TASK.md",
        REPO_ROOT / "research" / "T04_paper_draft.md",
    ):
        if extra.exists():
            resolved.append(extra)
    # Deduplicate preserving order
    seen: set[Path] = set()
    unique: list[Path] = []
    for p in resolved:
        if p not in seen:
            seen.add(p)
            unique.append(p)
    return unique


def collect_known_tokens(paths: list[Path], t16_text: str) -> tuple[set[str], set[float]]:
    """Collect normalized numeric string tokens and float values from T16 and Table G files."""
    str_tokens: set[str] = set()
    float_vals: set[float] = set()

    def ingest_text(text: str) -> None:
        for tok in NUM_RE.findall(text):
            norm = tok.lstrip("+").replace(",", "")
            str_tokens.add(norm)
            try:
                float_vals.add(float(norm))
            except ValueError:
                pass

    def ingest_json(obj: object) -> None:
        if isinstance(obj, bool):
            return
        if isinstance(obj, (int, float)):
            str_tokens.add(str(obj))
            float_vals.add(float(obj))
        elif isinstance(obj, str):
            ingest_text(obj)
        elif isinstance(obj, list):
            for item in obj:
                ingest_json(item)
        elif isinstance(obj, dict):
            for val in obj.values():
                ingest_json(val)

    ingest_text(t16_text)
    for path in paths:
        content = path.read_text(encoding="utf-8", errors="replace")
        if path.suffix.lower() == ".json":
            try:
                ingest_json(json.loads(content))
            except json.JSONDecodeError:
                ingest_text(content)
        else:
            ingest_text(content)

    return str_tokens, float_vals


def main() -> int:
    t16_text = T16_PATH.read_text(encoding="utf-8")
    paper_text = PAPER_READY_PATH.read_text(encoding="utf-8")
    table_g_files = extract_table_g_files(t16_text)
    known_strs, known_floats = collect_known_tokens(table_g_files, t16_text)

    hits: list[tuple[int, str, str]] = []
    for lineno, line in enumerate(paper_text.splitlines(), start=1):
        for match in NUM_RE.finditer(line):
            raw_tok = match.group(0)
            norm = raw_tok.lstrip("+").replace(",", "")
            if norm in known_strs:
                continue
            try:
                val = float(norm)
                if val in known_floats:
                    continue
            except ValueError:
                pass
            start = max(0, match.start() - 35)
            end = min(len(line), match.end() + 35)
            context = line[start:end].strip()
            hits.append((lineno, raw_tok, context))

    print(f"Checked against T16 + {len(table_g_files)} Table G files.")
    print(f"Total unmatched number hits: {len(hits)}")
    for lineno, tok, context in hits:
        print(f"  L{lineno}: {tok!r}  | ...{context}...")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
