"""Build PAPER_READY.docx from PAPER_READY.md with Word headings, real tables, and embedded PNG figures."""

from __future__ import annotations

import re
from pathlib import Path

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Inches, Pt, RGBColor

REPO_ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
INPUT_MD = HERE / "PAPER_READY.md"
OUTPUT_DOCX = HERE / "PAPER_READY.docx"

FIGURE_MAP: dict[str, Path] = {
    "Fig. 12.": REPO_ROOT / "results" / "taglish" / "figures" / "fig_f_length_distribution.png",
    "Fig. 13.": REPO_ROOT / "data_report" / "figures" / "fig_collection_routes.png",
    "Fig. 14.": REPO_ROOT / "results" / "taglish" / "figures" / "fig_g_taglish_metrics.png",
    "Fig. 15.": REPO_ROOT / "results" / "taglish" / "figures" / "fig_b_confusion_matrices.png",
    "Fig. 16.": REPO_ROOT / "results" / "faithfulness" / "fig_category_enrichment.png",
    "Fig. 17.": REPO_ROOT / "results" / "taglish" / "scorecard" / "scorecard_figure.png",
    "Fig. 18.": REPO_ROOT / "results" / "taglish" / "predictors" / "fig_M1_content.png",
    "Fig. 19.": REPO_ROOT / "results" / "taglish" / "predictors" / "fig_M3_content_source.png",
}

SEPARATOR_RE = re.compile(r"^\|\s*:?-{3,}:?\s*(?:\|\s*:?-{3,}:?\s*)+\|?$")
TABLE_TITLE_RE = re.compile(r"^TABLE\s+[IVXLC]+$")
FIG_CAPTION_RE = re.compile(r"^(Fig\.\s+\d+\.)\s*(.*)$")


def parse_table_row(line: str) -> list[str]:
    stripped = line.strip()
    if stripped.startswith("|"):
        stripped = stripped[1:]
    if stripped.endswith("|"):
        stripped = stripped[:-1]
    return [cell.strip() for cell in stripped.split("|")]


def add_table_block(doc: Document, rows: list[list[str]]) -> None:
    if not rows:
        return
    ncols = max(len(r) for r in rows)
    table = doc.add_table(rows=len(rows), cols=ncols)
    table.style = "Table Grid"
    for r_idx, row in enumerate(rows):
        for c_idx in range(ncols):
            cell_text = row[c_idx] if c_idx < len(row) else ""
            cell = table.cell(r_idx, c_idx)
            cell.text = ""
            p = cell.paragraphs[0]
            p.paragraph_format.space_before = Pt(2)
            p.paragraph_format.space_after = Pt(2)
            run = p.add_run(cell_text)
            run.font.size = Pt(8.5)
            if r_idx == 0:
                run.bold = True


def build_docx(md_path: Path = INPUT_MD, docx_path: Path = OUTPUT_DOCX) -> tuple[Document, dict[str, int]]:
    for fig_key, fig_path in FIGURE_MAP.items():
        if not fig_path.exists():
            raise FileNotFoundError(f"Missing figure PNG for {fig_key}: {fig_path}")

    doc = Document()
    normal_style = doc.styles["Normal"]
    normal_style.font.name = "Calibri"
    normal_style.font.size = Pt(11)

    lines = md_path.read_text(encoding="utf-8").splitlines()
    i = 0
    n = len(lines)
    stats = {"headings": 0, "tables": 0, "figures": 0, "where_blocks": 0}

    while i < n:
        line = lines[i].rstrip()
        stripped = line.strip()

        if not stripped:
            i += 1
            continue

        if stripped == "---":
            i += 1
            continue

        # Headings
        if stripped.startswith("# "):
            doc.add_heading(stripped[2:].strip(), level=0)
            stats["headings"] += 1
            i += 1
            continue
        if stripped.startswith("## "):
            doc.add_heading(stripped[3:].strip(), level=1)
            stats["headings"] += 1
            i += 1
            continue
        if stripped.startswith("### "):
            doc.add_heading(stripped[4:].strip(), level=2)
            stats["headings"] += 1
            i += 1
            continue
        if stripped.startswith("#### "):
            doc.add_heading(stripped[5:].strip(), level=3)
            stats["headings"] += 1
            i += 1
            continue

        # WHERE instruction line
        if stripped.startswith("WHERE:"):
            p = doc.add_paragraph()
            p.paragraph_format.space_before = Pt(8)
            p.paragraph_format.space_after = Pt(4)
            r1 = p.add_run("WHERE: ")
            r1.bold = True
            r1.font.size = Pt(10)
            r1.font.color.rgb = RGBColor(0x1F, 0x4E, 0x79)
            r2 = p.add_run(stripped[len("WHERE:"):].strip())
            r2.italic = True
            r2.font.size = Pt(10)
            r2.font.color.rgb = RGBColor(0x1F, 0x4E, 0x79)
            stats["where_blocks"] += 1
            i += 1
            continue

        # [IMAGE] followed by blank lines and Fig. N. caption
        if stripped == "[IMAGE]":
            j = i + 1
            while j < n and not lines[j].strip():
                j += 1
            if j < n:
                cap_match = FIG_CAPTION_RE.match(lines[j].strip())
                if cap_match:
                    fig_key = cap_match.group(1)
                    img_path = FIGURE_MAP.get(fig_key)
                    if img_path is None:
                        raise KeyError(f"No PNG mapped for figure caption: {fig_key}")
                    pic_p = doc.add_paragraph()
                    pic_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
                    pic_p.paragraph_format.space_before = Pt(6)
                    pic_p.paragraph_format.space_after = Pt(2)
                    pic_p.add_run().add_picture(str(img_path), width=Inches(6.2))

                    cap_p = doc.add_paragraph()
                    cap_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
                    cap_p.paragraph_format.space_after = Pt(8)
                    r_fig = cap_p.add_run(f"{fig_key} ")
                    r_fig.bold = True
                    r_fig.font.size = Pt(10)
                    r_txt = cap_p.add_run(cap_match.group(2))
                    r_txt.font.size = Pt(10)
                    stats["figures"] += 1
                    i = j + 1
                    continue
            doc.add_paragraph(stripped)
            i += 1
            continue

        # Markdown table block
        if stripped.startswith("|") and stripped.endswith("|"):
            table_rows: list[list[str]] = []
            while i < n and lines[i].strip().startswith("|"):
                row_str = lines[i].strip()
                if not SEPARATOR_RE.match(row_str):
                    table_rows.append(parse_table_row(row_str))
                i += 1
            add_table_block(doc, table_rows)
            stats["tables"] += 1
            continue

        # TABLE XV..XXI label
        if TABLE_TITLE_RE.match(stripped):
            p = doc.add_paragraph()
            p.paragraph_format.space_before = Pt(8)
            p.paragraph_format.space_after = Pt(2)
            r = p.add_run(stripped)
            r.bold = True
            r.font.size = Pt(10.5)
            i += 1
            continue

        # Bullet list
        if stripped.startswith("- "):
            p = doc.add_paragraph(stripped[2:].strip(), style="List Bullet")
            p.paragraph_format.space_after = Pt(3)
            i += 1
            continue

        # Note. line
        if stripped.startswith("Note. "):
            p = doc.add_paragraph()
            p.paragraph_format.space_before = Pt(2)
            p.paragraph_format.space_after = Pt(6)
            r1 = p.add_run("Note. ")
            r1.italic = True
            r1.font.size = Pt(9.5)
            r2 = p.add_run(stripped[len("Note. "):])
            r2.font.size = Pt(9.5)
            i += 1
            continue

        # [IG TOP-WORD BLOCK] marker
        if stripped == "[IG TOP-WORD BLOCK]":
            p = doc.add_paragraph()
            r = p.add_run(stripped)
            r.bold = True
            i += 1
            continue

        # Regular paragraph
        p = doc.add_paragraph(stripped)
        p.paragraph_format.space_after = Pt(6)
        i += 1

    doc.save(str(docx_path))
    return doc, stats


def main() -> int:
    _, stats = build_docx()
    reopened = Document(str(OUTPUT_DOCX))
    print(f"Built {OUTPUT_DOCX}")
    print(f"Stats during build: {stats}")
    print(
        f"Verified reopening with python-docx: "
        f"paragraphs={len(reopened.paragraphs)}, "
        f"tables={len(reopened.tables)}, "
        f"inline_shapes={len(reopened.inline_shapes)}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
