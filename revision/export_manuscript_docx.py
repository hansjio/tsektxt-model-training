"""Export REVISED_MANUSCRIPT_V2.md + outputs/figures_v2/*.png to standalone TsekTxt_Manuscript_V2.docx (IEEE-styled)."""
from __future__ import annotations

import re
from pathlib import Path

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls
from docx.shared import Inches, Pt, RGBColor

TRAIN_ROOT = Path(__file__).resolve().parents[1]
THESIS_ROOT = TRAIN_ROOT.parent / "tsektxt-thesis"
MD_PATH = THESIS_ROOT / "revision" / "REVISED_MANUSCRIPT_V2.md"
FIG_DIR = THESIS_ROOT / "outputs" / "figures_v2"
OUT_DOCX = THESIS_ROOT / "outputs" / "TsekTxt_Manuscript_V2.docx"

INLINE_RE = re.compile(r"(\*\*[^*]+\*\*|\*[^*]+\*|`[^`]+`)")

FIG_INSERTIONS = [
    (("Figure 1", "Fig. 1"), FIG_DIR / "fig1_internal_vs_external_v2.png", "Fig. 1. Internal news vs. Taglish-245 accuracy, macro-F1, and credible recall."),
    (("Figure 2", "Fig. 2"), FIG_DIR / "fig2_ablation_robustness_v2.png", "Fig. 2. Multi-seed stability, sequence-length (256), and boilerplate-stripping ablations."),
    (("Figure 3", "Fig. 3"), FIG_DIR / "fig3_confusion_matrices_taglish245_v2.png", "Fig. 3. Confusion matrices on the Taglish-245 external cohort."),
    (("Figure 4", "Fig. 4"), FIG_DIR / "fig4_calibration_reliability_v2.png", "Fig. 4. Internal news vs. external Taglish-245 reliability diagrams under validation temperature scaling."),
    (("Figure 5", "Fig. 5"), FIG_DIR / "fig5_ig_faithfulness_and_entities_v2.png", "Fig. 5. Phrase IG masking faithfulness, entity attribution share, and cross-model overlap."),
    (("Figure 6", "Fig. 6"), FIG_DIR / "fig6_diagnostics_v2.png", "Fig. 6. Behavioral stress diagnostics (length bins and political-name swaps)."),
    (("Figure 7", "Fig. 7"), FIG_DIR / "fig7_v3_counterfactual_probe.png", "Fig. 7. Revision v3 follow-up counterfactual negation and short-window cropping probe."),
]


def _add_inline_runs(p, text: str) -> None:
    pos = 0
    for m in INLINE_RE.finditer(text):
        if m.start() > pos:
            p.add_run(text[pos : m.start()].replace("`", ""))
        tok = m.group(0)
        if tok.startswith("**") and tok.endswith("**"):
            r = p.add_run(tok[2:-2].replace("`", ""))
            r.bold = True
        elif tok.startswith("*") and tok.endswith("*"):
            r = p.add_run(tok[1:-1].replace("`", ""))
            r.italic = True
        elif tok.startswith("`") and tok.endswith("`"):
            r = p.add_run(tok[1:-1])
            r.font.name = "Consolas"
            r.font.size = Pt(9.0)
        pos = m.end()
    if pos < len(text):
        p.add_run(text[pos:].replace("`", ""))


def _shade_cell(cell, hex_fill: str) -> None:
    shading = parse_xml(f'<w:shd {nsdecls("w")} w:fill="{hex_fill}"/>')
    cell._tc.get_or_add_tcPr().append(shading)


def _set_cell_margins(cell, top: int = 60, bottom: int = 60, left: int = 100, right: int = 100) -> None:
    tc_mar = parse_xml(
        f'<w:tcMar {nsdecls("w")}>'
        f'<w:top w:w="{top}" w:type="dxa"/>'
        f'<w:bottom w:w="{bottom}" w:type="dxa"/>'
        f'<w:left w:w="{left}" w:type="dxa"/>'
        f'<w:right w:w="{right}" w:type="dxa"/>'
        f'</w:tcMar>'
    )
    cell._tc.get_or_add_tcPr().append(tc_mar)


def _add_table(doc: Document, rows: list[list[str]]) -> None:
    if len(rows) < 2:
        return
    headers = rows[0]
    body = [r for r in rows[1:] if not all(re.fullmatch(r":?-+:?", c.strip()) for c in r)]
    tbl = doc.add_table(rows=1, cols=len(headers))
    tbl.style = "Table Grid"
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    tbl.rows[0]._tr.get_or_add_trPr().append(OxmlElement("w:tblHeader"))
    tbl.rows[0]._tr.get_or_add_trPr().append(OxmlElement("w:cantSplit"))
    for j, h in enumerate(headers):
        cell = tbl.rows[0].cells[j]
        _shade_cell(cell, "EEF2F6")
        _set_cell_margins(cell)
        p = cell.paragraphs[0]
        p.paragraph_format.space_before = Pt(2)
        p.paragraph_format.space_after = Pt(2)
        _add_inline_runs(p, h.strip())
        for r in p.runs:
            r.bold = True
            r.font.size = Pt(8.0)
    for rdata in body:
        row = tbl.add_row()
        row._tr.get_or_add_trPr().append(OxmlElement("w:cantSplit"))
        for j, val in enumerate(rdata):
            if j >= len(row.cells):
                break
            _set_cell_margins(row.cells[j])
            p = row.cells[j].paragraphs[0]
            p.paragraph_format.space_before = Pt(1.5)
            p.paragraph_format.space_after = Pt(1.5)
            _add_inline_runs(p, val.strip())
            for r in p.runs:
                r.font.size = Pt(8.0)
    doc.add_paragraph("")


def _insert_figure(doc: Document, fpath: Path, fcap: str) -> None:
    gp = doc.add_paragraph()
    gp.alignment = WD_ALIGN_PARAGRAPH.CENTER
    gp.paragraph_format.keep_with_next = True
    gp.paragraph_format.space_before = Pt(6)
    gp.add_run().add_picture(str(fpath), width=Inches(6.2))
    cp = doc.add_paragraph()
    cp.alignment = WD_ALIGN_PARAGRAPH.CENTER
    cp.paragraph_format.space_after = Pt(8)
    r = cp.add_run(fcap)
    r.italic = True
    r.font.size = Pt(9.0)


def main() -> None:
    doc = Document()
    for section in doc.sections:
        section.top_margin = Inches(0.85)
        section.bottom_margin = Inches(0.85)
        section.left_margin = Inches(0.85)
        section.right_margin = Inches(0.85)

    normal = doc.styles["Normal"]
    normal.font.name = "Times New Roman"
    normal.font.size = Pt(10.5)
    normal.paragraph_format.line_spacing = 1.15
    normal.paragraph_format.space_after = Pt(5)

    lines = MD_PATH.read_text(encoding="utf-8").splitlines()
    inserted_figs: set[str] = set()
    in_references = False
    i = 0
    while i < len(lines):
        line = lines[i]
        stripped = line.strip()
        if not stripped or stripped == "---":
            i += 1
            continue
        if stripped.startswith("|") and stripped.endswith("|"):
            tbl_rows = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                cells = [c.strip() for c in lines[i].strip().strip("|").split("|")]
                tbl_rows.append(cells)
                i += 1
            _add_table(doc, tbl_rows)
            continue
        if stripped.startswith("# "):
            h = doc.add_heading("", level=0)
            h.alignment = WD_ALIGN_PARAGRAPH.CENTER
            _add_inline_runs(h, stripped[2:].strip().replace("`", ""))
        elif stripped.startswith("*[") and stripped.endswith("]*"):
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.space_after = Pt(10)
            _add_inline_runs(p, stripped)
            for r in p.runs:
                r.font.size = Pt(9.5)
                r.font.color.rgb = RGBColor(0x47, 0x55, 0x69)
        elif stripped.startswith("## "):
            title_txt = stripped[3:].strip().replace("`", "")
            in_references = title_txt.lower() == "references"
            h = doc.add_heading("", level=1)
            h.paragraph_format.keep_with_next = True
            _add_inline_runs(h, title_txt)
        elif stripped.startswith("### "):
            h = doc.add_heading("", level=2)
            h.paragraph_format.keep_with_next = True
            _add_inline_runs(h, stripped[4:].strip().replace("`", ""))
        elif stripped.startswith("**TABLE "):
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.keep_with_next = True
            p.paragraph_format.space_before = Pt(6)
            p.paragraph_format.space_after = Pt(2)
            _add_inline_runs(p, stripped)
            if i + 1 < len(lines) and lines[i + 1].strip().startswith("**") and not lines[i + 1].strip().startswith("|"):
                i += 1
                p2 = doc.add_paragraph()
                p2.alignment = WD_ALIGN_PARAGRAPH.CENTER
                p2.paragraph_format.keep_with_next = True
                p2.paragraph_format.space_after = Pt(4)
                _add_inline_runs(p2, lines[i].strip())
                for r in p2.runs:
                    r.font.size = Pt(9.5)
            for r in p.runs:
                r.font.size = Pt(9.5)
        elif stripped.startswith("> "):
            p = doc.add_paragraph()
            p.paragraph_format.left_indent = Inches(0.25)
            _add_inline_runs(p, stripped[2:].strip())
            for r in p.runs:
                r.font.size = Pt(9.5)
                r.font.color.rgb = RGBColor(0x47, 0x55, 0x69)
        elif re.match(r"^(?:-|\d+\.)\s+", stripped):
            is_num = bool(re.match(r"^\d+\.\s+", stripped))
            body = re.sub(r"^(?:-|\d+\.)\s+", "", stripped)
            p = doc.add_paragraph(style="List Number" if is_num else "List Bullet")
            _add_inline_runs(p, body)
        elif in_references and re.match(r"^\[\d+\]\s+", stripped):
            p = doc.add_paragraph()
            p.paragraph_format.left_indent = Inches(0.32)
            p.paragraph_format.first_line_indent = Inches(-0.32)
            p.paragraph_format.space_after = Pt(3)
            _add_inline_runs(p, stripped)
            for r in p.runs:
                r.font.size = Pt(9.0)
        else:
            p = doc.add_paragraph()
            _add_inline_runs(p, stripped)

        # Insert referenced figure right after its section paragraph if present
        for fkeys, fpath, fcap in FIG_INSERTIONS:
            key_id = fkeys[0]
            if key_id not in inserted_figs and any(fk in stripped for fk in fkeys) and fpath.exists():
                inserted_figs.add(key_id)
                _insert_figure(doc, fpath, fcap)
        i += 1

    # Append any remaining figures cleanly if not triggered inline
    for fkeys, fpath, fcap in FIG_INSERTIONS:
        key_id = fkeys[0]
        if key_id not in inserted_figs and fpath.exists():
            inserted_figs.add(key_id)
            _insert_figure(doc, fpath, fcap)

    OUT_DOCX.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(OUT_DOCX))
    print(f"Wrote {OUT_DOCX} ({OUT_DOCX.stat().st_size} bytes, figs={len(inserted_figs)}/{len(FIG_INSERTIONS)})")


if __name__ == "__main__":
    main()
