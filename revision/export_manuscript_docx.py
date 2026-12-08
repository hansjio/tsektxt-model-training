"""Export REVISED_MANUSCRIPT_V2.md + outputs/figures_v2/*.png to Adamson IEEE two-column TsekTxt_Manuscript_V2.docx."""
from __future__ import annotations

import re
from pathlib import Path

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Inches, Pt

TRAIN_ROOT = Path(__file__).resolve().parents[1]
THESIS_ROOT = TRAIN_ROOT.parent / "tsektxt-thesis"
MD_PATH = THESIS_ROOT / "revision" / "REVISED_MANUSCRIPT_V2.md"
FIG_DIR = THESIS_ROOT / "outputs" / "figures_v2"
OUT_DOCX = THESIS_ROOT / "outputs" / "TsekTxt_Manuscript_V2.docx"

INLINE_RE = re.compile(r"(\*\*[^*]+\*\*|\*[^*]+\*|`[^`]+`)")

AUTHORS_ROW1 = [
    ("Clark Amba", "Computer Science Department", "Adamson University", "Manila, Philippines", "clarkamba76@gmail.com"),
    ("Hans Jio Arca", "Computer Science Department", "Adamson University", "Manila, Philippines", "hansj.arca@gmail.com"),
    ("Samantha Nicole Fernandez", "Computer Science Department", "Adamson University", "Manila, Philippines", "fernandez.samanthanicolet@gmail.com"),
]
AUTHORS_ROW2 = [
    ("Christian Dysar Nuñezca", "Computer Science Department", "Adamson University", "Manila, Philippines", "dysarn@gmail.com"),
    ("Edward D. Bustillos", "Computer Science Department", "Adamson University", "Manila, Philippines", "edward.bustillos@adamson.edu.ph"),
]

FIG_INSERTIONS = [
    (("Fig. 1",), FIG_DIR / "fig1_internal_vs_external_v2.png", "Fig. 1. Internal news vs. Taglish-245 accuracy, macro-F1, and credible recall."),
    (("Fig. 2",), FIG_DIR / "fig2_ablation_robustness_v2.png", "Fig. 2. Multi-seed stability, 256-token window, and boilerplate-stripping ablations."),
    (("Fig. 3",), FIG_DIR / "fig3_confusion_matrices_taglish245_v2.png", "Fig. 3. Confusion matrices on the Taglish-245 external cohort."),
    (("Fig. 4",), FIG_DIR / "fig4_calibration_reliability_v2.png", "Fig. 4. Internal news vs. external Taglish-245 reliability diagrams under validation temperature scaling."),
    (("Fig. 5",), FIG_DIR / "fig5_ig_faithfulness_and_entities_v2.png", "Fig. 5. Phrase IG masking faithfulness, entity attribution share, and cross-model overlap."),
    (("Fig. 6",), FIG_DIR / "fig6_diagnostics_v2.png", "Fig. 6. Behavioral stress diagnostics (length bins and political-name swaps)."),
    (("Fig. 7",), FIG_DIR / "fig7_v3_counterfactual_probe.png", "Fig. 7. Follow-up counterfactual negation and short-window cropping probe (V3 vs. V2)."),
]


def _configure_section(section, ncols: int) -> None:
    section.page_width = Inches(8.5)
    section.page_height = Inches(11.0)
    section.top_margin = Inches(0.75)
    section.bottom_margin = Inches(0.75)
    section.left_margin = Inches(0.7)
    section.right_margin = Inches(0.7)
    sectPr = section._sectPr
    cols = sectPr.find(qn("w:cols"))
    if cols is None:
        cols = OxmlElement("w:cols")
        sectPr.append(cols)
    cols.set(qn("w:num"), str(ncols))
    cols.set(qn("w:space"), "360" if ncols > 1 else "0")


def _switch_columns(doc: Document, ncols: int):
    sec = doc.add_section(WD_SECTION.CONTINUOUS)
    _configure_section(sec, ncols)
    sec.footer.is_linked_to_previous = True
    return sec


def _add_page_number_footer(section) -> None:
    footer = section.footer
    p = footer.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(0)
    run = p.add_run()
    run.font.name = "Times New Roman"
    run.font.size = Pt(9.5)
    fldChar1 = parse_xml(r'<w:fldChar %s w:fldCharType="begin"/>' % nsdecls("w"))
    instrText = parse_xml(r'<w:instrText %s xml:space="preserve"> PAGE </w:instrText>' % nsdecls("w"))
    fldChar2 = parse_xml(r'<w:fldChar %s w:fldCharType="separate"/>' % nsdecls("w"))
    fldChar3 = parse_xml(r'<w:fldChar %s w:fldCharType="end"/>' % nsdecls("w"))
    run._r.append(fldChar1)
    run._r.append(instrText)
    run._r.append(fldChar2)
    run._r.append(fldChar3)


def _add_inline_runs(p, text: str, base_italic: bool = False, base_bold: bool = False, font_size: float | None = None) -> None:
    pos = 0
    for m in INLINE_RE.finditer(text):
        if m.start() > pos:
            r = p.add_run(text[pos : m.start()].replace("`", ""))
            r.italic = base_italic
            r.bold = base_bold
            if font_size:
                r.font.size = Pt(font_size)
        tok = m.group(0)
        if tok.startswith("**") and tok.endswith("**"):
            r = p.add_run(tok[2:-2].replace("`", ""))
            r.bold = True
            r.italic = base_italic
        elif tok.startswith("*") and tok.endswith("*"):
            r = p.add_run(tok[1:-1].replace("`", ""))
            r.italic = True
            r.bold = base_bold
        elif tok.startswith("`") and tok.endswith("`"):
            r = p.add_run(tok[1:-1])
            r.italic = base_italic
            r.bold = base_bold
        else:
            r = p.add_run(tok)
        if font_size:
            r.font.size = Pt(font_size)
        pos = m.end()
    if pos < len(text):
        r = p.add_run(text[pos:].replace("`", ""))
        r.italic = base_italic
        r.bold = base_bold
        if font_size:
            r.font.size = Pt(font_size)


def _remove_table_borders(tbl) -> None:
    tblPr = tbl._tbl.tblPr
    borders = parse_xml(
        f'<w:tblBorders {nsdecls("w")}>'
        '<w:top w:val="none"/><w:left w:val="none"/><w:bottom w:val="none"/>'
        '<w:right w:val="none"/><w:insideH w:val="none"/><w:insideV w:val="none"/>'
        "</w:tblBorders>"
    )
    tblPr.append(borders)


def _set_cell_margins(cell, top: int = 45, bottom: int = 45, left: int = 75, right: int = 75) -> None:
    tc_mar = parse_xml(
        f'<w:tcMar {nsdecls("w")}>'
        f'<w:top w:w="{top}" w:type="dxa"/>'
        f'<w:bottom w:w="{bottom}" w:type="dxa"/>'
        f'<w:left w:w="{left}" w:type="dxa"/>'
        f'<w:right w:w="{right}" w:type="dxa"/>'
        "</w:tcMar>"
    )
    cell._tc.get_or_add_tcPr().append(tc_mar)


def _add_author_block(doc: Document) -> None:
    # 6-column borderless grid centers Row 1 (3 authors x 2 cols) and Row 2 (2 authors at cols 1..2, 3..4)
    tbl = doc.add_table(rows=2, cols=6)
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    _remove_table_borders(tbl)

    def _fill_author(cell, info: tuple[str, str, str, str, str]) -> None:
        name, dept, univ, city, email = info
        _set_cell_margins(cell, top=40, bottom=60, left=40, right=40)
        p = cell.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.space_after = Pt(1)
        p.paragraph_format.line_spacing = 1.05
        p.paragraph_format.first_line_indent = Inches(0)
        r = p.add_run(name)
        r.font.size = Pt(10.0)
        for line, italic in ((dept, True), (univ, False), (city, False), (email, False)):
            pl = cell.add_paragraph()
            pl.alignment = WD_ALIGN_PARAGRAPH.CENTER
            pl.paragraph_format.space_before = Pt(0)
            pl.paragraph_format.space_after = Pt(1)
            pl.paragraph_format.line_spacing = 1.05
            pl.paragraph_format.first_line_indent = Inches(0)
            rl = pl.add_run(line)
            rl.italic = italic
            rl.font.size = Pt(9.0)

    for idx, info in enumerate(AUTHORS_ROW1):
        c = tbl.cell(0, idx * 2).merge(tbl.cell(0, idx * 2 + 1))
        _fill_author(c, info)
    for idx, info in enumerate(AUTHORS_ROW2):
        start_col = 1 + idx * 2
        c = tbl.cell(1, start_col).merge(tbl.cell(1, start_col + 1))
        _fill_author(c, info)

    sp = doc.add_paragraph()
    sp.paragraph_format.space_before = Pt(0)
    sp.paragraph_format.space_after = Pt(4)


def _add_ieee_table(doc: Document, rows: list[list[str]]) -> None:
    if len(rows) < 2:
        return
    headers = rows[0]
    body = [r for r in rows[1:] if not all(re.fullmatch(r":?-+:?", c.strip()) for c in r)]
    font_sz = 7.0 if len(headers) >= 5 else 7.5
    pad_lr = 45 if len(headers) >= 5 else 60
    tbl = doc.add_table(rows=1, cols=len(headers))
    tbl.style = "Table Grid"
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    tbl.rows[0]._tr.get_or_add_trPr().append(OxmlElement("w:tblHeader"))
    tbl.rows[0]._tr.get_or_add_trPr().append(OxmlElement("w:cantSplit"))
    for j, h in enumerate(headers):
        cell = tbl.rows[0].cells[j]
        _set_cell_margins(cell, top=35, bottom=35, left=pad_lr, right=pad_lr)
        p = cell.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER if j > 0 else WD_ALIGN_PARAGRAPH.LEFT
        p.paragraph_format.space_before = Pt(1)
        p.paragraph_format.space_after = Pt(1)
        p.paragraph_format.line_spacing = 1.02
        p.paragraph_format.first_line_indent = Inches(0)
        _add_inline_runs(p, h.strip(), base_bold=True, font_size=font_sz)
    for rdata in body:
        row = tbl.add_row()
        row._tr.get_or_add_trPr().append(OxmlElement("w:cantSplit"))
        for j, val in enumerate(rdata):
            if j >= len(row.cells):
                break
            _set_cell_margins(row.cells[j], top=30, bottom=30, left=pad_lr, right=pad_lr)
            p = row.cells[j].paragraphs[0]
            p.paragraph_format.space_before = Pt(1)
            p.paragraph_format.space_after = Pt(1)
            p.paragraph_format.line_spacing = 1.02
            p.paragraph_format.first_line_indent = Inches(0)
            _add_inline_runs(p, val.strip(), font_size=font_sz)
    sp = doc.add_paragraph()
    sp.paragraph_format.space_before = Pt(0)
    sp.paragraph_format.space_after = Pt(3)


def _insert_figure(doc: Document, fpath: Path, fcap: str) -> None:
    gp = doc.add_paragraph()
    gp.alignment = WD_ALIGN_PARAGRAPH.CENTER
    gp.paragraph_format.keep_with_next = True
    gp.paragraph_format.space_before = Pt(4)
    gp.paragraph_format.space_after = Pt(2)
    gp.paragraph_format.first_line_indent = Inches(0)
    gp.add_run().add_picture(str(fpath), width=Inches(3.28))

    cp = doc.add_paragraph()
    cp.alignment = WD_ALIGN_PARAGRAPH.CENTER
    cp.paragraph_format.space_before = Pt(0)
    cp.paragraph_format.space_after = Pt(5)
    cp.paragraph_format.line_spacing = 1.04
    cp.paragraph_format.first_line_indent = Inches(0)
    r = cp.add_run(fcap)
    r.font.size = Pt(8.0)


def main() -> None:
    doc = Document()
    _configure_section(doc.sections[0], ncols=1)
    _add_page_number_footer(doc.sections[0])

    normal = doc.styles["Normal"]
    normal.font.name = "Times New Roman"
    normal.font.size = Pt(10.0)
    normal.paragraph_format.line_spacing = 1.10
    normal.paragraph_format.space_before = Pt(0)
    normal.paragraph_format.space_after = Pt(3)

    lines = MD_PATH.read_text(encoding="utf-8").splitlines()
    inserted_figs: set[str] = set()
    in_references = False
    two_col_started = False
    pending_table_caption: list[str] = []

    i = 0
    while i < len(lines):
        stripped = lines[i].strip()
        if not stripped or stripped == "---":
            i += 1
            continue

        if stripped.startswith("# "):
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.space_before = Pt(0)
            p.paragraph_format.space_after = Pt(10)
            p.paragraph_format.line_spacing = 1.12
            p.paragraph_format.first_line_indent = Inches(0)
            _add_inline_runs(p, stripped[2:].strip(), font_size=20.0)
            _add_author_block(doc)
            _switch_columns(doc, 2)
            two_col_started = True
            i += 1
            continue

        if stripped.startswith("> **AUTHORS:**"):
            # Rendered structurally above via _add_author_block
            i += 1
            continue

        if not two_col_started:
            _switch_columns(doc, 2)
            two_col_started = True

        # Hold **TABLE X** + title so wide tables can switch cleanly to 1-col band BEFORE printing their title
        if stripped.startswith("**TABLE "):
            pending_table_caption = [stripped]
            if i + 1 < len(lines) and lines[i + 1].strip().startswith("**") and not lines[i + 1].strip().startswith("|"):
                i += 1
                pending_table_caption.append(lines[i].strip())
            i += 1
            continue

        if stripped.startswith("|") and stripped.endswith("|"):
            tbl_rows = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                cells = [c.strip() for c in lines[i].strip().strip("|").split("|")]
                tbl_rows.append(cells)
                i += 1
            for cap_line in pending_table_caption:
                cp = doc.add_paragraph()
                cp.alignment = WD_ALIGN_PARAGRAPH.CENTER
                cp.paragraph_format.keep_with_next = True
                cp.paragraph_format.space_before = Pt(4 if cap_line.startswith("**TABLE ") else 0)
                cp.paragraph_format.space_after = Pt(2)
                cp.paragraph_format.line_spacing = 1.05
                cp.paragraph_format.first_line_indent = Inches(0)
                _add_inline_runs(cp, cap_line.replace("**", ""), font_size=8.0)
            pending_table_caption = []
            _add_ieee_table(doc, tbl_rows)
            continue

        # Flush orphan caption if any
        for cap_line in pending_table_caption:
            cp = doc.add_paragraph()
            cp.alignment = WD_ALIGN_PARAGRAPH.CENTER
            cp.paragraph_format.keep_with_next = True
            cp.paragraph_format.first_line_indent = Inches(0)
            _add_inline_runs(cp, cap_line.replace("**", ""), font_size=8.0)
        pending_table_caption = []

        if stripped.startswith("*Abstract—") and stripped.endswith("*"):
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
            p.paragraph_format.first_line_indent = Inches(0.16)
            p.paragraph_format.space_after = Pt(4)
            p.paragraph_format.line_spacing = 1.06
            body = stripped[1:-1]
            r_lead = p.add_run("Abstract—")
            r_lead.bold = True
            r_lead.italic = True
            r_lead.font.size = Pt(9.0)
            _add_inline_runs(p, body[len("Abstract—") :], base_italic=True, font_size=9.0)
        elif stripped.startswith("*Keywords—") and stripped.endswith("*"):
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
            p.paragraph_format.first_line_indent = Inches(0.16)
            p.paragraph_format.space_after = Pt(6)
            p.paragraph_format.line_spacing = 1.06
            body = stripped[1:-1]
            r_lead = p.add_run("Keywords—")
            r_lead.bold = True
            r_lead.italic = True
            r_lead.font.size = Pt(9.0)
            r_terms = p.add_run(body[len("Keywords—") :])
            r_terms.bold = True
            r_terms.font.size = Pt(9.0)
        elif stripped.startswith("## "):
            title_txt = stripped[3:].strip().replace("`", "")
            in_references = title_txt.lower() == "references"
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.keep_with_next = True
            p.paragraph_format.space_before = Pt(8)
            p.paragraph_format.space_after = Pt(4)
            p.paragraph_format.first_line_indent = Inches(0)
            _add_inline_runs(p, title_txt, font_size=10.0)
        elif stripped.startswith("### "):
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT
            p.paragraph_format.keep_with_next = True
            p.paragraph_format.space_before = Pt(6)
            p.paragraph_format.space_after = Pt(2)
            p.paragraph_format.first_line_indent = Inches(0)
            _add_inline_runs(p, stripped[4:].strip(), base_italic=True, font_size=10.0)
        elif stripped.startswith("#### "):
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT
            p.paragraph_format.keep_with_next = True
            p.paragraph_format.left_indent = Inches(0.15)
            p.paragraph_format.space_before = Pt(4)
            p.paragraph_format.space_after = Pt(2)
            p.paragraph_format.first_line_indent = Inches(0)
            _add_inline_runs(p, stripped[5:].strip(), base_italic=True, font_size=10.0)
        elif stripped.startswith("> "):
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT
            p.paragraph_format.left_indent = Inches(0.18)
            p.paragraph_format.right_indent = Inches(0.12)
            p.paragraph_format.first_line_indent = Inches(0)
            p.paragraph_format.space_after = Pt(3)
            _add_inline_runs(p, stripped[2:].strip(), font_size=9.0)
        elif re.match(r"^(?:-|\d+\.)\s+", stripped):
            is_num = bool(re.match(r"^\d+\.\s+", stripped))
            m_num = re.match(r"^(\d+\.)\s+(.*)$", stripped)
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
            p.paragraph_format.left_indent = Inches(0.22)
            p.paragraph_format.first_line_indent = Inches(-0.14)
            p.paragraph_format.space_after = Pt(2.5)
            if is_num and m_num:
                rn = p.add_run(m_num.group(1) + " ")
                rn.font.size = Pt(9.5)
                _add_inline_runs(p, m_num.group(2), font_size=9.5)
            else:
                rb = p.add_run("• ")
                rb.font.size = Pt(9.5)
                _add_inline_runs(p, stripped[2:].strip(), font_size=9.5)
        elif in_references and re.match(r"^\[\d+\]\s+", stripped):
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
            p.paragraph_format.left_indent = Inches(0.24)
            p.paragraph_format.first_line_indent = Inches(-0.24)
            p.paragraph_format.space_after = Pt(2)
            p.paragraph_format.line_spacing = 1.05
            _add_inline_runs(p, stripped, font_size=8.0)
        else:
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
            p.paragraph_format.first_line_indent = Inches(0.18)
            p.paragraph_format.space_after = Pt(3)
            _add_inline_runs(p, stripped, font_size=10.0)

        # Insert multi-panel figure right after its referencing section paragraph
        for fkeys, fpath, fcap in FIG_INSERTIONS:
            key_id = fkeys[0]
            if key_id not in inserted_figs and any(fk in stripped for fk in fkeys) and fpath.exists():
                inserted_figs.add(key_id)
                _insert_figure(doc, fpath, fcap)
        i += 1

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
