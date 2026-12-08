"""Shared deterministic text preprocessor for TsekTxt (revision v2).

Used identically by corpus freezing, training, Colab evaluation, and app inference.
Does not deduplicate inputs, drop rows, or strip substantive URLs/hashtags/negation/masking.
"""
from __future__ import annotations

import html
import re
import unicodedata
from dataclasses import dataclass

import ftfy

CLEANER_VERSION = "v2.0.0-rev2026-12-07"

OOXML_ESCAPE_RE = re.compile(r"_x(00(?:0[AaDd]|81|8[fF]|9[dD]))_", re.I)
# Only observed embed/markup element names; preserve literal angle-bracket SMS/email text.
OBSERVED_HTML_TAG_RE = re.compile(
    r"</?(?:a|p|div|blockquote|script|iframe|br|span)\b[^<>]*>", re.I
)
BLOCK_HTML_TAG_RE = re.compile(r"</?(?:p|div|blockquote|br)\b[^<>]*>", re.I)
ZERO_WIDTH_RE = re.compile(r"[\u200b\u200c\u200d\u2060\ufeff]")
SOFT_HYPHEN_RE = re.compile(r"\u00ad")
# Balanced Markdown bold wrappers on non-word boundaries; leaves Pu**ng / P** / *** intact.
MD_BOLD_RE = re.compile(
    r"(?<![\w*])\*\*([^\*\s][^\*\n]{0,120}?[^\*\s]|[^\*\s])\*\*(?![\w*])"
)
# Exact ThinkingPinoy donation banner (only stripped if exact template matches).
TP_DONATION_EXACT_RE = re.compile(
    r"(?:_{3,}\s*)?(?:Did you like this post\?\s*)?"
    r"Help ThinkingPinoy(?:\.com)? stay up!\s*"
    r"Even as little as 50 pesos will be a great help!(?:\s*_{3,})?"
)
WHITESPACE_RE = re.compile(r"\s+")


@dataclass(frozen=True)
class CleanChange:
    """Single logged preprocessing step for UI/audit transparency."""

    rule: str
    detail: str


def _decode_ooxml_escapes(text: str) -> str:
    return OOXML_ESCAPE_RE.sub(lambda m: chr(int(m.group(1), 16)), text)


def _clean_controls_and_pua(text: str) -> str:
    # Preserve word/sentence separation when removing residual U+009D / C1 controls.
    text = re.sub(r"(?<=”)\x9d(?=\w)", " ", text)
    text = re.sub(r"(?<=[.,!?;:])\x9d(?=\w|“|\")", " ", text)
    text = re.sub(r"(?<=\w)\x9d(?=\w)", " ", text)
    text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f]", "", text)
    # Private-use Wingdings/Symbol space -> ASCII space; remove other PUA glyphs & U+FFFD.
    text = text.replace("\uf020", " ")
    text = re.sub(r"[\ue000-\uf8ff\ufffd]", "", text)
    return text


def clean_text_with_audit(raw: str | None) -> tuple[str, list[CleanChange]]:
    """Deterministically clean raw input text and return (cleaned_text, change_log)."""
    if raw is None:
        return "", [CleanChange("empty_input", "Input was None.")]
    text = str(raw)
    if not text.strip():
        return "", [CleanChange("empty_input", "Input contained only whitespace.")]

    changes: list[CleanChange] = []

    decoded = _decode_ooxml_escapes(text)
    if decoded != text:
        changes.append(CleanChange("ooxml_escape", "Decoded spreadsheet _x00.._ escape(s)."))
    text = decoded

    fixed = unicodedata.normalize("NFC", ftfy.fix_text(text))
    if fixed != text:
        changes.append(CleanChange("encoding_nfc", "Repaired mojibake / normalized Unicode NFC."))
    text = fixed

    if OBSERVED_HTML_TAG_RE.search(text):
        # Preserve spacing across block tags and inline embeds without deleting visible link text.
        text_html = BLOCK_HTML_TAG_RE.sub(" ", text)
        text_html = OBSERVED_HTML_TAG_RE.sub(" ", text_html)
        text_html = html.unescape(text_html)
        if text_html != text:
            changes.append(CleanChange("html_tags", "Removed HTML embed/markup tags while keeping visible text."))
        text = text_html

    no_zw = ZERO_WIDTH_RE.sub("", text)
    if no_zw != text:
        changes.append(CleanChange("zero_width", "Removed zero-width formatting characters."))
    text = no_zw

    no_shy = SOFT_HYPHEN_RE.sub("", text)
    if no_shy != text:
        changes.append(CleanChange("soft_hyphen", "Removed discretionary soft hyphen(s)."))
    text = no_shy

    no_ctrl = _clean_controls_and_pua(text)
    if no_ctrl != text:
        changes.append(CleanChange("control_or_pua", "Removed residual control, PUA, or replacement character(s)."))
    text = no_ctrl

    no_md = MD_BOLD_RE.sub(r"\1", text)
    if no_md != text:
        changes.append(CleanChange("markdown_bold", "Removed paired Markdown ** emphasis wrappers."))
    text = no_md

    no_don = TP_DONATION_EXACT_RE.sub(" ", text)
    if no_don != text:
        changes.append(CleanChange("donation_banner", "Removed ThinkingPinoy donation banner."))
    text = no_don

    normalized = WHITESPACE_RE.sub(" ", text).strip()
    if normalized != text:
        changes.append(CleanChange("whitespace", "Collapsed repeated whitespace."))
    elif not changes and normalized != str(raw):
        changes.append(CleanChange("whitespace", "Trimmed whitespace."))

    return normalized, changes


def clean_text(raw: str | None) -> str:
    """Return only the deterministic cleaned string."""
    cleaned, _ = clean_text_with_audit(raw)
    return cleaned
