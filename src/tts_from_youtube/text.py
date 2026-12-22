from __future__ import annotations

from pathlib import Path

import regex as re

# Only pure hesitation sounds. Words such as "like", "you know" and "I mean"
# are often real content ("I like this model"), so they are kept.
_FILLS = re.compile(
    r"(?:,\s*)?(?<![\w'-])(?:u+m+|u+h+|e+r+m*|a+h+|h+m+)(?![\w'-]),?",
    flags=re.IGNORECASE,
)
# A filler that forms a whole sentence ("... 5%. Hmm. Next ...").
_FILL_SENTENCE = re.compile(
    r"(?:(?<=^)|(?<=[.!?]\s))(?:u+m+|u+h+|e+r+m*|a+h+|h+m+)[.!?]+\s*",
    flags=re.IGNORECASE,
)

# Transcript-style timestamps: "[00:12]", "(1:02:03)", or a bare time at the
# start of a line ("0:00 Intro"). Times inside sentences ("at 10:30") are kept.
_BRACKETED_TIMESTAMP = re.compile(r"[\[(]\d{1,2}:\d{2}(?::\d{2})?(?:[.,]\d+)?[\])]")
_LEADING_TIMESTAMP = re.compile(
    r"^\d{1,2}:\d{2}(?::\d{2})?(?:[.,]\d+)?(?:\s*[-–|]\s*|\s+)(?!(?:[ap]\.?m\b))",
    flags=re.IGNORECASE,
)
_LEADING_DATETIME = re.compile(
    r"^\[?\d{4}[-/]\d{1,2}[-/]\d{1,2}[ T-]\d{1,2}[:.-]\d{2}(?::\d{2})?\]?\s*"
)
_ONLY_TIMESTAMP = re.compile(r"\[?\d{1,2}:\d{2}(?::\d{2})?(?:[.,]\d+)?\]?")


def _cleanup_paragraph(text: str, *, remove_fillers: bool) -> str:
    text = re.sub(r"\s+", " ", text).strip()
    if remove_fillers:
        text = _FILL_SENTENCE.sub("", text)
        text = _FILLS.sub(" ", text)
        text = re.sub(r"\s+", " ", text).strip()
        text = re.sub(r"\s+([,.!?;:])", r"\1", text)
    return text


def basic_cleanup(
    text: str,
    *,
    remove_fillers: bool = True,
    preserve_paragraph_breaks: bool = False,
) -> str:
    if not preserve_paragraph_breaks:
        return _cleanup_paragraph(text, remove_fillers=remove_fillers)

    # Keep paragraph boundaries while normalizing whitespace inside each paragraph.
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    parts = re.split(r"\n\s*\n+", text)
    cleaned_parts = [
        _cleanup_paragraph(part, remove_fillers=remove_fillers)
        for part in parts
    ]
    cleaned_parts = [part for part in cleaned_parts if part]
    return "\n\n".join(cleaned_parts)


def tts_cleanup(text: str) -> str:
    """Remove machine-oriented material and spacing that sounds wrong in TTS."""
    kept: list[str] = []
    for line in text.splitlines():
        stripped = line.strip()
        stripped = re.sub(r"(?:https?://|www\.)\S+", "", stripped, flags=re.IGNORECASE).strip()
        if re.fullmatch(r"(?:table\s+of\s+contents|contents|目录)[:：]?", stripped, re.IGNORECASE):
            continue
        if re.fullmatch(r".{2,120}\s*(?:\.{2,}|…{2,})\s*\d+", stripped):
            continue
        if _ONLY_TIMESTAMP.fullmatch(stripped):
            continue
        stripped = _LEADING_DATETIME.sub("", stripped)
        stripped = _LEADING_TIMESTAMP.sub("", stripped)
        stripped = _BRACKETED_TIMESTAMP.sub("", stripped)
        stripped = re.sub(r"[ \t]{2,}", " ", stripped).strip()
        stripped = re.sub(r"(?<=[\p{Han}\p{P}])\s+(?=[\p{Han}\p{P}])", "", stripped)
        if stripped:
            kept.append(stripped)
    return "\n".join(kept).strip()


_VTT_TIMESTAMP = re.compile(
    r"^\s*\d{2}:\d{2}(?::\d{2})?\.\d{3}\s+-->\s+\d{2}:\d{2}(?::\d{2})?\.\d{3}"
)
_VTT_CUE_INDEX = re.compile(r"^\s*\d+\s*$")


def _load_pdf(path: Path) -> str:
    try:
        from pypdf import PdfReader
        from pypdf.errors import FileNotDecryptedError, PdfReadError
    except ImportError as exc:  # pragma: no cover - declared dependency
        raise RuntimeError("PDF support requires pypdf: pip install -e .") from exc

    try:
        reader = PdfReader(path)
        if reader.is_encrypted and not reader.decrypt(""):
            raise ValueError("Remove the PDF password before processing it.")
        pages = [(page.extract_text() or "").strip() for page in reader.pages]
    except (FileNotDecryptedError, PdfReadError) as exc:
        raise ValueError(f"Could not read PDF: {exc}") from exc

    text = "\n\n".join(page for page in pages if page).strip()
    if not text:
        raise ValueError(
            "No selectable text was found. This PDF may be scanned or image-only; "
            "run OCR on it first."
        )
    return text


def load_text_input(path: Path) -> str:
    """Load text from a .txt, .md, .vtt, .xml, .ssml, or text-based .pdf file."""
    src = Path(path).expanduser().resolve()
    suffix = src.suffix.lower()

    if suffix in {".txt", ".md", ".xml", ".ssml"}:
        return src.read_text(encoding="utf-8-sig").strip()

    if suffix == ".vtt":
        lines = src.read_text(encoding="utf-8").splitlines()
        text_lines: list[str] = []
        for raw in lines:
            line = raw.strip()
            if not line:
                continue
            if line.upper() == "WEBVTT":
                continue
            if line.startswith("NOTE"):
                continue
            if _VTT_TIMESTAMP.match(line):
                continue
            if _VTT_CUE_INDEX.match(line):
                continue
            text_lines.append(line)
        return " ".join(text_lines).strip()

    if suffix == ".pdf":
        return _load_pdf(src)

    raise ValueError(f"Unsupported text input type: {suffix}")
