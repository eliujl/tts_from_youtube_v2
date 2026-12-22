from __future__ import annotations

import asyncio
import html
import re
import shutil
import subprocess
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Literal
from xml.etree import ElementTree as ET
from xml.sax.saxutils import escape as xml_escape

from ..audio import concat_wavs, ffmpeg_concat_list, require_ffmpeg

DEFAULT_MICROSOFT_VOICE = "zh-CN-XiaoxiaoNeural"
FormatMode = Literal["auto", "plain", "ssml"]
DetectedFormat = Literal["plain", "ssml"]
TTSStyle = Literal["basic", "natural", "audiobook"]


@dataclass
class MicrosoftConfig:
    voice: str = DEFAULT_MICROSOFT_VOICE
    speed: float = 1.0


@dataclass(frozen=True)
class TTSRunResult:
    output_file: Path
    detected_format: DetectedFormat
    conversion_applied: bool
    chunks: int


_SENTENCE_BREAK = re.compile(r"(?<=[。！？!?；;:：,.，])")
_SENTENCE_RE = re.compile(r".+?(?:[。！？!?；;.!?]|$)", re.S)
_ARTIFACT_RE = re.compile(
    r"\((?:laugh|laughter|not clear|unclear|inaudible|noise|music|silence)\)",
    re.IGNORECASE,
)
_SPEAKER_LABEL_RE = re.compile(
    r"(?m)^\s*(?:speaker\s*\d+|host|guest|interviewer|interviewee|narrator|[A-Za-z][\w .-]{0,30}|[\u4e00-\u9fff]{1,8})\s*[:：]\s*"
)
_DEFAULT_MAX_CHARS = 2800


def _rate_percent(speed: float) -> str:
    if speed <= 0:
        raise ValueError("speed must be > 0.")
    return f"{round((speed - 1.0) * 100):+d}%"


def _check_mode(mode: str) -> FormatMode:
    if mode not in {"auto", "plain", "ssml"}:
        raise ValueError("mode must be auto, plain, or ssml.")
    return mode  # type: ignore[return-value]


def _check_style(style: str) -> TTSStyle:
    if style not in {"basic", "natural", "audiobook"}:
        raise ValueError("style must be basic, natural, or audiobook.")
    return style  # type: ignore[return-value]


def detect_format(content: str, mode: FormatMode = "auto") -> DetectedFormat:
    """Detect plain text versus SSML using the user-selected mode."""
    mode = _check_mode(mode)
    if mode == "plain":
        return "plain"
    if mode == "ssml":
        return "ssml"
    return "ssml" if "<speak" in content.lower() else "plain"


def clean_text(text: str) -> str:
    """Remove transcript artifacts and normalize whitespace for TTS."""
    text = text.replace("\ufeff", "").replace("\r\n", "\n").replace("\r", "\n")
    text = _ARTIFACT_RE.sub(" ", text)
    text = _SPEAKER_LABEL_RE.sub("", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\s*\n\s*", "\n", text)
    text = re.sub(r"\n{2,}", "\n", text)
    text = re.sub(r" {2,}", " ", text)
    return text.strip()


def _split_sentences(text: str) -> list[str]:
    normalized = re.sub(r"\s+", " ", text).strip()
    if not normalized:
        return []
    sentences = [part.strip() for part in _SENTENCE_RE.findall(normalized) if part.strip()]
    return sentences or [normalized]


def _pause_ms(sentence: str) -> int:
    compact_len = len(re.sub(r"\s+", "", sentence))
    if compact_len <= 18:
        base = 200
    elif compact_len <= 48:
        base = 400
    else:
        base = 700

    ending = sentence[-1:] if sentence else ""
    if ending in {",", "，"}:
        return min(base, 200)
    if ending in {";", "；", ":", "："}:
        return max(base, 400)
    if ending in {"!", "！", "?", "？"}:
        return max(base, 400)
    return base


def _style_rate(style: TTSStyle) -> str:
    if style == "audiobook":
        return "0.85"
    if style == "natural":
        return "0.9"
    return "1.0"


def text_to_ssml(
    text: str,
    style: TTSStyle = "natural",
    *,
    voice: str = DEFAULT_MICROSOFT_VOICE,
) -> str:
    """Convert plain text to SSML with dynamic pauses."""
    style = _check_style(style)
    cleaned = clean_text(text)
    sentences = _split_sentences(cleaned)
    body: list[str] = []
    for sentence in sentences:
        body.append(xml_escape(sentence))
        body.append(f'<break time="{_pause_ms(sentence)}ms"/>')

    joined = "\n        ".join(body)
    return (
        "<speak>\n"
        f'  <voice name="{voice}">\n'
        f'    <prosody rate="{_style_rate(style)}" pitch="0%">\n'
        f"        {joined}\n"
        "    </prosody>\n"
        "  </voice>\n"
        "</speak>"
    )


def _local_name(tag: str) -> str:
    return tag.rsplit("}", 1)[-1].lower()


def is_valid_ssml(content: str) -> bool:
    try:
        root = ET.fromstring(content)
    except ET.ParseError:
        return False
    return _local_name(root.tag) == "speak"


def _ssml_to_plain_text(content: str) -> str:
    try:
        root = ET.fromstring(content)
    except ET.ParseError:
        stripped = re.sub(r"<[^>]+>", " ", content)
        return clean_text(html.unescape(stripped))
    return clean_text(" ".join(part.strip() for part in root.itertext() if part.strip()))


def split_text_for_microsoft(text: str, max_chars: int = _DEFAULT_MAX_CHARS) -> list[str]:
    """Split long text into smaller chunks for reliable Edge TTS synthesis."""
    normalized = text.replace("\r\n", "\n").replace("\r", "\n").strip()
    if not normalized:
        return []

    paragraphs = [part.strip() for part in re.split(r"\n\s*\n+", normalized) if part.strip()]
    chunks: list[str] = []
    current = ""

    def flush() -> None:
        nonlocal current
        if current.strip():
            chunks.append(current.strip())
        current = ""

    for paragraph in paragraphs:
        parts = _SENTENCE_BREAK.split(paragraph) or [paragraph]
        for part in parts:
            piece = part.strip()
            if not piece:
                continue
            if len(piece) > max_chars:
                flush()
                for start in range(0, len(piece), max_chars):
                    sub = piece[start : start + max_chars].strip()
                    if sub:
                        chunks.append(sub)
                continue
            candidate = f"{current}\n\n{piece}".strip() if current else piece
            if len(candidate) <= max_chars:
                current = candidate
            else:
                flush()
                current = piece
    flush()
    return chunks


def _chunk_payload(
    payload: str,
    *,
    input_format: DetectedFormat,
    style: TTSStyle,
    voice: str,
    max_chars: int,
) -> tuple[list[str], DetectedFormat, bool]:
    if len(payload) <= max_chars:
        return [payload], input_format, False
    if input_format == "plain":
        return split_text_for_microsoft(payload, max_chars=max_chars), "plain", False

    plain = _ssml_to_plain_text(payload)
    chunks = [text_to_ssml(chunk, style=style, voice=voice) for chunk in split_text_for_microsoft(plain, max_chars=max_chars)]
    return chunks, "ssml", True


class MicrosoftTTSUnavailable(RuntimeError):
    """The edge-tts package is not installed; retrying cannot help."""


_CHUNK_ATTEMPTS = 3
_RETRY_BASE_DELAY_SECONDS = 2.0


def _save_chunk_with_retry(
    payload: str,
    output_file: Path,
    *,
    voice: str,
    rate: str = "+0%",
    input_format: DetectedFormat = "plain",
    attempts: int = _CHUNK_ATTEMPTS,
    base_delay: float = _RETRY_BASE_DELAY_SECONDS,
) -> bool:
    """Synthesize one chunk, retrying transient service or network errors.

    The online service occasionally drops a request; without a retry, one
    dropped chunk late in a long text would discard all earlier chunks.
    """
    for attempt in range(1, attempts + 1):
        try:
            return asyncio.run(
                _save_edge_payload(
                    payload,
                    output_file,
                    voice=voice,
                    rate=rate,
                    input_format=input_format,
                )
            )
        except MicrosoftTTSUnavailable:
            raise
        except Exception:
            output_file.unlink(missing_ok=True)
            if attempt == attempts:
                raise
            time.sleep(base_delay * 2 ** (attempt - 1))
    raise AssertionError("unreachable")  # pragma: no cover


async def _save_edge_payload(
    payload: str,
    output_file: Path,
    *,
    voice: str,
    rate: str = "+0%",
    input_format: DetectedFormat = "plain",
) -> bool:
    try:
        import edge_tts
    except ImportError as exc:  # pragma: no cover - depends on optional extra
        raise MicrosoftTTSUnavailable(
            'Microsoft TTS requires edge-tts. Install it with: pip install -e ".[tts_microsoft]"'
        ) from exc

    output_file.parent.mkdir(parents=True, exist_ok=True)

    if input_format == "plain":
        communicate = edge_tts.Communicate(payload, voice, rate=rate)
        await communicate.save(str(output_file))
        return False

    # edge-tts 7.x escapes normal input before wrapping it in SSML. For an
    # already-authored SSML payload, use Communicate for the connection/save
    # path and temporarily pass the raw SSML through its SSML builder.
    communicate = edge_tts.Communicate(" ", voice, rate=rate)
    if hasattr(communicate, "texts"):
        communicate.texts = [payload]
    try:
        import edge_tts.communicate as edge_communicate
    except ImportError:
        await communicate.save(str(output_file))
        return False

    original_mkssml = edge_communicate.mkssml
    edge_communicate.mkssml = lambda _config, escaped_text: str(escaped_text)
    try:
        await communicate.save(str(output_file))
        return False
    except Exception as exc:
        if not any(cls.__name__ == "NoAudioReceived" for cls in type(exc).__mro__):
            raise
        fallback_text = _ssml_to_plain_text(payload)
        if not fallback_text:
            raise
        edge_communicate.mkssml = original_mkssml
        communicate = edge_tts.Communicate(fallback_text, voice, rate=rate)
        await communicate.save(str(output_file))
        return True
    finally:
        edge_communicate.mkssml = original_mkssml


def _concat_mp3s(inputs: list[Path], output_file: Path) -> None:
    if not inputs:
        raise ValueError("No audio chunks were produced.")
    output_file.parent.mkdir(parents=True, exist_ok=True)
    if len(inputs) == 1:
        if inputs[0] != output_file:
            shutil.copyfile(inputs[0], output_file)
        return

    require_ffmpeg()
    with tempfile.TemporaryDirectory(prefix="microsoft-mp3-", dir=output_file.parent) as temp_dir:
        list_path = Path(temp_dir) / "inputs.txt"
        list_path.write_text(ffmpeg_concat_list(inputs), encoding="utf-8")
        subprocess.run(
            ["ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", str(list_path), "-c", "copy", str(output_file)],
            check=True,
        )


def _prepare_payload(
    content: str,
    *,
    mode: FormatMode,
    style: TTSStyle,
    voice: str,
    max_chars: int,
) -> tuple[list[str], DetectedFormat, DetectedFormat, bool]:
    detected = detect_format(content, mode=mode)
    conversion_applied = False
    input_format = detected

    if detected == "ssml":
        if is_valid_ssml(content):
            payload = content.strip()
        else:
            input_format = "plain"
            payload = clean_text(_ssml_to_plain_text(content))
            conversion_applied = True
    else:
        payload = clean_text(content)
        if style != "basic":
            input_format = "ssml"
            payload = text_to_ssml(payload, style=style, voice=voice)
            conversion_applied = True

    if not payload.strip():
        raise ValueError("No usable text found for Microsoft TTS synthesis.")

    chunks, chunk_format, chunk_conversion = _chunk_payload(
        payload,
        input_format=input_format,
        style=style,
        voice=voice,
        max_chars=max_chars,
    )
    return chunks, detected, chunk_format, conversion_applied or chunk_conversion


def run_tts(
    input_file: str | Path,
    output_file: str | Path | None = None,
    *,
    mode: FormatMode = "auto",
    style: TTSStyle = "basic",
    voice: str = DEFAULT_MICROSOFT_VOICE,
    max_chars: int = _DEFAULT_MAX_CHARS,
) -> TTSRunResult:
    """Convert a UTF-8 text or SSML file to MP3 with Microsoft Edge TTS."""
    mode = _check_mode(mode)
    style = _check_style(style)
    input_path = Path(input_file).expanduser().resolve()
    if not input_path.exists():
        raise FileNotFoundError(f"Input file was not found: {input_path}")
    if input_path.suffix.lower() not in {".txt", ".xml", ".ssml"}:
        raise ValueError("Input file must be .txt, .xml, or .ssml.")

    output_path = Path(output_file).expanduser().resolve() if output_file else input_path.with_suffix(".mp3")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    content = input_path.read_text(encoding="utf-8-sig")
    chunks, detected, chunk_format, conversion_applied = _prepare_payload(
        content,
        mode=mode,
        style=style,
        voice=voice,
        max_chars=max_chars,
    )

    with tempfile.TemporaryDirectory(prefix="edge-ms-tts-", dir=output_path.parent) as temp_dir:
        temp_path = Path(temp_dir)
        parts: list[Path] = []
        service_fallback_applied = False
        for index, chunk in enumerate(chunks, start=1):
            part = temp_path / f"part_{index:04d}.mp3"
            service_fallback_applied = (
                _save_chunk_with_retry(
                    chunk,
                    part,
                    voice=voice,
                    input_format=chunk_format,
                )
                or service_fallback_applied
            )
            parts.append(part)
        _concat_mp3s(parts, output_path)

    conversion_applied = conversion_applied or service_fallback_applied
    print(f"detected format: {detected}")
    print(f"conversion applied: {'yes' if conversion_applied else 'no'}")
    print(f"chunks: {len(chunks)}")
    print(f"output: {output_path}")
    return TTSRunResult(
        output_file=output_path,
        detected_format=detected,
        conversion_applied=conversion_applied,
        chunks=len(chunks),
    )


def synthesize_to_wav(text: str, out_wav: Path, cfg: MicrosoftConfig) -> None:
    """Synthesize with the Python edge-tts API and convert MP3 chunks to WAV."""
    require_ffmpeg()
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    chunks, _detected, chunk_format, _conversion_applied = _prepare_payload(
        text,
        mode="auto",
        style="basic",
        voice=cfg.voice,
        max_chars=_DEFAULT_MAX_CHARS,
    )
    if not chunks:
        raise ValueError("No text was available for Microsoft TTS synthesis.")

    with tempfile.TemporaryDirectory(prefix="microsoft-tts-", dir=out_wav.parent) as temp_dir:
        temp_path = Path(temp_dir)
        wav_parts: list[Path] = []
        for index, chunk in enumerate(chunks, start=1):
            output_mp3 = temp_path / f"output_{index:04d}.mp3"
            output_wav = temp_path / f"output_{index:04d}.wav"
            _save_chunk_with_retry(
                chunk,
                output_mp3,
                voice=cfg.voice,
                rate=_rate_percent(cfg.speed),
                input_format=chunk_format,
            )
            subprocess.run(
                ["ffmpeg", "-y", "-i", str(output_mp3), "-c:a", "pcm_s16le", str(output_wav)],
                check=True,
            )
            wav_parts.append(output_wav)

        concat_wavs(wav_parts, out_wav)
