from __future__ import annotations

import datetime
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import srt


@dataclass
class Segment:
    start: float
    end: float
    text: str
    words: list[dict[str, Any]] | None = None


@dataclass
class Transcript:
    language: str | None
    language_probability: float | None
    segments: list[Segment]

    def to_text(self) -> str:
        return "\n".join(s.text.strip() for s in self.segments).strip() + "\n"

    def to_srt(self) -> str:
        subs = []
        for i, seg in enumerate(self.segments, start=1):
            subs.append(
                srt.Subtitle(
                    index=i,
                    start=datetime.timedelta(seconds=float(seg.start)),
                    end=datetime.timedelta(seconds=float(seg.end)),
                    content=seg.text.strip(),
                )
            )
        return srt.compose(subs)


_MODEL_CACHE: dict[tuple[str, str, str], Any] = {}


def resolve_device(device: str = "auto") -> str:
    """Pick "cuda" when CTranslate2 (faster-whisper's engine) can see a GPU.

    PyTorch is not a faster-whisper dependency, so it is only a fallback.
    """
    if device != "auto":
        return device
    try:
        import ctranslate2  # type: ignore

        if ctranslate2.get_cuda_device_count() > 0:
            return "cuda"
        return "cpu"
    except Exception:
        pass
    try:
        import torch  # type: ignore

        return "cuda" if torch.cuda.is_available() else "cpu"
    except Exception:
        return "cpu"


def load_whisper_model(model: str, device: str, compute_type: str):
    """Load a WhisperModel once per (model, device, compute_type) and reuse it."""
    key = (model, device, compute_type)
    cached = _MODEL_CACHE.get(key)
    if cached is None:
        from faster_whisper import WhisperModel

        cached = WhisperModel(model, device=device, compute_type=compute_type)
        _MODEL_CACHE[key] = cached
    return cached


def transcribe_faster_whisper(
    audio_path: Path,
    *,
    model: str = "distil-large-v3",
    device: str = "auto",
    compute_type: str | None = None,
    language: str | None = None,
    vad_filter: bool = True,
    word_timestamps: bool = False,
    beam_size: int = 5,
    condition_on_previous_text: bool = False,
) -> Transcript:
    """Transcribe with faster-whisper.

    Notes:
    - device: "auto"|"cpu"|"cuda"
    - compute_type: e.g. "int8", "float16", "int8_float16"
    """
    auto_device = device == "auto"
    device = resolve_device(device)
    if compute_type is None:
        compute_type = "float16" if device == "cuda" else "int8"

    def _run(run_device: str, run_compute_type: str):
        fw = load_whisper_model(model, run_device, run_compute_type)
        segments_iter, run_info = fw.transcribe(
            str(audio_path),
            beam_size=beam_size,
            language=language,
            vad_filter=vad_filter,
            word_timestamps=word_timestamps,
            condition_on_previous_text=condition_on_previous_text,
        )
        run_segments: list[Segment] = []
        # Segments are produced lazily, so GPU library errors surface here.
        for seg in segments_iter:
            words = None
            if getattr(seg, "words", None):
                words = [
                    {"start": w.start, "end": w.end, "word": w.word, "probability": w.probability}
                    for w in seg.words
                ]
            run_segments.append(Segment(start=seg.start, end=seg.end, text=seg.text, words=words))
        return run_segments, run_info

    try:
        segments, info = _run(device, compute_type)
    except (RuntimeError, OSError, ValueError) as exc:
        if not (auto_device and device == "cuda"):
            raise
        # A GPU is visible but its CUDA libraries are missing or unusable.
        warnings.warn(
            f"faster-whisper could not use the GPU ({exc}); falling back to CPU.",
            RuntimeWarning,
            stacklevel=2,
        )
        _MODEL_CACHE.pop((model, device, compute_type), None)
        segments, info = _run("cpu", "int8")

    return Transcript(
        language=getattr(info, "language", None),
        language_probability=getattr(info, "language_probability", None),
        segments=segments,
    )
