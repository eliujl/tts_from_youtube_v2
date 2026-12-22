from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from .asr.faster_whisper_asr import Transcript, transcribe_faster_whisper
from .audio import normalize_for_asr, retime_wav, wav_to_mp3
from .download import (
    DownloadResult,
    VideoItem,
    download_best_audio,
    download_video,
    expand_url,
)
from .polish import PolishBackend, PolishConfig, polish_transcript
from .text import basic_cleanup, load_text_input, tts_cleanup
from .utils import ensure_dir, sanitize_filename
from .webpage import extract_webpage_text

ASRBackend = Literal["faster-whisper"]
TTSBackend = Literal["none", "piper", "microsoft", "coqui"]


@dataclass
class RunConfig:
    out_dir: Path
    asr_backend: ASRBackend = "faster-whisper"
    asr_model: str = "distil-large-v3"
    asr_device: str = "auto"
    asr_compute_type: str | None = None
    asr_language: str | None = None
    asr_vad: bool = True
    asr_word_timestamps: bool = False

    tts_backend: TTSBackend = "piper"
    tts_speed: float = 1.0  # 1.0=normal, <1.0 slower, >1.0 faster
    preserve_paragraph_breaks: bool = False
    polish_backend: PolishBackend = "none"
    polish_model: str = ""
    polish_base_url: str = ""
    polish_api_key_env: str = "OPENAI_API_KEY"
    polish_glossary_path: Path | None = None
    polish_instructions_path: Path | None = None
    polish_chunk_chars: int = 8000
    polish_timeout_seconds: int = 600
    polish_allow_remote: bool = False
    polish_ollama_num_gpu: int | None = None
    piper_voice: str = "en_US-lessac-medium"
    piper_data_dir: Path | None = None
    piper_use_cuda: bool = False
    microsoft_voice: str = "en-US-MichelleNeural"
    coqui_model: str = "tts_models/en/jenny/jenny"
    coqui_speaker_wav: Path | None = None
    coqui_language: str | None = None

    prefer_captions: bool = True
    download_captions: bool = True
    make_mp3: bool = False
    remove_fillers: bool = True


class BatchError(RuntimeError):
    """Some items of a playlist or batch failed; the others completed.

    ``completed`` holds the output folders that finished, and ``failures``
    holds ``(item label, exception)`` pairs for the ones that did not.
    """

    def __init__(self, completed: list[Path], failures: list[tuple[str, BaseException]]):
        self.completed = list(completed)
        self.failures = list(failures)
        lines = [f"{label}: {exc}" for label, exc in self.failures]
        super().__init__(
            f"{len(self.failures)} of {len(self.completed) + len(self.failures)} items failed:\n"
            + "\n".join(lines)
        )


def _write_manifest(out_dir: Path, payload: dict) -> None:
    manifest_path = _artifact_path(out_dir, "manifest", "json")
    manifest_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def _artifact_base(out_dir: Path) -> str:
    return sanitize_filename(out_dir.name) or "output"


def _artifact_path(out_dir: Path, kind: str, ext: str) -> Path:
    return out_dir / f"{_artifact_base(out_dir)}.{kind}.{ext}"


def _save_transcript(out_dir: Path, t: Transcript) -> dict[str, Path]:
    transcript_txt = _artifact_path(out_dir, "transcript", "txt")
    transcript_srt = _artifact_path(out_dir, "transcript", "srt")
    transcript_json = _artifact_path(out_dir, "transcript", "json")
    transcript_txt.write_text(t.to_text(), encoding="utf-8")
    transcript_srt.write_text(t.to_srt(), encoding="utf-8")
    # JSON with segments + optional word timestamps
    data = {
        "language": t.language,
        "language_probability": t.language_probability,
        "segments": [
            {"start": s.start, "end": s.end, "text": s.text, "words": s.words} for s in t.segments
        ],
    }
    transcript_json.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    return {
        "transcript": transcript_txt,
        "transcript_srt": transcript_srt,
        "transcript_json": transcript_json,
    }


def _prepare_tts_text(text: str, out_dir: Path, cfg: RunConfig) -> tuple[str, Path | None]:
    text = tts_cleanup(text)
    if cfg.polish_backend == "none":
        return text, None

    polished = polish_transcript(
        text,
        PolishConfig(
            backend=cfg.polish_backend,
            model=cfg.polish_model,
            base_url=cfg.polish_base_url,
            api_key_env=cfg.polish_api_key_env,
            glossary_path=cfg.polish_glossary_path,
            instructions_path=cfg.polish_instructions_path,
            chunk_chars=cfg.polish_chunk_chars,
            timeout_seconds=cfg.polish_timeout_seconds,
            allow_remote=cfg.polish_allow_remote,
            checkpoint_dir=out_dir / ".polish_chunks",
            ollama_num_gpu=cfg.polish_ollama_num_gpu,
        ),
    )
    transcript_tts = _artifact_path(out_dir, "transcript_tts", "txt")
    transcript_tts.write_text(polished + "\n", encoding="utf-8")
    return polished, transcript_tts


def _transcribe(audio_wav: Path, cfg: RunConfig) -> Transcript:
    if cfg.asr_backend == "faster-whisper":
        return transcribe_faster_whisper(
            audio_wav,
            model=cfg.asr_model,
            device=cfg.asr_device,
            compute_type=cfg.asr_compute_type,
            language=cfg.asr_language,
            vad_filter=cfg.asr_vad,
            word_timestamps=cfg.asr_word_timestamps,
        )
    raise ValueError(f"Unknown ASR backend: {cfg.asr_backend}")


def _synthesize(text: str, out_dir: Path, cfg: RunConfig) -> Path | None:
    if cfg.tts_backend == "none":
        return None

    base_name = _artifact_base(out_dir)
    out_wav = out_dir / f"{base_name}.wav"

    if cfg.tts_backend == "piper":
        from .tts.piper_tts import PiperConfig, synthesize_to_wav

        synthesize_to_wav(
            text,
            out_wav,
            PiperConfig(
                voice=cfg.piper_voice,
                data_dir=cfg.piper_data_dir,
                use_cuda=cfg.piper_use_cuda,
                length_scale=(1.0 / cfg.tts_speed),
            ),
        )

    elif cfg.tts_backend == "microsoft":
        from .tts.microsoft_tts import MicrosoftConfig, synthesize_to_wav

        synthesize_to_wav(
            text,
            out_wav,
            MicrosoftConfig(voice=cfg.microsoft_voice, speed=cfg.tts_speed),
        )

    elif cfg.tts_backend == "coqui":
        from .tts.coqui_tts import CoquiConfig, synthesize_to_wav

        synthesize_to_wav(
            text,
            out_wav,
            CoquiConfig(
                model_name=cfg.coqui_model,
                speaker_wav=cfg.coqui_speaker_wav,
                language=cfg.coqui_language,
            ),
        )
        if cfg.tts_speed != 1.0:
            # Coqui speed control is model-dependent; apply consistent post-process tempo.
            retime_wav(out_wav, out_wav, cfg.tts_speed)
    else:
        raise ValueError(f"Unknown TTS backend: {cfg.tts_backend}")

    if cfg.make_mp3:
        mp3 = out_dir / f"{base_name}.mp3"
        wav_to_mp3(out_wav, mp3)
        return mp3

    return out_wav


def _run_text(
    raw_text: str,
    title: str,
    cfg: RunConfig,
    *,
    source: dict[str, object],
    remove_fillers: bool = False,
    preserve_tts_source: bool = False,
) -> Path:
    ensure_dir(cfg.out_dir)
    if cfg.tts_speed <= 0:
        raise ValueError("tts_speed must be > 0.")
    if not raw_text.strip():
        raise ValueError("No usable text found in input.")

    safe_title = sanitize_filename(title) or "text"
    work_dir = ensure_dir(cfg.out_dir / safe_title)

    transcript_txt = _artifact_path(work_dir, "transcript", "txt")
    transcript_txt.write_text(raw_text.rstrip() + "\n", encoding="utf-8")
    if preserve_tts_source:
        if cfg.polish_backend != "none":
            raise ValueError("SSML input cannot be AI-polished because it must be passed to Microsoft TTS unchanged.")
        cleaned = raw_text.strip()
        tts_text = cleaned
        transcript_tts = None
    else:
        cleaned = basic_cleanup(
            raw_text,
            remove_fillers=remove_fillers,
            preserve_paragraph_breaks=(
                cfg.preserve_paragraph_breaks or cfg.polish_backend != "none"
            ),
        )
        tts_text, transcript_tts = _prepare_tts_text(cleaned, work_dir, cfg)
    transcript_clean = _artifact_path(work_dir, "transcript_clean", "txt")
    transcript_clean.write_text(cleaned + "\n", encoding="utf-8")
    tts_path = _synthesize(tts_text, work_dir, cfg)

    _write_manifest(
        work_dir,
        {
            **source,
            "title": safe_title,
            "polish": {
                "backend": cfg.polish_backend,
                "model": cfg.polish_model or None,
                "output": str(transcript_tts) if transcript_tts else None,
            },
            "tts": {
                "backend": cfg.tts_backend,
                "speed": cfg.tts_speed,
                "output": str(tts_path) if tts_path else None,
            },
            "artifacts": {
                "transcript": str(transcript_txt),
                "transcript_clean": str(transcript_clean),
                **({"transcript_tts": str(transcript_tts)} if transcript_tts else {}),
            },
        },
    )

    return work_dir


def run_single(url: str, cfg: RunConfig) -> Path:
    ensure_dir(cfg.out_dir)
    if cfg.tts_speed <= 0:
        raise ValueError("tts_speed must be > 0.")

    items = expand_url(url)
    if len(items) != 1:
        raise ValueError("run_single expects a single video URL; use run_many for playlists.")

    item = items[0]
    title = sanitize_filename(item.title or "video")

    work_dir = ensure_dir(cfg.out_dir / title)
    dl: DownloadResult = download_best_audio(item, work_dir, download_captions=cfg.download_captions)

    # Optional normalization for ASR (creates normalized.wav)
    norm_wav = _artifact_path(work_dir, "audio_16k", "wav")
    normalize_for_asr(dl.audio_path, norm_wav)

    t = _transcribe(norm_wav, cfg)
    transcript_paths = _save_transcript(work_dir, t)

    cleaned = basic_cleanup(
        t.to_text(),
        remove_fillers=cfg.remove_fillers,
        preserve_paragraph_breaks=(
            cfg.preserve_paragraph_breaks or cfg.polish_backend != "none"
        ),
    )
    transcript_clean = _artifact_path(work_dir, "transcript_clean", "txt")
    transcript_clean.write_text(cleaned + "\n", encoding="utf-8")

    tts_text, transcript_tts = _prepare_tts_text(cleaned, work_dir, cfg)
    tts_path = _synthesize(tts_text, work_dir, cfg)

    _write_manifest(
        work_dir,
        {
            "source_url": url,
            "title": dl.title,
            "video_id": dl.video_id,
            "audio_wav": str(dl.audio_path),
            "audio_norm_wav": str(norm_wav),
            "captions": str(dl.captions_path) if dl.captions_path else None,
            "asr": {
                "backend": cfg.asr_backend,
                "model": cfg.asr_model,
                "language": t.language,
                "language_probability": t.language_probability,
            },
            "polish": {
                "backend": cfg.polish_backend,
                "model": cfg.polish_model or None,
                "output": str(transcript_tts) if transcript_tts else None,
            },
            "tts": {
                "backend": cfg.tts_backend,
                "speed": cfg.tts_speed,
                "output": str(tts_path) if tts_path else None,
            },
            "artifacts": {
                "audio_norm_wav": str(norm_wav),
                "transcript": str(transcript_paths["transcript"]),
                "transcript_clean": str(transcript_clean),
                "transcript_srt": str(transcript_paths["transcript_srt"]),
                "transcript_json": str(transcript_paths["transcript_json"]),
                **({"transcript_tts": str(transcript_tts)} if transcript_tts else {}),
            },
        },
    )

    return work_dir


def run_local_file(path: Path, cfg: RunConfig) -> Path:
    """Process a local audio/video file.

    - Extract/resample audio to 16k mono wav via ffmpeg
    - ASR (optional)
    - TTS (optional)
    """
    ensure_dir(cfg.out_dir)
    if cfg.tts_speed <= 0:
        raise ValueError("tts_speed must be > 0.")

    src = Path(path).expanduser().resolve()
    if not src.exists():
        raise FileNotFoundError(str(src))

    title = sanitize_filename(src.stem)

    # Text-first path: no ASR needed, synthesize directly from provided text/document.
    if src.suffix.lower() in {".txt", ".md", ".vtt", ".pdf", ".xml", ".ssml"}:
        raw_text = load_text_input(src)
        preserve_tts_source = False
        if src.suffix.lower() in {".xml", ".ssml"}:
            from .tts.microsoft_tts import detect_format, is_valid_ssml

            preserve_tts_source = detect_format(raw_text) == "ssml" and is_valid_ssml(raw_text)
            if preserve_tts_source and cfg.tts_backend not in {"microsoft", "none"}:
                raise ValueError("SSML local files require Microsoft TTS, or choose tts none to extract/review only.")
        return _run_text(
            raw_text,
            title,
            cfg,
            source={
                "source_file": str(src),
                "input_kind": "text",
            },
            preserve_tts_source=preserve_tts_source,
        )

    # Normalize/extract audio for ASR
    work_dir = ensure_dir(cfg.out_dir / title)
    norm_wav = _artifact_path(work_dir, "audio_16k", "wav")
    normalize_for_asr(src, norm_wav)

    t = _transcribe(norm_wav, cfg)
    transcript_paths = _save_transcript(work_dir, t)

    cleaned = basic_cleanup(
        t.to_text(),
        remove_fillers=cfg.remove_fillers,
        preserve_paragraph_breaks=(
            cfg.preserve_paragraph_breaks or cfg.polish_backend != "none"
        ),
    )
    transcript_clean = _artifact_path(work_dir, "transcript_clean", "txt")
    transcript_clean.write_text(cleaned + "\n", encoding="utf-8")

    tts_text, transcript_tts = _prepare_tts_text(cleaned, work_dir, cfg)
    tts_path = _synthesize(tts_text, work_dir, cfg)

    _write_manifest(
        work_dir,
        {
            "source_file": str(src),
            "title": title,
            "audio_norm_wav": str(norm_wav),
            "asr": {
                "backend": cfg.asr_backend,
                "model": cfg.asr_model,
                "language": t.language,
                "language_probability": t.language_probability,
            },
            "polish": {
                "backend": cfg.polish_backend,
                "model": cfg.polish_model or None,
                "output": str(transcript_tts) if transcript_tts else None,
            },
            "tts": {
                "backend": cfg.tts_backend,
                "speed": cfg.tts_speed,
                "output": str(tts_path) if tts_path else None,
            },
            "artifacts": {
                "audio_norm_wav": str(norm_wav),
                "transcript": str(transcript_paths["transcript"]),
                "transcript_clean": str(transcript_clean),
                "transcript_srt": str(transcript_paths["transcript_srt"]),
                "transcript_json": str(transcript_paths["transcript_json"]),
                **({"transcript_tts": str(transcript_tts)} if transcript_tts else {}),
            },
        },
    )

    return work_dir


def run_webpage(
    url: str,
    cfg: RunConfig,
    *,
    timeout_seconds: int = 30,
    browser_cookies_from: str | None = None,
    browser_profile: str | None = None,
    cookie_file: Path | None = None,
) -> Path:
    page = extract_webpage_text(
        url,
        timeout_seconds=timeout_seconds,
        browser_cookies_from=browser_cookies_from,
        browser_profile=browser_profile,
        cookie_file=cookie_file,
    )
    return _run_text(
        page.text,
        page.title,
        cfg,
        source={
            "source_url": page.url,
            "source_final_url": page.final_url,
            "input_kind": "webpage",
        },
    )


def download_only(url: str, cfg: RunConfig, *, kind: str = "video", audio_format: str = "wav") -> list[Path]:
    """Download YouTube video/playlist without ASR/TTS.

    kind:
      - "video": best video+audio merged
      - "audio": best audio as wav/mp3 (uses the existing audio downloader)
    """
    ensure_dir(cfg.out_dir)
    items = expand_url(url)
    audio_fmt = audio_format.lower()
    if audio_fmt not in {"wav", "mp3"}:
        raise ValueError("audio_format must be 'wav' or 'mp3'")

    if kind not in {"video", "audio"}:
        raise ValueError("kind must be 'video' or 'audio'")

    out_paths: list[Path] = []
    failures: list[tuple[str, BaseException]] = []
    for item in items:
        try:
            out_paths.append(_download_one(item, cfg, kind=kind, audio_fmt=audio_fmt))
        except Exception as exc:
            if len(items) == 1:
                raise
            failures.append((item.title or item.url, exc))
    if failures:
        raise BatchError(out_paths, failures)
    return out_paths


def _download_one(item: VideoItem, cfg: RunConfig, *, kind: str, audio_fmt: str) -> Path:
    if kind == "video":
        # Put each item in its own folder
        title = sanitize_filename(item.title or "video")
        work_dir = ensure_dir(cfg.out_dir / title)
        v = download_video(item, work_dir)
        _write_manifest(
            work_dir,
            {
                "source_url": item.url,
                "title": v.title,
                "video_id": v.video_id,
                "download_kind": "video",
                "video_path": str(v.video_path),
            },
        )
        return work_dir
    else:
        title = sanitize_filename(item.title or "audio")
        work_dir = ensure_dir(cfg.out_dir / title)
        a = download_best_audio(item, work_dir, download_captions=False, preferred_codec=audio_fmt)
        _write_manifest(
            work_dir,
            {
                "source_url": item.url,
                "title": a.title,
                "video_id": a.video_id,
                "download_kind": "audio",
                "audio_format": audio_fmt,
                "audio_path": str(a.audio_path),
            },
        )
        return work_dir


def run_many(url: str, cfg: RunConfig) -> list[Path]:
    """Run every video of a URL (one video or a playlist).

    A failed video does not stop the rest of a playlist; after the last one,
    ``BatchError`` reports which failed and which completed. A single video
    raises its own error unchanged.
    """
    ensure_dir(cfg.out_dir)
    items = expand_url(url)
    if len(items) == 1:
        return [run_single(items[0].url, cfg)]

    out_paths: list[Path] = []
    failures: list[tuple[str, BaseException]] = []
    for item in items:
        try:
            # Use the item URL as a single video run (playlist already expanded)
            out_paths.append(run_single(item.url, cfg))
        except Exception as exc:
            failures.append((item.title or item.url, exc))
    if failures:
        raise BatchError(out_paths, failures)
    return out_paths
