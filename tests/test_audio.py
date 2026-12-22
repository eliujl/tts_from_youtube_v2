from __future__ import annotations

import shutil
import subprocess
import wave
from pathlib import Path

import pytest

from tts_from_youtube.audio import concat_wavs, ffmpeg_concat_list, retime_wav

needs_ffmpeg = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")


def _tone(path: Path, seconds: float = 0.5) -> None:
    subprocess.run(
        ["ffmpeg", "-loglevel", "error", "-y", "-f", "lavfi", "-i", f"sine=d={seconds}", str(path)],
        check=True,
    )


def _duration(path: Path) -> float:
    with wave.open(str(path), "rb") as f:
        return f.getnframes() / f.getframerate()


def test_concat_list_escapes_apostrophes(tmp_path) -> None:
    folder = tmp_path / "Don't Stop"
    listing = ffmpeg_concat_list([folder / "a.wav"])
    assert listing.startswith("file '") and listing.endswith("/a.wav'\n")
    assert "Don'\\''t Stop" in listing


@needs_ffmpeg
def test_concat_wavs_in_folder_with_apostrophe(tmp_path) -> None:
    folder = tmp_path / "Don't Stop"
    folder.mkdir()
    parts = [folder / "a.wav", folder / "b.wav"]
    for part in parts:
        _tone(part)
    out = folder / "out.wav"

    concat_wavs(parts, out)

    assert _duration(out) == pytest.approx(1.0, abs=0.05)


@needs_ffmpeg
def test_retime_wav_can_overwrite_its_input(tmp_path) -> None:
    wav = tmp_path / "speech.wav"
    _tone(wav, seconds=1.0)

    retime_wav(wav, wav, 2.0)

    assert _duration(wav) == pytest.approx(0.5, abs=0.05)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["speech.wav"]
