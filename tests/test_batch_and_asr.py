from __future__ import annotations

import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

from tts_from_youtube import pipeline
from tts_from_youtube.asr import faster_whisper_asr as asr
from tts_from_youtube.download import VideoItem


def _items(n: int) -> list[VideoItem]:
    return [VideoItem(url=f"https://youtu.be/v{i}", id=f"v{i}", title=f"Video {i}") for i in range(n)]


def test_run_many_continues_after_a_failed_video(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(pipeline, "expand_url", lambda url: _items(3))

    def fake_run_single(url: str, cfg: pipeline.RunConfig) -> Path:
        if url.endswith("v1"):
            raise RuntimeError("video unavailable")
        return tmp_path / url[-2:]

    monkeypatch.setattr(pipeline, "run_single", fake_run_single)

    with pytest.raises(pipeline.BatchError) as info:
        pipeline.run_many("https://youtube.com/playlist?list=x", pipeline.RunConfig(out_dir=tmp_path))

    assert info.value.completed == [tmp_path / "v0", tmp_path / "v2"]
    assert [(label, str(exc)) for label, exc in info.value.failures] == [("Video 1", "video unavailable")]


def test_run_many_single_video_raises_its_own_error(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(pipeline, "expand_url", lambda url: _items(1))

    def fail(url: str, cfg: pipeline.RunConfig) -> Path:
        raise RuntimeError("video unavailable")

    monkeypatch.setattr(pipeline, "run_single", fail)

    with pytest.raises(RuntimeError, match="video unavailable"):
        pipeline.run_many("https://youtu.be/v0", pipeline.RunConfig(out_dir=tmp_path))


def test_download_only_continues_after_a_failed_item(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(pipeline, "expand_url", lambda url: _items(2))

    def fake_download_one(item, cfg, *, kind, audio_fmt):
        if item.id == "v0":
            raise RuntimeError("blocked")
        return tmp_path / item.id

    monkeypatch.setattr(pipeline, "_download_one", fake_download_one)

    with pytest.raises(pipeline.BatchError) as info:
        pipeline.download_only("https://youtube.com/playlist?list=x", pipeline.RunConfig(out_dir=tmp_path))

    assert info.value.completed == [tmp_path / "v1"]


def test_resolve_device_uses_ctranslate2_gpu_count(monkeypatch) -> None:
    fake = ModuleType("ctranslate2")
    fake.get_cuda_device_count = lambda: 1
    monkeypatch.setitem(sys.modules, "ctranslate2", fake)
    assert asr.resolve_device("auto") == "cuda"

    fake.get_cuda_device_count = lambda: 0
    assert asr.resolve_device("auto") == "cpu"
    assert asr.resolve_device("cuda") == "cuda"


def test_whisper_model_is_loaded_once(monkeypatch) -> None:
    loads: list[tuple] = []

    class FakeModel:
        def __init__(self, model, device, compute_type):
            loads.append((model, device, compute_type))

        def transcribe(self, path, **kwargs):
            seg = SimpleNamespace(start=0.0, end=1.0, text=" hi", words=None)
            return iter([seg]), SimpleNamespace(language="en", language_probability=0.9)

    fake = ModuleType("faster_whisper")
    fake.WhisperModel = FakeModel
    monkeypatch.setitem(sys.modules, "faster_whisper", fake)
    monkeypatch.setattr(asr, "_MODEL_CACHE", {})

    for _ in range(3):
        result = asr.transcribe_faster_whisper(Path("a.wav"), model="tiny", device="cpu")

    assert loads == [("tiny", "cpu", "int8")]
    assert result.to_text() == "hi\n"


def test_auto_gpu_failure_falls_back_to_cpu(monkeypatch) -> None:
    class FakeModel:
        def __init__(self, model, device, compute_type):
            self.device = device

        def transcribe(self, path, **kwargs):
            if self.device == "cuda":
                raise RuntimeError("Library cublas64_12.dll is not found")
            seg = SimpleNamespace(start=0.0, end=1.0, text="ok", words=None)
            return iter([seg]), SimpleNamespace(language="en", language_probability=0.9)

    fake = ModuleType("faster_whisper")
    fake.WhisperModel = FakeModel
    monkeypatch.setitem(sys.modules, "faster_whisper", fake)
    monkeypatch.setattr(asr, "_MODEL_CACHE", {})
    monkeypatch.setattr(asr, "resolve_device", lambda device: "cuda" if device == "auto" else device)

    with pytest.warns(RuntimeWarning, match="falling back to CPU"):
        result = asr.transcribe_faster_whisper(Path("a.wav"), model="tiny", device="auto")

    assert result.to_text() == "ok\n"
