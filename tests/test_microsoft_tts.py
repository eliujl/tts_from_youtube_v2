from __future__ import annotations

import sys
from types import ModuleType

import pytest

from tts_from_youtube.tts.microsoft_tts import (
    DEFAULT_MICROSOFT_VOICE,
    clean_text,
    detect_format,
    run_tts,
    split_text_for_microsoft,
    text_to_ssml,
)


def test_detect_format_auto_plain_and_ssml() -> None:
    assert detect_format("hello") == "plain"
    assert detect_format('<speak><voice name="v">hello</voice></speak>') == "ssml"
    assert detect_format("<not-speak>hello</not-speak>") == "plain"
    assert detect_format("hello", mode="ssml") == "ssml"


def test_clean_text_removes_artifacts_and_speaker_labels() -> None:
    text = "Speaker 1: 你好 (Laugh)\nHost: 这里听不清 (Not clear)\n正文继续。"

    assert clean_text(text) == "你好\n这里听不清\n正文继续。"


def test_text_to_ssml_wraps_voice_and_dynamic_pauses() -> None:
    ssml = text_to_ssml("短句。这是一句非常非常非常非常非常非常非常非常非常非常非常非常非常长的中文句子用来测试较长停顿并且保持不断开直到句号。", style="natural")

    assert '<voice name="zh-CN-XiaoxiaoNeural">' in ssml
    assert '<prosody rate="0.9" pitch="0%">' in ssml
    assert '<break time="200ms"/>' in ssml
    assert '<break time="700ms"/>' in ssml


def test_split_text_for_microsoft_breaks_long_text_into_multiple_chunks() -> None:
    text = ("第一句。这是第二句！这是第三句？" * 400) + "\n\n" + ("Next sentence. " * 300)

    chunks = split_text_for_microsoft(text, max_chars=3000)

    assert len(chunks) > 1
    assert all(len(chunk) <= 3000 for chunk in chunks)
    assert "".join(chunks).replace("\n", "").replace(" ", "") == text.replace("\n", "").replace(" ", "")


def test_split_text_for_microsoft_handles_single_long_run_without_punctuation() -> None:
    text = "甲" * 6500

    chunks = split_text_for_microsoft(text, max_chars=3000)

    assert [len(chunk) for chunk in chunks] == [3000, 3000, 500]


def test_run_tts_plain_text_writes_mp3_and_logs_conversion(tmp_path, monkeypatch, capsys) -> None:
    source = tmp_path / "chapter.txt"
    source.write_text("Speaker 1: 第一章。\n这是正文。", encoding="utf-8")
    captured: list[tuple[str, str, str]] = []

    class FakeCommunicate:
        def __init__(self, text, voice=DEFAULT_MICROSOFT_VOICE, **kwargs):
            captured.append((text, voice, kwargs.get("rate", "")))

        async def save(self, output_file):
            with open(output_file, "wb") as f:
                f.write(b"mp3")

    fake_edge = ModuleType("edge_tts")
    fake_edge.Communicate = FakeCommunicate
    monkeypatch.setitem(sys.modules, "edge_tts", fake_edge)

    result = run_tts(source, mode="auto", style="basic")

    assert result.output_file == source.with_suffix(".mp3")
    assert result.output_file.read_bytes() == b"mp3"
    assert result.detected_format == "plain"
    assert result.conversion_applied is False
    assert captured[0][0] == "第一章。\n这是正文。"
    log = capsys.readouterr().out
    assert "detected format: plain" in log
    assert "conversion applied: no" in log


def test_run_tts_plain_text_natural_converts_to_ssml(tmp_path, monkeypatch) -> None:
    source = tmp_path / "natural.txt"
    source.write_text("短句。", encoding="utf-8")
    captured: list[str] = []

    class FakeCommunicate:
        def __init__(self, text, voice=DEFAULT_MICROSOFT_VOICE, **kwargs):
            captured.append(text)
            self.texts = [text]

        async def save(self, output_file):
            with open(output_file, "wb") as f:
                f.write(b"mp3")

    fake_edge = ModuleType("edge_tts")
    fake_edge.Communicate = FakeCommunicate
    fake_edge_communicate = ModuleType("edge_tts.communicate")
    fake_edge_communicate.mkssml = lambda config, text: text
    monkeypatch.setitem(sys.modules, "edge_tts", fake_edge)
    monkeypatch.setitem(sys.modules, "edge_tts.communicate", fake_edge_communicate)

    result = run_tts(source, style="natural")

    assert result.detected_format == "plain"
    assert result.conversion_applied is True
    assert captured[0] == " "


def test_run_tts_valid_ssml_passes_raw_ssml_without_spoken_tags(tmp_path, monkeypatch) -> None:
    source = tmp_path / "script.xml"
    ssml = '<speak><voice name="zh-CN-XiaoxiaoNeural">你好<break time="200ms"/></voice></speak>'
    source.write_text(ssml, encoding="utf-8")
    saved_payloads: list[str] = []

    class FakeCommunicate:
        def __init__(self, text, voice=DEFAULT_MICROSOFT_VOICE, **kwargs):
            self.texts = [text]

        async def save(self, output_file):
            saved_payloads.extend(self.texts)
            with open(output_file, "wb") as f:
                f.write(b"mp3")

    fake_edge = ModuleType("edge_tts")
    fake_edge.Communicate = FakeCommunicate
    fake_edge_communicate = ModuleType("edge_tts.communicate")
    fake_edge_communicate.mkssml = lambda config, text: text
    monkeypatch.setitem(sys.modules, "edge_tts", fake_edge)
    monkeypatch.setitem(sys.modules, "edge_tts.communicate", fake_edge_communicate)

    result = run_tts(source, mode="auto")

    assert result.detected_format == "ssml"
    assert result.conversion_applied is False
    assert saved_payloads == [ssml]



@pytest.mark.parametrize("subclass", [False, True])
def test_run_tts_valid_ssml_falls_back_to_text_when_service_returns_no_audio(
    tmp_path, monkeypatch, subclass
) -> None:
    source = tmp_path / "script.xml"
    source.write_text("<speak>你好<break time=\"200ms\"/>世界</speak>", encoding="utf-8")
    captured: list[str] = []

    class NoAudioReceived(Exception):
        pass

    class ConnectionClosedBeforeAudio(NoAudioReceived):
        pass

    def original_mkssml(config, text):
        return f"<wrapped>{text}</wrapped>"

    class FakeCommunicate:
        def __init__(self, text, voice=DEFAULT_MICROSOFT_VOICE, **kwargs):
            self.texts = [text]

        async def save(self, output_file):
            import edge_tts.communicate as edge_communicate

            if self.texts[0].startswith("<speak"):
                error = ConnectionClosedBeforeAudio if subclass else NoAudioReceived
                raise error("No audio was received.")
            assert edge_communicate.mkssml is original_mkssml
            captured.extend(self.texts)
            with open(output_file, "wb") as f:
                f.write(b"mp3")

    fake_edge = ModuleType("edge_tts")
    fake_edge.Communicate = FakeCommunicate
    fake_edge_communicate = ModuleType("edge_tts.communicate")
    fake_edge_communicate.mkssml = original_mkssml
    monkeypatch.setitem(sys.modules, "edge_tts", fake_edge)
    monkeypatch.setitem(sys.modules, "edge_tts.communicate", fake_edge_communicate)

    result = run_tts(source, mode="auto")

    assert result.detected_format == "ssml"
    assert result.conversion_applied is True
    assert captured == ["你好 世界"]
    assert result.output_file.read_bytes() == b"mp3"


def test_run_tts_invalid_ssml_falls_back_to_plain_text(tmp_path, monkeypatch) -> None:
    source = tmp_path / "broken.xml"
    source.write_text("<speak>你好<break>", encoding="utf-8")
    captured: list[str] = []

    class FakeCommunicate:
        def __init__(self, text, voice=DEFAULT_MICROSOFT_VOICE, **kwargs):
            captured.append(text)

        async def save(self, output_file):
            with open(output_file, "wb") as f:
                f.write(b"mp3")

    fake_edge = ModuleType("edge_tts")
    fake_edge.Communicate = FakeCommunicate
    monkeypatch.setitem(sys.modules, "edge_tts", fake_edge)

    result = run_tts(source, mode="auto", style="basic")

    assert result.detected_format == "ssml"
    assert result.conversion_applied is True
    assert captured == ["你好"]


def test_run_tts_long_file_chunks_text(tmp_path, monkeypatch) -> None:
    source = tmp_path / "long.txt"
    source.write_text("甲" * 6500, encoding="utf-8")
    captured: list[str] = []

    class FakeCommunicate:
        def __init__(self, text, voice=DEFAULT_MICROSOFT_VOICE, **kwargs):
            captured.append(text)

        async def save(self, output_file):
            with open(output_file, "wb") as f:
                f.write(b"mp3")

    fake_edge = ModuleType("edge_tts")
    fake_edge.Communicate = FakeCommunicate
    monkeypatch.setitem(sys.modules, "edge_tts", fake_edge)
    monkeypatch.setattr("tts_from_youtube.tts.microsoft_tts._concat_mp3s", lambda parts, output: output.write_bytes(b"joined"))

    result = run_tts(source, mode="plain", max_chars=3000)

    assert result.chunks == 3
    assert [len(part) for part in captured] == [3000, 3000, 500]
    assert result.output_file.read_bytes() == b"joined"


def test_chunk_retry_recovers_from_a_dropped_request(tmp_path, monkeypatch) -> None:
    from tts_from_youtube.tts import microsoft_tts

    calls: list[int] = []

    async def flaky(payload, output_file, **kwargs):
        calls.append(1)
        if len(calls) < 3:
            output_file.write_bytes(b"partial")
            raise ConnectionError("connection reset")
        output_file.write_bytes(b"mp3")
        return False

    monkeypatch.setattr(microsoft_tts, "_save_edge_payload", flaky)
    monkeypatch.setattr(microsoft_tts.time, "sleep", lambda seconds: None)
    out = tmp_path / "part.mp3"

    assert microsoft_tts._save_chunk_with_retry("hello", out, voice="v") is False
    assert len(calls) == 3
    assert out.read_bytes() == b"mp3"


def test_chunk_retry_gives_up_after_three_attempts(tmp_path, monkeypatch) -> None:
    from tts_from_youtube.tts import microsoft_tts

    async def always_fail(payload, output_file, **kwargs):
        raise ConnectionError("offline")

    monkeypatch.setattr(microsoft_tts, "_save_edge_payload", always_fail)
    monkeypatch.setattr(microsoft_tts.time, "sleep", lambda seconds: None)

    with pytest.raises(ConnectionError, match="offline"):
        microsoft_tts._save_chunk_with_retry("hello", tmp_path / "part.mp3", voice="v")


def test_missing_edge_tts_is_not_retried(tmp_path, monkeypatch) -> None:
    from tts_from_youtube.tts import microsoft_tts

    calls: list[int] = []

    async def missing(payload, output_file, **kwargs):
        calls.append(1)
        raise microsoft_tts.MicrosoftTTSUnavailable("install edge-tts")

    monkeypatch.setattr(microsoft_tts, "_save_edge_payload", missing)

    with pytest.raises(microsoft_tts.MicrosoftTTSUnavailable):
        microsoft_tts._save_chunk_with_retry("hello", tmp_path / "part.mp3", voice="v")
    assert calls == [1]
