from __future__ import annotations

import json
import sys
import wave
from types import SimpleNamespace

import numpy as np
import pytest

from backend.config import RuntimeSettings
from backend.core import audio_analyzer as audio
from backend.core import llm_reasoner as llm
from backend.core.micro_expression import _rolling_median_mad
from backend.schemas import UtteranceAnalysis, MicroExpressionEvent


def test_prompt_keeps_whole_video_ends_dense_and_sparse():
    rows = [UtteranceAnalysis(id=f"u{i}", index=i, start_t=i*4, end_t=i*4+2, text="句子"*250,
                              stress_score=100 if i == 113 else 0)
            for i in range(250)]
    events = [MicroExpressionEvent(id=f"m{i}", person_id="P1", category="micro_disgust",
        label_zh="test", onset_t=i*9, apex_t=i*9+0.1, offset_t=i*9+0.2, duration_ms=200,
        primary_aus=[], peak_z_score=3, intensity=0.4, description="test") for i in range(110)]
    prompt = llm._build_llm_prompt([], rows[::-1], events, 1000)
    payload = json.loads(prompt.strip().splitlines()[-1])
    ids = [int(u["id"][1:]) for u in payload["utterances"]]
    assert len(ids) == 48 and ids == sorted(set(ids))
    assert ids[0] == 0 and 113 in ids and ids[-1] == 249
    assert max(np.diff(ids)) <= 12
    assert len(payload["micro_expressions"]) == 20
    assert payload["micro_expressions"][-1]["id"] == "m109"
    small = llm._build_llm_prompt([], rows[:8], [], 32)
    assert len(json.loads(small.strip().splitlines()[-1])["utterances"]) == 8
    rows[-1].start_t = 3600
    assert "u249" in llm._build_llm_prompt([], rows, [], 3601, budget=16)


@pytest.mark.parametrize("n", [5, 15, 16, 17, 2099, 4500])
def test_batched_mad_exact_edges(n):
    values = np.random.default_rng(0).normal(size=n)
    med, mad = _rolling_median_mad(values, 8)
    for i in range(n):
        segment = values[max(0, i-8):i+9]
        assert med[i] == np.median(segment)
        assert mad[i] == max(0.035, np.median(abs(segment - med[i])) * 1.4826)


def test_yin_batch_boundaries():
    samples = np.sin(np.arange(40081) * 2 * np.pi * 220 / 16000).astype(np.float32)
    reference = audio.librosa.yin(samples, sr=16000, fmin=65, fmax=450, frame_length=2048, hop_length=512)
    # Float32 FFT batches may differ in their last bits. Keep tolerance below 0.0001 Hz.
    np.testing.assert_allclose(audio._pitch_track(samples, 16000, batch_size=7), reference,
                               rtol=0, atol=1e-4)


def test_long_cloud_asr_absolute_offsets(monkeypatch, tmp_path):
    wav = tmp_path / "long.wav"
    with wave.open(str(wav), "wb") as f:
        f.setparams((1, 2, 16000, 0, "NONE", ""))
        for _ in range(61):
            f.writeframes(bytes(320000))
    sizes = []

    def create(file, **kwargs):
        sizes.append(len(file.getvalue()))
        return SimpleNamespace(language="zh", segments=[SimpleNamespace(text="语音", start=1, end=3)])

    client = SimpleNamespace(audio=SimpleNamespace(transcriptions=SimpleNamespace(create=create)))
    monkeypatch.setitem(sys.modules, "openai", SimpleNamespace(OpenAI=lambda **kw: client))
    analyzer = audio.AudioAnalyzer(settings=RuntimeSettings(openai_api_key="dummy"))
    rows, _ = analyzer._transcribe_cloud_openai(wav, None)
    assert [u.start_t for u in rows] == [1, 601]
    assert len(sizes) == 2 and max(sizes) < 20_000_000


def test_cloud_temperature_retry_preserves_images(monkeypatch, tmp_path):
    calls = []
    def create(**params):
        calls.append(params)
        if "temperature" in params:
            error = RuntimeError("temperature unsupported")
            error.status_code = 400
            raise error
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content='{"m":"ok"}'))])
    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    monkeypatch.setitem(sys.modules, "openai", SimpleNamespace(OpenAI=lambda **kw: client))
    path = tmp_path / "image.jpg"
    path.write_bytes(b"image")
    result, _ = llm._call_openai_style("dummy", "https://example.invalid", "ep-1", "prompt", [path], require_images=True)
    assert result["m"] == "ok"
    assert len(calls) == 2 and calls[0]["messages"] == calls[1]["messages"]
    assert calls[1]["model"] == "ep-1"


def test_llm_json_fences_and_truncation():
    assert llm._extract_json_block('说明 {"key": {"a": 2}} 后记') == {"key":{"a":2}}
    with pytest.raises(ValueError):
        llm._extract_json_block('{"outer":{"inner":1}')


def test_locked_track_reuse_requires_one_recent_close_match():
    from backend.core.tracker import MultiFaceTracker

    tracker = MultiFaceTracker.__new__(MultiFaceTracker)
    box = (0, 0, 100, 100)
    image = np.zeros((24, 24, 3), dtype=np.uint8)
    entry = (0.0, box, image, np.ones(128))
    tracker._recent_features = [entry]
    assert tracker._cached_feature(0.08, box, image) is entry
    assert tracker._cached_feature(0.16, box, image) is None
    assert tracker._cached_feature(0.08, box, image + 6) is None
    assert tracker._cached_feature(0.08, (20, 0, 120, 100), image) is None
    tracker._recent_features.append(entry)
    assert tracker._cached_feature(0.08, box, image) is None


def test_evidence_frames_match_sequential_decode(tmp_path):
    import cv2
    from backend.core.pipeline import _crop_reader

    path = str(tmp_path / "frames.avi")
    out = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"MJPG"), 25, (64, 64))
    assert out.isOpened()
    for i in range(100):
        out.write(np.full((64, 64, 3), 2*i, dtype=np.uint8))
    out.release()
    cap = cv2.VideoCapture(path)
    expected: list[float] = []
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            expected.append(float(frame.mean()))
        assert len(expected) == 100
        # Sanity-check MJPG codec stayed monotonic within ±2.5 gray levels across platforms
        for i in (0, 4, 8, 20, 84, 99):
            assert abs(expected[i] - 2 * i) < 2.5
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        read = _crop_reader(cap, 25)
        for i in (0, 4, 4, 8, 20, 84, 86, 99, 15, 1):
            assert abs(float(read(i / 25).mean()) - expected[i]) < 0.01
    finally:
        cap.release()
