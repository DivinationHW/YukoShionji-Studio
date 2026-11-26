from __future__ import annotations

from pathlib import Path
import numpy as np

from app.engines.models import compute_fbank, extract_speech_segments
from app.services.subtitles import match_subtitles, parse_subtitles


def test_subtitle_parsing_and_mapping(tmp_path: Path):
    ass_content = """[Script Info]
Title: Test

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
Dialogue: 0,0:00:01.00,0:00:03.00,Default,,0,0,0,,{\\pos(100,200)}ニート探偵の有子です
Dialogue: 0,0:00:03.50,0:00:05.00,Default,,0,0,0,,这是简体中文字幕
Dialogue: 0,0:00:05.50,0:00:06.50,Default,,0,0,0,,{\\p1}m 0 0 l 10 10{\\p0}
Dialogue: 0,0:00:07.00,0:00:08.50,Default,,0,0,0,,事件解決
"""
    sub_file = tmp_path / "ep01.ass"
    sub_file.write_text(ass_content, encoding="utf-8")

    parsed = parse_subtitles(sub_file)
    assert len(parsed["entries"]) == 1
    assert parsed["entries"][0]["text"] == "ニート探偵の有子です"
    # 简中行与纯汉字无假名行均被安全排除
    assert len(parsed["excluded"]) == 2

    spans = [
        {"source_id": "s1", "track_index": 0, "start_sample": 24000, "end_sample": 120000, "sample_rate": 48000},
    ]
    matched = match_subtitles(parsed["entries"], spans)
    assert len(matched) == 1
    assert abs(matched[0]["start"] - 0.5) < 1e-6


def test_vad_postprocessing_and_fbank():
    # 构造 4 秒 16kHz 概率序列：中间 1.0s ~ 2.5s 为高概率语音
    total_samples = 16000 * 4
    frames = total_samples // 512
    probs = [0.05] * frames
    for i in range(int(1.0 * 16000 / 512), int(2.5 * 16000 / 512)):
        probs[i] = 0.9

    segs = extract_speech_segments(
        probs,
        total_samples,
        {"threshold": 0.5, "min_speech_ms": 250, "min_silence_ms": 400, "pad_ms": 100, "max_speech_seconds": 15.0},
    )
    assert len(segs) == 1
    assert 0.8 <= segs[0]["start"] <= 1.05
    assert 2.4 <= segs[0]["end"] <= 2.7
    assert segs[0]["forced_boundary"] is False

    # 验证 Kaldi FBank 80 维特征与零均值归一化
    t = np.linspace(0, 1.0, 16000, endpoint=False, dtype=np.float32)
    wave = 0.2 * np.sin(2 * np.pi * 300.0 * t)
    feats = compute_fbank(wave)
    assert feats.ndim == 2 and feats.shape[1] == 80
    assert np.allclose(feats.mean(axis=0), 0.0, atol=1e-4)


def test_speaker_cuda_bfc_oom_recovery_and_fallback(tmp_path: Path):
    from types import SimpleNamespace
    from app.engines.models import ModelEngine

    engine = ModelEngine(tmp_path / "models", tmp_path / "cache")

    class _FakeInput:
        name = "feats"

    class _OomThenSplitSession:
        def __init__(self, fail_batch: bool = True, fail_all: bool = False):
            self.fail_batch = fail_batch
            self.fail_all = fail_all
            self.calls: list[tuple[tuple[int, ...], bool]] = []

        def get_inputs(self):
            return [_FakeInput()]

        def run(self, _outputs, feed, run_options=None):
            arr = feed["feats"]
            self.calls.append((arr.shape, run_options is not None))
            if self.fail_all or (self.fail_batch and arr.shape[0] > 1):
                raise RuntimeError(
                    "[ONNXRuntimeError] : 6 : RUNTIME_EXCEPTION : bfc_arena.cc:358 "
                    "onnxruntime::BFCArena::AllocateRawInternal Available memory of 0 is smaller than requested bytes of 8110080"
                )
            out = np.ones((arr.shape[0], 16), dtype=np.float32)
            return [out]

    # 1. CUDA 批推理命中 BFC Arena OOM -> 自动卸载重建并拆分为 batch=1 恢复成功
    sessions = [_OomThenSplitSession(fail_batch=True), _OomThenSplitSession(fail_batch=False)]
    unload_count = 0
    orig_unload = engine.unload_speaker

    def _track_unload():
        nonlocal unload_count
        unload_count += 1
        orig_unload()

    def _fake_get_session(device_mode: str = "auto"):
        if engine._speaker_session is None:
            engine._speaker_session = sessions.pop(0)
            engine._speaker_device = "cuda" if device_mode != "cpu" else "cpu"
        return engine._speaker_session, engine._speaker_device

    engine.unload_speaker = _track_unload  # type: ignore[method-assign]
    engine._get_speaker_session = _fake_get_session  # type: ignore[method-assign]

    t = np.linspace(0, 1.0, 16000, endpoint=False, dtype=np.float32)
    s1 = 0.2 * np.sin(2 * np.pi * 220.0 * t)
    s2 = 0.2 * np.sin(2 * np.pi * 330.0 * t)
    vecs, dev = engine._embed_batch([s1, s2], device_mode="auto", batch_size=8)
    assert len(vecs) == 2
    assert dev == "cuda"
    assert unload_count == 1
    assert np.allclose(np.linalg.norm(vecs[0]), 1.0, atol=1e-5)

    # 2. 全量命中缓存时直接返回 cache，不触发额外模型调用
    vecs_cached, dev_cached = engine._embed_batch([s1, s2], device_mode="auto", batch_size=8)
    assert len(vecs_cached) == 2
    assert dev_cached == "cache"

    # 3. 重建 CUDA 仍持续 OOM 时，auto 模式自动回退 CPU 完成推理
    cpu_sess = _OomThenSplitSession(fail_batch=False)
    cuda_oom_a = _OomThenSplitSession(fail_all=True)
    cuda_oom_b = _OomThenSplitSession(fail_all=True)
    seq = [cuda_oom_a, cuda_oom_b]

    def _fake_get_session_fallback(device_mode: str = "auto"):
        if device_mode == "cpu":
            engine._speaker_session = cpu_sess
            engine._speaker_device = "cpu"
            return cpu_sess, "cpu"
        if engine._speaker_session is None:
            engine._speaker_session = seq.pop(0)
            engine._speaker_device = "cuda"
        return engine._speaker_session, engine._speaker_device

    engine._speaker_session = None
    engine._get_speaker_session = _fake_get_session_fallback  # type: ignore[method-assign]
    s3 = 0.2 * np.sin(2 * np.pi * 440.0 * t)
    vecs_fb, dev_fb = engine._embed_batch([s3], device_mode="auto", batch_size=8)
    assert len(vecs_fb) == 1
    assert dev_fb == "cpu"
    assert len(cpu_sess.calls) == 1
    assert SimpleNamespace(dev=dev_fb).dev == "cpu"
