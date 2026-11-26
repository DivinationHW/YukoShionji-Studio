from __future__ import annotations

import json
import sys
from pathlib import Path
import numpy as np
import soundfile as sf
from fastapi.testclient import TestClient

from app.api import create_app
from app.config import Settings
from app.dsp.ost_canceller import SEARCH_SR, adaptive_ost_cancel_v2, detect_ost_intervals, quiet_gap_db
from app.engines.tts import TtsEngine
from scripts.prepare_sbv2_trial import sanitize_jp_transcript


def test_tts_playground_and_path_safety(tmp_path: Path) -> None:
    cfg = Settings(
        root=tmp_path,
        data_dir=tmp_path / "data",
        workspace_override=tmp_path / "data" / "workspace",
        exports_override=tmp_path / "data" / "exports",
        models_override=tmp_path / "data" / "models",
    )
    asset_dir = tmp_path / "runs" / "trial1" / "artifacts" / "model_assets" / "shionji_yuko"
    asset_dir.mkdir(parents=True)
    (asset_dir / "shionji_yuko_e10_s970.safetensors").write_bytes(b"fake")
    (asset_dir / "config.json").write_text(
        json.dumps({"model_name": "shionji_yuko", "version": "2.7.0-JP-Extra", "data": {"style2id": {"Neutral": 0}}}),
        encoding="utf-8",
    )
    np.save(asset_dir / "style_vectors.npy", np.zeros((1, 256), dtype=np.float32))

    sr = 44100
    t = np.linspace(0, 1.0, sr, endpoint=False, dtype=np.float32)
    tone = 0.2 * np.sin(2 * np.pi * 320 * t)

    def fake_tts(payload: dict, out_wav: Path) -> dict:
        sf.write(str(out_wav), tone, sr, subtype="PCM_16")
        return {"ok": True, "sample_rate": sr, "duration_sec": 1.0, "infer_ms": 25.0, "device": "cuda", "gpu": "Mock"}

    app = create_app(cfg, start_workers=False, tts=TtsEngine(tmp_path, custom_runner=fake_tts))
    with TestClient(app) as client:
        st = client.get("/api/v1/tts/status").json()
        assert st["ready"] is True
        syn = client.post("/api/v1/tts/synthesize", json={"text": "私はアリス。", "evaluate_similarity": False}).json()
        assert client.get(syn["audio_url"]).status_code == 200
        assert client.get("/api/v1/tts/baseline-audio?rel=../../secret.wav").status_code == 404


def test_ost_adaptive_cancel_v2_suppression():
    sr = 48000
    rng = np.random.default_rng(42)
    # 构造独立双声道宽带合成伴奏（模拟真实立体声 OST 混音）
    bgm_ref = rng.normal(0.0, 0.08, size=(sr * 2, 2)).astype(np.float32)
    t = np.linspace(0, 2.0, sr * 2, endpoint=False, dtype=np.float32)
    voice = np.zeros_like(bgm_ref)
    voice[sr:, 0] = 0.25 * np.sin(2 * np.pi * 440 * t[sr:])
    voice[sr:, 1] = 0.25 * np.sin(2 * np.pi * 440 * t[sr:])
    mixed = voice + np.column_stack([bgm_ref[:, 0] * 0.72 + bgm_ref[:, 1] * 0.1, bgm_ref[:, 1] * 0.68 - bgm_ref[:, 0] * 0.08])
    cleaned = adaptive_ost_cancel_v2(mixed, bgm_ref, sr=sr)
    assert quiet_gap_db(cleaned[: sr // 2], sr) < quiet_gap_db(mixed[: sr // 2], sr) - 15.0


def test_sbv2_transcript_sanitizer():
    txt, reason = sanitize_jp_transcript("探偵と してはね")
    assert txt == "探偵としてはね" and reason is None
    assert sanitize_jp_transcript("♪ ランララ")[1] == "music_symbol"


def test_ost_track_line_clustering_with_loop_and_speech(tmp_path: Path):
    """验证恒定偏移轨道聚类可检出强对白压低下的循环跳切双段，且不惧单窗干扰。"""
    rng = np.random.default_rng(7)
    ref_main = rng.normal(0.0, 0.22, size=60 * SEARCH_SR).astype(np.float32)
    ref_fake = rng.normal(0.0, 0.22, size=50 * SEARCH_SR).astype(np.float32)

    ep_8k = np.zeros(45 * SEARCH_SR, dtype=np.float32)
    # 第一段循环：ep [2s, 14s) <- ref_main [5s, 17s), delta = -3.0s
    ep_8k[2 * SEARCH_SR : 14 * SEARCH_SR] = ref_main[5 * SEARCH_SR : 17 * SEARCH_SR]
    # 第二段回跳循环：ep [13.5s, 27.5s) <- ref_main [22s, 36s), delta = -8.5s（并混入强对白压低 SNR）
    ep_8k[13.5 * SEARCH_SR if False else round(13.5 * SEARCH_SR) : round(27.5 * SEARCH_SR)] = (
        0.55 * ref_main[22 * SEARCH_SR : 36 * SEARCH_SR]
        + 0.35 * rng.normal(0.0, 0.25, size=14 * SEARCH_SR).astype(np.float32)
    )
    # 在第二段 16s-21s 塞入 1 个来自 ref_fake 的高能量单窗瞬态干扰
    ep_8k[16 * SEARCH_SR : 21 * SEARCH_SR] += 0.65 * ref_fake[10 * SEARCH_SR : 15 * SEARCH_SR]

    catalog = {
        "MAIN.flac": {"path": tmp_path / "MAIN.flac", "tracks": [{"track": 1, "title": "Teddy", "start_sec": 0.0}]},
        "FAKE.flac": {"path": tmp_path / "FAKE.flac", "tracks": [{"track": 2, "title": "Fake", "start_sec": 0.0}]},
    }
    cache = {"MAIN.flac": ref_main, "FAKE.flac": ref_fake}
    hits = detect_ost_intervals(ep_8k, catalog, min_snr=28.0, ref_8k_cache=cache)
    teddy_hits = [h for h in hits if h["track"] == "01. Teddy"]
    assert len(teddy_hits) == 2
    assert teddy_hits[0]["start_sec"] <= 2.1 and teddy_hits[0]["end_sec"] >= 13.5
    assert teddy_hits[1]["start_sec"] <= 14.0 and teddy_hits[1]["end_sec"] >= 27.0


def test_tts_gsv_bundle_discovery_and_dispatch(tmp_path: Path) -> None:
    """验证 gsv_bundle.json 模型自动发现、优先级排首及双引擎分派兼容性。"""
    sbv2_dir = tmp_path / "runs" / "sbv2_old" / "artifacts" / "model_assets" / "shionji_yuko"
    sbv2_dir.mkdir(parents=True)
    (sbv2_dir / "shionji_old.safetensors").write_bytes(b"sbv2")
    (sbv2_dir / "config.json").write_text(
        json.dumps({"model_name": "shionji_yuko", "version": "2.7.0-JP-Extra", "data": {"style2id": {"Neutral": 0}}}),
        encoding="utf-8",
    )
    np.save(sbv2_dir / "style_vectors.npy", np.zeros((1, 256), dtype=np.float32))

    gsv_art = tmp_path / "runs" / "v5_crown" / "artifacts"
    (gsv_art / "weights").mkdir(parents=True)
    (gsv_art / "refs").mkdir(parents=True)
    (gsv_art / "weights" / "s1.ckpt").write_bytes(b"s1")
    (gsv_art / "weights" / "s2.pth").write_bytes(b"s2")
    (gsv_art / "gsv_bundle.json").write_text(
        json.dumps({
            "bundles": [
                {
                    "id": "crown_runner_up",
                    "name": "crown_runner_up",
                    "priority": 90,
                    "s1_ckpt": "weights/s1.ckpt",
                    "s2_ckpt": "weights/s2.pth",
                    "refs_dir": "refs",
                    "styles": ["Auto_Director", "Fusion_Default"],
                },
                {
                    "id": "crown_champ",
                    "name": "crown_champ",
                    "priority": 100,
                    "s1_ckpt": "weights/s1.ckpt",
                    "s2_ckpt": "weights/s2.pth",
                    "refs_dir": "refs",
                    "styles": ["Auto_Director", "Fusion_Default"],
                },
            ]
        }),
        encoding="utf-8",
    )

    seen: list[dict] = []
    sr = 32000
    tone = np.zeros(sr // 2, dtype=np.float32)

    def fake_runner(payload: dict, out_wav: Path) -> dict:
        seen.append(payload)
        sf.write(str(out_wav), tone, sr, subtype="PCM_16")
        return {"ok": True, "sample_rate": sr, "duration_sec": 0.5, "infer_ms": 12.0, "device": "cuda", "gpu": "Mock"}

    eng = TtsEngine(tmp_path, custom_runner=fake_runner)
    try:
        st = eng.status()
        assert st["ready"] is True
        assert len(st["models"]) == 3
        assert st["models"][0]["name"] == "crown_champ"
        assert st["models"][0]["engine"] == "gsv"
        assert st["models"][1]["name"] == "crown_runner_up"
        assert st["models"][2]["engine"] == "sbv2"

        out = eng.synthesize({"text": "アリスだよ。", "style": "Auto_Director"})
        assert out["model_name"] == "crown_champ"
        assert seen[-1]["model"]["_engine"] == "gsv"
    finally:
        eng.close()


def test_astral_rag_director_and_v6_bundle(tmp_path: Path) -> None:
    import soundfile as sf
    import numpy as np
    from app.engines.rag_director import AstralRagDirector, strip_for_char_equivalence

    # 1. 验证字符零篡改校验辅助函数
    assert strip_for_char_equivalence("私の名前は、アリス……ニート探偵だ！") == strip_for_char_equivalence("私の名前はアリスニート探偵だ")

    # 2. 构建临时隔离 RAG 参考池测试本地匹配与 explicit_ref 覆盖
    rag_dir = tmp_path / "rag_refs"
    rag_dir.mkdir(parents=True)
    wav1 = rag_dir / "000101.wav"
    wav2 = rag_dir / "000102.wav"
    sf.write(str(wav1), np.zeros(48000, dtype=np.float32), 48000, subtype="PCM_16")
    sf.write(str(wav2), np.zeros(48000, dtype=np.float32), 48000, subtype="PCM_16")
    (rag_dir / "rag_catalog.json").write_text(
        json.dumps({
            "items": [
                {
                    "wav": "000101.wav",
                    "text": "いい加減にしたまえ！常識を疑うよ。",
                    "emotion": "scold_tsukkomi",
                    "style_zh": "毒舌傲娇",
                    "duration": 5.0,
                    "score": 0.91,
                    "is_elite": True,
                },
                {
                    "wav": "000102.wav",
                    "text": "なるほど、事件の構図が見えてきたよ。",
                    "emotion": "reasoning_analyze",
                    "style_zh": "冷静推理",
                    "duration": 5.2,
                    "score": 0.92,
                    "is_elite": True,
                },
            ]
        }, ensure_ascii=False),
        encoding="utf-8",
    )

    director = AstralRagDirector(rag_dir)
    assert director.is_ready
    sel = director.select_local("なるほど、これが犯人の仮説だね。", style="Neutral")
    assert sel is not None
    assert sel.wav == "000102.wav"

    sel_exp = director.select_local("テスト台詞。", explicit_ref_wav="000101.wav")
    assert sel_exp is not None
    assert sel_exp.wav == "000101.wav"
    assert sel_exp.director_mode == "explicit_ref"

    # 3. 若本机隔离 .venv-gsv 就绪，直接验证 YukoHiFiBWE 频带锁死与 48kHz 上采样形状
    gsv_py = Path(__file__).resolve().parents[1] / ".venv-gsv" / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")
    if gsv_py.is_file():
        import subprocess
        probe = subprocess.run(
            [
                str(gsv_py),
                "-c",
                (
                    "import numpy as np; from app.dsp.hifi_bwe import YukoHiFiBWE; "
                    "m = YukoHiFiBWE().eval(); "
                    "k = m.hp_kernel.squeeze().numpy(); "
                    "spec = np.abs(np.fft.rfft(k, n=4096)); "
                    "freqs = np.fft.rfftfreq(4096, d=1/48000); "
                    "assert float(spec[freqs <= 14500].max()) < 1e-4; "
                    "y = m.enhance_32k_numpy(np.zeros(32000, dtype=np.float32)); "
                    "assert len(y) == 48000"
                ),
            ],
            capture_output=True,
            text=True,
            timeout=30,
        )
        assert probe.returncode == 0, probe.stderr
