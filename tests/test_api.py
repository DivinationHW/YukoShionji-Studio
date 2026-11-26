from __future__ import annotations

from pathlib import Path
from fastapi.testclient import TestClient
import numpy as np
import soundfile as sf

from app.api import create_app
from app.config import Settings
from app.media.episode_assets import ensure_peaks_pyramid, episode_asset_paths


def test_v4_api_full_lifecycle(tmp_path: Path):
    sr = 48000
    t = np.linspace(0, 4.0, sr * 4, endpoint=False, dtype=np.float32)
    wave = np.column_stack([0.25 * np.sin(2 * np.pi * 330 * t), 0.25 * np.sin(2 * np.pi * 330 * t)])

    src_dir = tmp_path / "sources"
    src_dir.mkdir()
    ep_wav = src_dir / "ep01.wav"
    sf.write(str(ep_wav), wave, sr, subtype="PCM_16")

    cfg = Settings(
        workspace_override=tmp_path / "ws",
        exports_override=tmp_path / "exp",
        models_override=tmp_path / "models",
    )
    app = create_app(cfg, start_workers=False)
    client = TestClient(app)

    h = client.get("/api/v1/health").json()
    assert h["version"] == "4.0.0"

    store = app.state.store
    from app.media.ffmpeg import probe, sha256_file
    fp = sha256_file(ep_wav)
    ep = store.episodes.add_episode(ep_wav, fp, probe(ep_wav), ep_wav.stat().st_size, 1)["episode"]
    paths = episode_asset_paths(cfg.episodes_dir, fp)
    paths["dir"].mkdir(parents=True, exist_ok=True)
    sf.write(str(paths["raw"]), wave, sr, subtype="FLOAT")
    sf.write(str(paths["vocal"]), wave * 0.9, sr, subtype="PCM_24")
    ensure_peaks_pyramid(paths["vocal"], paths["peaks_vocal"])

    cid = store.clips.create_clips_batch(ep["id"], [{"spans": [[24000, 96000]], "layer": "vocal"}])[0]["clip_id"]

    # 测试零落盘 PCM 流与金字塔波形切片
    pcm_resp = client.get(f"/api/v1/episodes/{ep['id']}/pcm?layer=vocal&start=0.2&end=2.5")
    assert pcm_resp.status_code == 200
    assert pcm_resp.content[:4] == b"RIFF"

    peaks_resp = client.get(f"/api/v1/episodes/{ep['id']}/peaks?layer=vocal&start=0&end=4&bins=200")
    assert peaks_resp.status_code == 200
    assert peaks_resp.json()["bins"] == 200

    # 时间轴编辑 + 挖除 + 切换底盘层 + 撤销
    p1 = client.patch(f"/api/v1/clips/{cid}/spans", json={"spans": [[12000, 120000]], "operation": "expand", "reanalyze": False})
    assert p1.status_code == 200
    assert p1.json()["sample_count"] == 108000

    p2 = client.post(f"/api/v1/clips/{cid}/excise", json={"start_sample": 48000, "end_sample": 72000, "reanalyze": False})
    assert p2.status_code == 200
    assert p2.json()["spans"] == [[12000, 48000], [72000, 120000]]

    p3 = client.patch(f"/api/v1/clips/{cid}/layer", json={"layer": "raw", "reanalyze": False})
    assert p3.status_code == 200
    assert p3.json()["layer"] == "raw"

    u1 = client.post(f"/api/v1/clips/{cid}/undo").json()
    assert u1["layer"] == "vocal"

    # 确认台词保留 + 批量清理低分接口 + 重置清理
    ck = client.post(f"/api/v1/clips/{cid}/confirm-keep", json={"content": "テスト台詞", "status": "keep"})
    assert ck.status_code == 200
    assert ck.json()["status"] == "keep"

    cln = client.post("/api/v1/system/cleanup-v3-cache")
    assert cln.status_code == 200
    assert cln.json()["ok"] is True
