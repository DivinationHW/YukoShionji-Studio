from __future__ import annotations

import hashlib
import json
from pathlib import Path
import numpy as np
import soundfile as sf

from app.core.db import Database
from app.media.edl_stream import load_edl_16k_mono, load_edl_pcm, read_window_wav_bytes, render_export_wav
from app.media.episode_assets import ensure_peaks_pyramid, ensure_proxy_video, episode_asset_paths, read_peaks_window
from app.media.ffmpeg import find_binary, run_cmd
from app.media.purity import compute_purity_from_pcm
from app.services.exporter import create_export_record, execute_export
from app.store import Store


def test_edl_stream_peaks_pyramid_and_export(tmp_path: Path):
    sr = 48000
    t = np.linspace(0, 3.0, sr * 3, endpoint=False, dtype=np.float32)
    wave = np.column_stack([0.3 * np.sin(2 * np.pi * 440 * t), 0.3 * np.sin(2 * np.pi * 440 * t)])

    episodes_root = tmp_path / "episodes"
    fp = "ab" * 16
    paths = episode_asset_paths(episodes_root, fp)
    paths["dir"].mkdir(parents=True, exist_ok=True)
    sf.write(str(paths["raw"]), wave, sr, subtype="FLOAT")
    sf.write(str(paths["vocal"]), wave * 0.8, sr, subtype="PCM_24")

    # 二进制金字塔生成与 O(1) 切片
    bin_path = ensure_peaks_pyramid(paths["raw"], paths["peaks_raw"])
    win = read_peaks_window(bin_path, 0.5, 2.5, bins=400)
    assert win["bins"] == 400
    assert win["total_duration"] == 3.0

    # 零落盘内存 WAV 窗口读取
    wav_bytes = read_window_wav_bytes(paths["raw"], 0.2, 1.8)
    assert wav_bytes[:4] == b"RIFF"

    # 多段 EDL 5ms 淡化拼接 + 16kHz 内存直出
    pcm_merged, out_sr = load_edl_pcm(paths["vocal"], [[0, 24000], [48000, 96000]], crossfade_ms=5.0)
    assert out_sr == 48000
    assert len(pcm_merged) < 72000  # 淡化重叠
    samples_16k = load_edl_16k_mono(paths["vocal"], [[0, 24000], [48000, 96000]])
    assert samples_16k.dtype == np.float32
    assert len(samples_16k) > 20000

    # 纯净度指标计算
    purity = compute_purity_from_pcm(pcm_merged, sr, layer="vocal")
    assert purity["is_purified"] is True

    # 通过数据库与导出器执行最终导出
    store = Store(Database(tmp_path / "studio.db"))
    ep = store.episodes.add_episode(
        paths["raw"], fp,
        {"format": {"duration": "3.0"}, "streams": [{"index": 0, "codec_type": "audio", "sample_rate": "48000", "channels": 2, "duration": "3.0"}]},
        1024, 1,
    )["episode"]
    cid = store.clips.create_clips_batch(ep["id"], [{"spans": [[0, 24000], [48000, 96000]], "layer": "vocal"}])[0]["clip_id"]
    store.clips.confirm_text_and_review(cid, "なるほど、そういうことか。", "keep")

    rec = create_export_record(store, {"sample_rate": 48000, "channels": 1, "bit_depth": 16, "audio_only": False, "include_purified": True, "speaker_name": "yuko"})
    rep = execute_export(store, rec["id"], tmp_path / "exports", episodes_root)
    assert rep["counts"]["exported"] == 1
    out_dir = tmp_path / "exports" / rec["id"]
    assert (out_dir / "gptsovits_all.list").is_file()
    assert (out_dir / "sbv2" / "yuko" / "esd.list").is_file()


def test_proxy_video_generation(tmp_path: Path):
    ff = find_binary("ffmpeg")
    assert ff
    mkv = tmp_path / "ep01.mkv"
    run_cmd([
        ff, "-y", "-f", "lavfi", "-i", "color=c=0x443366:s=1280x720:r=24:d=2.0",
        "-f", "lavfi", "-i", "sine=f=440:r=48000:d=2.0",
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "flac", str(mkv),
    ])
    fp = hashlib.sha256(mkv.read_bytes()).hexdigest()
    res = ensure_proxy_video(mkv, fp, tmp_path / "episodes", height=540, prefer_gpu=True)
    proxy = Path(res["path"])
    assert proxy.is_file()
    assert proxy.stat().st_size > 1000
