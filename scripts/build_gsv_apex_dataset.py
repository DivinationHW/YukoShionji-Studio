# -*- coding: utf-8 -*-
"""构建 V4.5 Apex 增强只读训练数据包（446 全量 + ~324 黄金子集标注 + 6 路完整句参考音）。

严格遵守只读规范：仅以 ?mode=ro 访问 data/workspace/studio.db，输出至 runs/v4_gptsovits_apex/dataset/。
"""
from __future__ import annotations

import argparse
import json
import shutil
import sqlite3
import sys
import tarfile
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))
SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from app.media.edl_stream import render_export_wav  # noqa: E402
from app.media.episode_assets import episode_asset_paths  # noqa: E402
from prepare_sbv2_trial import _pcm_sha256, sanitize_jp_transcript  # noqa: E402

TARGET_GOLDEN_REFS: list[tuple[str, str, str]] = [
    ("e9ed2eff", "ref_01_command_calm.wav", "command_calm"),
    ("255f656b", "ref_02_reasoning_deploy.wav", "reasoning_deploy"),
    ("c3d1d520", "ref_03_casual_request.wav", "casual_request"),
    ("c8d0bc7b", "ref_04_firm_creed.wav", "firm_creed"),
    ("3f97c8c0", "ref_05_scold_tsukkomi.wav", "scold_tsukkomi"),
    ("29888191", "ref_06_deep_monologue.wav", "deep_monologue"),
]


def build_apex_dataset(
    db_path: Path,
    out_dir: Path,
    speaker: str = "shionji_yuko",
    elite_min_score: float = 0.835,
    elite_min_snr: float = 45.0,
) -> dict[str, Any]:
    """只读读取 studio.db kept 语料，导出全量 48kHz WAV、Elite 子集清单与 6 路黄金参考音。"""
    if not db_path.is_file():
        raise FileNotFoundError(f"未找到数据库文件：{db_path}")

    uri = f"file:{db_path.resolve().as_posix()}?mode=ro"
    con = sqlite3.connect(uri, uri=True)
    con.row_factory = sqlite3.Row
    try:
        rev_row = con.execute("SELECT value FROM meta WHERE key='reference_revision'").fetchone()
        ref_rev = int(json.loads(rev_row["value"])) if rev_row else 1
        rows = con.execute(
            """
            SELECT
                c.id AS clip_id,
                c.episode_id,
                ep.name AS source_name,
                ep.fingerprint AS ep_fp,
                ep.audio_sr AS sample_rate,
                c.spans_json,
                c.sample_count,
                c.layer,
                c.override_path,
                c.purity_json,
                s.score,
                t.content AS text_content
            FROM clips c
            JOIN episodes ep ON ep.id = c.episode_id
            LEFT JOIN clip_scores s ON s.clip_id = c.id AND s.reference_revision = ?
            LEFT JOIN clip_texts t ON t.id = c.active_text_id
            WHERE c.archived = 0 AND c.audio_status = 'keep'
            ORDER BY ep.name ASC, c.start_sample ASC
            """,
            [ref_rev],
        ).fetchall()
    finally:
        con.close()

    episodes_root = db_path.parent / "episodes"
    pkg_root = out_dir / "gsv_data"
    wav_dir = pkg_root / "wavs"
    refs_dir = pkg_root / "refs"
    if pkg_root.exists():
        shutil.rmtree(pkg_root)
    wav_dir.mkdir(parents=True, exist_ok=True)
    refs_dir.mkdir(parents=True, exist_ok=True)

    seen_hashes: set[str] = set()
    list_lines: list[str] = []
    kept_records: list[dict[str, Any]] = []
    elite_wavs: list[str] = []
    skipped: dict[str, int] = {}

    def bump(reason: str) -> None:
        skipped[reason] = skipped.get(reason, 0) + 1

    for r in rows:
        dur = float(r["sample_count"]) / max(1, int(r["sample_rate"]))
        ep_paths = episode_asset_paths(episodes_root, r["ep_fp"])
        layer = r["layer"] or "vocal"
        target_spans: list[list[int]] | None = json.loads(r["spans_json"])
        if layer == "override" and r["override_path"] and Path(r["override_path"]).is_file():
            src_wav = Path(r["override_path"])
            target_spans = None
        elif layer == "ost_clean" and ep_paths["ost_clean"].is_file():
            src_wav = ep_paths["ost_clean"]
        elif layer in ("ost_clean", "vocal") and ep_paths["vocal"].is_file():
            src_wav = ep_paths["vocal"]
        elif ep_paths["raw"].is_file():
            src_wav = ep_paths["raw"]
        else:
            bump("missing_episode_master")
            continue

        clean_txt, reason = sanitize_jp_transcript(r["text_content"])
        if reason or not clean_txt:
            bump(reason or "invalid_text")
            continue

        idx = len(list_lines) + 1
        wav_name = f"{idx:06d}.wav"
        dst_wav = wav_dir / wav_name
        render_export_wav(src_wav, target_spans, dst_wav, target_rate=48000, target_channels=1, bit_depth=16)

        pcm_hash = _pcm_sha256(dst_wav)
        if pcm_hash in seen_hashes:
            dst_wav.unlink(missing_ok=True)
            bump("duplicate_pcm")
            continue
        seen_hashes.add(pcm_hash)

        pj = json.loads(r["purity_json"] or "{}")
        score = float(r["score"]) if r["score"] is not None else 0.0
        snr_db = float(pj.get("snr_db", 0.0))
        grade = str(pj.get("grade") or "")

        is_elite = (grade == "clean") and (score >= elite_min_score) and (snr_db >= elite_min_snr)
        if is_elite:
            elite_wavs.append(wav_name)

        list_lines.append(f"wavs/{wav_name}|{speaker}|JA|{clean_txt}")
        kept_records.append({
            "wav": wav_name,
            "clip_id": r["clip_id"],
            "source_name": r["source_name"],
            "layer": layer,
            "grade": grade,
            "score": round(score, 4),
            "snr_db": round(snr_db, 2),
            "duration": round(dur, 3),
            "is_elite": is_elite,
            "text": clean_txt,
        })

    if not kept_records:
        raise RuntimeError(f"未导出一份有效样本: {skipped}")

    # 精确挑选 6 条黄金完整句参考音
    golden_refs: list[dict[str, Any]] = []
    for prefix, ref_fname, style_hint in TARGET_GOLDEN_REFS:
        matches = [rec for rec in kept_records if rec["clip_id"].startswith(prefix)]
        if not matches:
            raise RuntimeError(f"未在 keep 集中找到指定黄金参考音前缀: {prefix} ({ref_fname})")
        chosen = max(matches, key=lambda x: x["score"])
        if not (3.2 <= chosen["duration"] <= 9.8):
            raise RuntimeError(f"参考音时长越界 (GPT-SoVITS 要求 3~10s): {chosen}")
        shutil.copy2(wav_dir / chosen["wav"], refs_dir / ref_fname)
        golden_refs.append({
            **chosen,
            "style_hint": style_hint,
            "ref_file": ref_fname,
        })

    (pkg_root / "gsv.list").write_text("\n".join(list_lines) + "\n", encoding="utf-8")
    (pkg_root / "elite_wavs.json").write_text(json.dumps(elite_wavs, ensure_ascii=False, indent=2), encoding="utf-8")
    (refs_dir / "refs.json").write_text(json.dumps(golden_refs, ensure_ascii=False, indent=2), encoding="utf-8")

    tar_path = out_dir / "gsv_apex_dataset.tar.gz"
    with tarfile.open(tar_path, "w:gz") as tf:
        tf.add(pkg_root, arcname="gsv_data")

    total_sec = sum(x["duration"] for x in kept_records)
    elite_sec = sum(x["duration"] for x in kept_records if x["is_elite"])
    summary = {
        "speaker": speaker,
        "full_count": len(kept_records),
        "full_duration_min": round(total_sec / 60.0, 2),
        "elite_count": len(elite_wavs),
        "elite_duration_min": round(elite_sec / 60.0, 2),
        "elite_criteria": {"grade": "clean", "min_score": elite_min_score, "min_snr_db": elite_min_snr},
        "golden_refs_count": len(golden_refs),
        "golden_refs": [{"ref_file": g["ref_file"], "wav": g["wav"], "score": g["score"], "snr_db": g["snr_db"], "duration": g["duration"]} for g in golden_refs],
        "skipped_counts": skipped,
        "tar_path": str(tar_path.resolve()),
        "tar_size_mb": round(tar_path.stat().st_size / 1048576, 2),
    }
    (out_dir / "apex_dataset_manifest.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="构建 V4.5 Apex 增强 GPT-SoVITS 数据包")
    parser.add_argument("--db-path", type=Path, default=ROOT_DIR / "data" / "workspace" / "studio.db")
    parser.add_argument("--out-dir", type=Path, default=ROOT_DIR / "runs" / "v4_gptsovits_apex" / "dataset")
    parser.add_argument("--speaker", type=str, default="shionji_yuko")
    parser.add_argument("--elite-min-score", type=float, default=0.835)
    parser.add_argument("--elite-min-snr", type=float, default=45.0)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    res = build_apex_dataset(
        db_path=args.db_path.resolve(),
        out_dir=args.out_dir.resolve(),
        speaker=args.speaker,
        elite_min_score=args.elite_min_score,
        elite_min_snr=args.elite_min_snr,
    )
    print(json.dumps(res, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
