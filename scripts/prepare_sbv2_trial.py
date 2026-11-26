"""只读提取或从导出目录构建 Style-Bert-VITS2 训练数据包 (esd.list + 44.1kHz WAV + tar.gz)。

严格遵守数据安全红线：以只读 URI (?mode=ro) 访问 studio.db，绝不修改工作区状态。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import sqlite3
import sys
import tarfile
from pathlib import Path
from typing import Any

import soundfile as sf

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app.media.edl_stream import render_export_wav  # noqa: E402
from app.media.episode_assets import episode_asset_paths  # noqa: E402

STANDARD_EVAL_PROMPTS: list[tuple[str, str]] = [
    ("sample_01_greeting.wav", "私はアリス。ニート探偵だよ。よろしくね、ナルミ。"),
    ("sample_02_deduction.wav", "ふぅん、そういうことだったんだ。やっとパズルのピースが揃ったよ。"),
    ("sample_03_tsukkomi.wav", "ちょっと！勝手に部屋に入ってこないでって言ってるでしょ！"),
    ("sample_04_drpepper.wav", "ドクターペッパーとネギ抜きラーメン、ちゃんと買ってきてくれた？"),
    ("sample_05_creed.wav", "死者には代弁者が必要なんだ。それが探偵の役目だからね。"),
    (
        "sample_06_long_logic.wav",
        "あらかじめ神様のメモ帳に記されている事実に過ぎない。僕たちにできるのは、そこから失われた言葉を掘り起こすことだけだ。",
    ),
    (
        "sample_07_scold.wav",
        "まったく、この程度のことで僕の時間を空費させないでくれたまえ。少しは観察力を養ったらどうだい？",
    ),
    (
        "sample_08_whisper_calm.wav",
        "真の探偵は、俗人には理解されない仕事だからね。だから鳴海、君も覚悟を決めるんだ。",
    ),
]

KANA_RE = re.compile(r"[\u3040-\u309f\u30a0-\u30ff]")
REPEAT_LOOP_RE = re.compile(r"(.{2,10})\1{4,}")
HALLUCINATION_PHRASES = (
    "ご視聴ありがとうございました",
    "チャンネル登録",
    "高評価",
    "字幕",
    "subtitles",
    "amara.org",
    "thank you for watching",
)


def sanitize_jp_transcript(raw: str | None) -> tuple[str | None, str | None]:
    """清洗并校验日语训练台词；返回 (清洗后文本, 排除原因)。"""
    if not raw:
        return None, "empty_text"
    text = re.sub(r"\s+", " ", raw).strip()
    text = text.replace("|", " ").strip()
    # 消除 Whisper 在日文词间偶发插入的半角空格，保证 DeBERTa 与 OpenJTalk 分词连续
    text = re.sub(r"(?<=[\u3000-\u9fff\uff00-\uffef])\s+(?=[\u3000-\u9fff\uff00-\uffef])", "", text)
    if any(ch in text for ch in ("♪", "♫", "♬")):
        return None, "music_symbol"
    # 剥离常见括号音效标记后检查实质内容
    stripped = re.sub(r"[\(（\[【][^\)）\]】]{1,12}[\)）\]】]", "", text).strip()
    if len(stripped) < 2:
        return None, "too_short_text"
    if len(stripped) > 160:
        return None, "too_long_text"
    if not KANA_RE.search(stripped):
        return None, "no_japanese_kana"
    low = stripped.lower()
    if any(p in low for p in HALLUCINATION_PHRASES):
        return None, "whisper_hallucination"
    if REPEAT_LOOP_RE.search(stripped):
        return None, "repetition_loop"
    return stripped, None


def _pcm_sha256(wav_path: Path) -> str:
    h = hashlib.sha256()
    with sf.SoundFile(str(wav_path), "r") as f:
        while True:
            chunk = f.read(65536, dtype="int16", always_2d=True)
            if len(chunk) == 0:
                break
            h.update(chunk.tobytes())
    return h.hexdigest()


def build_from_export_dir(export_dir: Path, out_dir: Path, speaker: str) -> dict[str, Any]:
    """从工作台已生成的正式导出目录打包 Style-Bert-VITS2 归档。"""
    sbv2_src = export_dir / "sbv2" / speaker
    esd_src = sbv2_src / "esd.list"
    raw_src = sbv2_src / "raw"
    if not esd_src.is_file() or not raw_src.is_dir():
        raise FileNotFoundError(f"导出目录中未找到 sbv2/{speaker}/esd.list 或 raw/：{export_dir}")

    target_speaker_dir = out_dir / "Data" / speaker
    target_raw = target_speaker_dir / "raw"
    if target_speaker_dir.exists():
        shutil.rmtree(target_speaker_dir)
    target_raw.mkdir(parents=True, exist_ok=True)

    kept_lines: list[str] = []
    total_sec = 0.0
    for line in esd_src.read_text(encoding="utf-8").splitlines():
        parts = line.strip().split("|", 3)
        if len(parts) != 4:
            continue
        wav_name, _spk, lang, txt = parts
        clean_txt, reason = sanitize_jp_transcript(txt)
        src_wav = raw_src / wav_name
        if reason or not src_wav.is_file():
            continue
        dst_wav = target_raw / wav_name
        info = sf.info(str(src_wav))
        render_export_wav(src_wav, [[0, info.frames]], dst_wav, target_rate=44100, target_channels=1, bit_depth=16)
        total_sec += info.duration
        kept_lines.append(f"{wav_name}|{speaker}|{lang}|{clean_txt}")

    if not kept_lines:
        raise RuntimeError("清洗后无有效训练样本")

    (target_speaker_dir / "esd.list").write_text("\n".join(kept_lines) + "\n", encoding="utf-8")
    tar_path = out_dir / "sbv2_dataset.tar.gz"
    with tarfile.open(tar_path, "w:gz") as tf:
        tf.add(target_speaker_dir, arcname=speaker)

    manifest = {
        "mode": "export_dir",
        "speaker": speaker,
        "sample_count": len(kept_lines),
        "total_duration_sec": round(total_sec, 2),
        "total_duration_min": round(total_sec / 60.0, 2),
        "tar_path": str(tar_path.resolve()),
        "esd_path": str((target_speaker_dir / "esd.list").resolve()),
    }
    (out_dir / "dataset_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return manifest


def _select_gsv_references(records: list[dict[str, Any]], max_refs: int = 5) -> list[dict[str, Any]]:
    """从高声纹清晰样本中甄选代表不同语气的 3~5 条固定推理参考音频（4.5s~8.5s）。"""
    pool = [
        r
        for r in records
        if 4.5 <= float(r["duration"]) <= 8.5
        and r.get("layer") in ("ost_clean", "raw", "vocal")
        and (r.get("score") or 0.0) >= 0.85
    ]
    if len(pool) < max_refs:
        pool = [r for r in records if 3.0 <= float(r["duration"]) <= 9.5]

    # 按图层可信度与声纹相似度排序（优先 raw/ost_clean 且高声纹）
    layer_rank = {"raw": 3, "ost_clean": 2, "vocal": 1, "override": 1}
    sorted_pool = sorted(
        pool,
        key=lambda x: (layer_rank.get(x.get("layer", ""), 0), float(x.get("score") or 0.0)),
        reverse=True,
    )

    chosen: list[dict[str, Any]] = []
    seen_ids: set[str] = set()

    def pick_first(style_hint: str, pred) -> None:
        for item in sorted_pool:
            if item["clip_id"] not in seen_ids and pred(item):
                chosen.append({**item, "style_hint": style_hint})
                seen_ids.add(item["clip_id"])
                return

    pick_first("calm_statement", lambda r: "？" not in r["text"] and "！" not in r["text"] and r["text"].endswith("。"))
    pick_first("question_curious", lambda r: "？" in r["text"] or r["text"].endswith("かい？"))
    pick_first("energetic_exclaim", lambda r: "！" in r["text"])
    pick_first("reasoning_long", lambda r: float(r["duration"]) >= 6.5 and "、" in r["text"])
    for item in sorted_pool:
        if len(chosen) >= max_refs:
            break
        if item["clip_id"] not in seen_ids:
            chosen.append({**item, "style_hint": "high_similarity_general"})
            seen_ids.add(item["clip_id"])
    return chosen


def build_from_clean_db(
    db_path: Path,
    out_dir: Path,
    speaker: str = "shionji_yuko",
    grades: tuple[str, ...] = ("clean",),
    min_score: float = 0.70,
    min_duration: float = 1.2,
    max_duration: float = 14.0,
    only_kept: bool = False,
    output_format: str = "sbv2",
    no_duration_filter: bool = False,
) -> dict[str, Any]:
    """以纯只读模式从 studio.db 筛选样本，构建 SBV2 (44.1kHz) 或 GPT-SoVITS (48kHz) 数据集包。"""
    if not db_path.is_file():
        raise FileNotFoundError(f"未找到数据库文件：{db_path}")

    uri = f"file:{db_path.resolve().as_posix()}?mode=ro"
    con = sqlite3.connect(uri, uri=True)
    con.row_factory = sqlite3.Row
    try:
        rev_row = con.execute("SELECT value FROM meta WHERE key='reference_revision'").fetchone()
        ref_rev = int(json.loads(rev_row["value"])) if rev_row else 1
        base_select = """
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
        """
        if only_kept:
            rows = con.execute(
                base_select
                + " WHERE c.archived = 0 AND c.audio_status = 'keep' ORDER BY ep.name ASC, c.start_sample ASC",
                [ref_rev],
            ).fetchall()
        else:
            placeholders = ",".join("?" for _ in grades)
            rows = con.execute(
                base_select
                + f"""
                WHERE c.archived = 0
                  AND c.audio_status != 'reject'
                  AND json_extract(c.purity_json, '$.grade') IN ({placeholders})
                ORDER BY s.score DESC, c.id ASC
                """,
                [ref_rev, *grades],
            ).fetchall()
    finally:
        con.close()

    episodes_root = db_path.parent / "episodes"
    is_gsv = output_format == "gptsovits"
    target_rate = 48000 if is_gsv else 44100

    if is_gsv:
        pkg_root = out_dir / "gsv_data"
        wav_dir = pkg_root / "wavs"
        refs_dir = pkg_root / "refs"
        if pkg_root.exists():
            shutil.rmtree(pkg_root)
        wav_dir.mkdir(parents=True, exist_ok=True)
        refs_dir.mkdir(parents=True, exist_ok=True)
    else:
        pkg_root = out_dir / "Data" / speaker
        wav_dir = pkg_root / "raw"
        refs_dir = None
        if pkg_root.exists():
            shutil.rmtree(pkg_root)
        wav_dir.mkdir(parents=True, exist_ok=True)

    skipped: dict[str, int] = {}
    seen_hashes: set[str] = set()
    kept_records: list[dict[str, Any]] = []
    list_lines: list[str] = []

    def bump(reason: str) -> None:
        skipped[reason] = skipped.get(reason, 0) + 1

    for r in rows:
        score = r["score"]
        if not only_kept and (score is None or float(score) < min_score):
            bump("below_min_score")
            continue
        dur = float(r["sample_count"]) / max(1, int(r["sample_rate"]))
        if not no_duration_filter:
            if dur < min_duration:
                bump("too_short_audio")
                continue
            if dur > max_duration:
                bump("too_long_audio")
                continue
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
        render_export_wav(src_wav, target_spans, dst_wav, target_rate=target_rate, target_channels=1, bit_depth=16)

        pcm_hash = _pcm_sha256(dst_wav)
        if pcm_hash in seen_hashes:
            dst_wav.unlink(missing_ok=True)
            bump("duplicate_pcm")
            continue
        seen_hashes.add(pcm_hash)

        if is_gsv:
            list_lines.append(f"wavs/{wav_name}|{speaker}|JA|{clean_txt}")
        else:
            list_lines.append(f"{wav_name}|{speaker}|JP|{clean_txt}")
        kept_records.append({
            "wav": wav_name,
            "clip_id": r["clip_id"],
            "source_name": r["source_name"],
            "layer": layer,
            "score": round(float(score), 4) if score is not None else None,
            "duration": round(dur, 3),
            "text": clean_txt,
        })

    if not list_lines:
        raise RuntimeError(f"未筛出符合条件的训练样本（统计：{skipped}）")

    if is_gsv:
        list_path = pkg_root / "gsv.list"
        list_path.write_text("\n".join(list_lines) + "\n", encoding="utf-8")
        refs = _select_gsv_references(kept_records, max_refs=5)
        for idx_ref, ref in enumerate(refs, 1):
            ref_name = f"ref_{idx_ref:02d}_{ref['style_hint']}.wav"
            shutil.copy2(wav_dir / ref["wav"], refs_dir / ref_name)
            ref["ref_file"] = ref_name
        (refs_dir / "refs.json").write_text(json.dumps(refs, ensure_ascii=False, indent=2), encoding="utf-8")
        tar_path = out_dir / "gsv_dataset.tar.gz"
        with tarfile.open(tar_path, "w:gz") as tf:
            tf.add(pkg_root, arcname="gsv_data")
    else:
        list_path = pkg_root / "esd.list"
        list_path.write_text("\n".join(list_lines) + "\n", encoding="utf-8")
        tar_path = out_dir / "sbv2_dataset.tar.gz"
        with tarfile.open(tar_path, "w:gz") as tf:
            tf.add(pkg_root, arcname=speaker)

    total_sec = sum(item["duration"] for item in kept_records)
    scores = [item["score"] for item in kept_records if item["score"] is not None]
    manifest = {
        "mode": "readonly_studio_db",
        "format": output_format,
        "target_sample_rate": target_rate,
        "speaker": speaker,
        "filters": {
            "only_kept": bool(only_kept),
            "no_duration_filter": bool(no_duration_filter),
            "grades": list(grades),
            "min_score": min_score,
            "min_duration": None if no_duration_filter else min_duration,
            "max_duration": None if no_duration_filter else max_duration,
        },
        "sample_count": len(kept_records),
        "total_duration_sec": round(total_sec, 2),
        "total_duration_min": round(total_sec / 60.0, 2),
        "score_min": round(min(scores), 4) if scores else None,
        "score_median": round(sorted(scores)[len(scores) // 2], 4) if scores else None,
        "score_max": round(max(scores), 4) if scores else None,
        "skipped_counts": skipped,
        "tar_path": str(tar_path.resolve()),
        "list_path": str(list_path.resolve()),
        "samples_preview": kept_records[:10],
    }
    (out_dir / "dataset_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (out_dir / "selected_items.json").write_text(
        json.dumps(kept_records, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="构建 Style-Bert-VITS2 / GPT-SoVITS 只读训练数据包")
    parser.add_argument("--export-dir", type=Path, default=None, help="已导出的正式数据集目录")
    parser.add_argument(
        "--db-path",
        type=Path,
        default=ROOT_DIR / "data" / "workspace" / "studio.db",
        help="只读访问的 studio.db 路径",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=ROOT_DIR / "runs" / "sbv2_clean_trial" / "dataset",
        help="输出打包目录",
    )
    parser.add_argument("--speaker", type=str, default="shionji_yuko", help="角色说话人标识")
    parser.add_argument("--format", choices=["sbv2", "gptsovits"], default="sbv2", help="导出格式")
    parser.add_argument("--only-kept", action="store_true", help="仅打包人工标记为保留 (keep) 的全部样本，不限制纯净度与声纹门槛")
    parser.add_argument("--no-duration-filter", action="store_true", help="跳过最小/最大秒数截断，完全保留人工筛选结果")
    parser.add_argument("--grades", nargs="+", default=["clean"], help="纯净度等级过滤，默认 clean")
    parser.add_argument("--min-score", type=float, default=0.70, help="最低角色声纹相似度")
    parser.add_argument("--min-duration", type=float, default=1.2, help="最短片段秒数")
    parser.add_argument("--max-duration", type=float, default=14.0, help="最长片段秒数")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    if args.export_dir:
        res = build_from_export_dir(args.export_dir.resolve(), args.out_dir.resolve(), args.speaker)
    else:
        res = build_from_clean_db(
            db_path=args.db_path.resolve(),
            out_dir=args.out_dir.resolve(),
            speaker=args.speaker,
            grades=tuple(args.grades),
            min_score=args.min_score,
            min_duration=args.min_duration,
            max_duration=args.max_duration,
            only_kept=args.only_kept,
            output_format=args.format,
            no_duration_filter=args.no_duration_filter,
        )
    print(json.dumps({k: v for k, v in res.items() if k != "samples_preview"}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
