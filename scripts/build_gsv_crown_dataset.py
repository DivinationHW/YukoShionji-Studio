# -*- coding: utf-8 -*-
"""V5.0 Nocturne Crown 数据集构建器：声学静音谷 + OpenAI 兼容双通道气口标点对齐 + 三层纯净切分。

安全与数据红线：
1. 仅以只读方式 (?mode=ro) 查询 studio.db，绝不修改原数据库或旧 runs/ 目录。
2. 通过标准环境变量 `OPENAI_API_KEY` / `OPENAI_BASE_URL` 调用音频听写与文本对齐模型，严禁任何明文密钥落盘。
3. 强制零改字数学门控：仅允许增删 `、`，汉字/假名/句末标点有任何差异一律自动拒绝并保留原句。
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import re
import shutil
import sqlite3
import sys
import tarfile
import urllib.request
import uuid
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

ROOT_DIR = Path(__file__).resolve().parent.parent
SCRIPT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from build_gsv_apex_dataset import TARGET_GOLDEN_REFS, build_apex_dataset  # noqa: E402
from app.engines.models import ModelEngine  # noqa: E402
from app.media.edl_stream import load_16k_mono_from_file  # noqa: E402


def _attach_local_word_gaps(candidates: list[dict[str, Any]], crown_pkg: Path) -> None:
    """利用本机 GPU Whisper large-v3 一次性提取词级停顿间隙（秒级完成）。"""
    engine = ModelEngine(ROOT_DIR / "data" / "models", ROOT_DIR / "data" / "workspace" / "cache")
    try:
        model = engine._get_whisper("cuda")
        for item in candidates:
            samples = load_16k_mono_from_file(crown_pkg / item["wav"])
            segs_iter, _ = model.transcribe(
                samples,
                language="ja",
                task="transcribe",
                beam_size=5,
                condition_on_previous_text=False,
                vad_filter=False,
                word_timestamps=True,
            )
            words = []
            seg_texts = []
            for seg in segs_iter:
                seg_texts.append(seg.text)
                for w in getattr(seg, "words", None) or []:
                    words.append({"word": w.word, "start": float(w.start), "end": float(w.end)})
            gaps = []
            for i in range(1, len(words)):
                gap_ms = round((words[i]["start"] - words[i - 1]["end"]) * 1000)
                if gap_ms >= 90:
                    gaps.append({
                        "after": words[i - 1]["word"].strip(),
                        "before": words[i]["word"].strip(),
                        "gap_ms": gap_ms,
                        "t": f"{words[i-1]['end']:.2f}s->{words[i]['start']:.2f}s",
                    })
            item["word_gaps"] = gaps
            item["local_whisper"] = "".join(seg_texts).strip()
    finally:
        engine.unload_whisper()


def _analyze_pauses(wav_path: Path) -> dict[str, Any]:
    """计算 10ms 帧能量包络，提取有效语音内部静音停顿区间与最大静音时长。"""
    arr, sr = sf.read(str(wav_path), dtype="float32", always_2d=False)
    if arr.ndim > 1:
        arr = arr.mean(axis=1)
    hop = max(1, int(sr * 0.01))  # 10ms
    n = len(arr) // hop
    if n < 30:
        return {"pauses": [], "max_pause_ms": 0, "duration_sec": round(len(arr) / float(sr), 3)}
    rms = np.sqrt(np.mean(arr[: n * hop].reshape(n, hop) ** 2, axis=1))
    active = np.where(rms > 0.008)[0]
    if len(active) < 20:
        return {"pauses": [], "max_pause_ms": 0, "duration_sec": round(len(arr) / float(sr), 3)}

    start_idx = int(active[0]) + 10
    end_idx = int(active[-1]) - 10
    if end_idx <= start_idx + 10:
        return {"pauses": [], "max_pause_ms": 0, "duration_sec": round(len(arr) / float(sr), 3)}

    mid = rms[start_idx:end_idx]
    is_sil = mid < 0.0045
    pauses: list[dict[str, float | int]] = []
    run_start: int | None = None
    for idx, flag in enumerate(is_sil):
        if flag and run_start is None:
            run_start = idx
        elif not flag and run_start is not None:
            dur_frames = idx - run_start
            if dur_frames >= 10:  # >= 100ms
                pauses.append({
                    "start_sec": round((start_idx + run_start) * 0.01, 2),
                    "end_sec": round((start_idx + idx) * 0.01, 2),
                    "ms": int(dur_frames * 10),
                })
            run_start = None
    if run_start is not None:
        dur_frames = len(is_sil) - run_start
        if dur_frames >= 10:
            pauses.append({
                "start_sec": round((start_idx + run_start) * 0.01, 2),
                "end_sec": round((start_idx + len(is_sil)) * 0.01, 2),
                "ms": int(dur_frames * 10),
            })

    # 计算句内任意连续静音的最大帧数（即便小于 100ms，用于检测伪逗号）
    max_raw_frames = 0
    cur = 0
    for flag in is_sil:
        cur = cur + 1 if flag else 0
        if cur > max_raw_frames:
            max_raw_frames = cur
    return {
        "pauses": pauses,
        "max_pause_ms": int(max_raw_frames * 10),
        "duration_sec": round(len(arr) / float(sr), 3),
    }


def _multipart_oai_transcribe(
    wav_bytes: bytes,
    filename: str,
    api_key: str,
    base_url: str,
    transcribe_model: str,
) -> str:
    boundary = f"----CrownBoundary{uuid.uuid4().hex}"
    parts = []
    for name, val in (
        ("model", transcribe_model),
        ("language", "ja"),
        ("response_format", "json"),
    ):
        parts.append(
            f'--{boundary}\r\nContent-Disposition: form-data; name="{name}"\r\n\r\n{val}\r\n'.encode("utf-8")
        )
    parts.append(
        (
            f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="{filename}"\r\n'
            "Content-Type: audio/wav\r\n\r\n"
        ).encode("utf-8")
        + wav_bytes
        + f"\r\n--{boundary}--\r\n".encode("utf-8")
    )
    body = b"".join(parts)
    req = urllib.request.Request(
        f"{base_url}/audio/transcriptions",
        data=body,
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": f"multipart/form-data; boundary={boundary}",
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=45) as resp:
        return str(json.loads(resp.read().decode("utf-8")).get("text") or "").strip()


def _call_oai_align(
    item: dict[str, Any],
    oai_transcript: str,
    api_key: str,
    base_url: str,
    align_model: str,
) -> dict[str, Any]:
    pauses = item["pauses"]
    gaps = item.get("word_gaps") or []

    prompt = (
        "你是日语 TTS 声学文本标点对齐专家。请结合音频实测物理静音谷、本地 Whisper large-v3 词级停顿间隙，"
        "以及高精听写参照，决定是否对原精校台词增补或删去句内读点「、」，"
        "使停顿标点严格贴合声优真实呼吸节奏。\n"
        "【铁律】\n"
        "1. 绝对禁止修改任何汉字、平假名、片假名、数字、感叹词或句末标点（。！？…）。只允许添加或删除全角「、」。\n"
        "2. 仅当物理静音谷或词间隙明显 >= 160ms（存在清晰呼吸换气），且原句该处没有任何标点时，才可在对应语义边界插入「、」。\n"
        "3. 仅当原句中存在「、」但整句内部最大静音谷 <= 45ms（说话人一口气连读无停顿），才可删除该处伪「、」（但呼语如『ナルミ、』『ねえ、』若确有语调转折可保留）。\n"
        "4. 若无需改动，aligned_text 必须逐字等于原台词。\n"
        '5. 只输出严格 JSON 对象：{"aligned_text": "...", "action": "keep|add_comma|remove_comma", "note": "简短理由"}\n\n'
        f"原精校台词：{item['text']}\n"
        f"听写参照：{oai_transcript}\n"
        f"声学静音谷 (>=100ms)：{json.dumps(pauses, ensure_ascii=False)}\n"
        f"整句内部最大静音：{item['max_pause_ms']} ms（总时长 {item['duration_sec']}s）\n"
        f"Whisper large-v3 词级停顿间隙：{json.dumps(gaps, ensure_ascii=False)}\n"
    )
    payload = {
        "model": align_model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.1,
        "response_format": {"type": "json_object"},
    }
    req = urllib.request.Request(
        f"{base_url}/chat/completions",
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=60) as resp:
        raw = json.loads(resp.read().decode("utf-8"))
    txt = str((raw.get("choices") or [{}])[0].get("message", {}).get("content") or "").strip()
    m = re.search(r"\{.*\}", txt, re.DOTALL)
    return json.loads(m.group(0)) if m else {"aligned_text": item["text"], "action": "keep", "note": "parse_fallback"}


def _run_openai_align_batch(candidates: list[dict[str, Any]], crown_pkg: Path) -> list[dict[str, Any]]:
    api_key = os.environ.get("OPENAI_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("未检测到 OPENAI_API_KEY，请设置环境变量或传入 --skip-openai-align")
    base_url = os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1").strip().rstrip("/")
    transcribe_model = os.environ.get("OPENAI_TRANSCRIBE_MODEL", "gpt-4o-transcribe").strip() or "gpt-4o-transcribe"
    align_model = os.environ.get("OPENAI_ALIGN_MODEL", "gpt-4o-mini").strip() or "gpt-4o-mini"

    def process_one(item: dict[str, Any]) -> dict[str, Any]:
        wav_file = crown_pkg / item["wav"]
        try:
            oai_txt = _multipart_oai_transcribe(
                wav_file.read_bytes(), wav_file.name, api_key, base_url, transcribe_model
            )
            gpt_res = _call_oai_align(item, oai_txt, api_key, base_url, align_model)
            return {
                "wav": item["wav"],
                "orig_text": item["text"],
                "oai_transcript": oai_txt,
                "aligned_text": str(gpt_res.get("aligned_text") or item["text"]).strip(),
                "action": gpt_res.get("action", "keep"),
                "note": gpt_res.get("note", ""),
                "error": None,
            }
        except Exception as exc:
            return {
                "wav": item["wav"],
                "orig_text": item["text"],
                "aligned_text": item["text"],
                "action": "keep",
                "note": "error_fallback",
                "error": str(exc),
            }

    results: list[dict[str, Any]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
        for res in pool.map(process_one, candidates):
            results.append(res)
    return results


def _zero_char_diff_ok(orig_text: str, new_text: str) -> bool:
    """数学门控：剥离半/全角逗号与空白后，字符序列及句末符号必须 100% 全等。"""
    if not new_text or not orig_text:
        return False
    if ",," in new_text or "、、" in new_text or new_text.startswith(("、", "，", ",")):
        return False
    # 不允许篡改英文逗号成日文逗号之外的字符改动，统一规范半角逗号前检查原句是否不含 ASCII comma
    s_orig = re.sub(r"[、，,\s]", "", orig_text)
    s_new = re.sub(r"[、，,\s]", "", new_text)
    if s_orig != s_new:
        return False
    # 句末标点不得被替换为逗号
    if orig_text[-1] != new_text[-1]:
        return False
    return True


def build_crown_dataset(
    db_path: Path,
    apex_data_dir: Path,
    out_dir: Path,
    speaker: str = "shionji_yuko",
    skip_openai_align: bool = False,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    apex_pkg = apex_data_dir / "gsv_data"
    if not (apex_pkg / "gsv.list").is_file() or not (apex_pkg / "elite_wavs.json").is_file():
        print("[crown-data] 未发现 V4.5 Apex 基础包，先只读构建基础 WAV ...", flush=True)
        build_apex_dataset(db_path=db_path, out_dir=apex_data_dir, speaker=speaker)

    crown_pkg = out_dir / "gsv_data"
    if crown_pkg.exists():
        shutil.rmtree(crown_pkg)
    shutil.copytree(apex_pkg, crown_pkg)

    # 1. 从只读 studio.db 读取 side_mid_db / snr_db / grade / score 计算 Ultra-Pure (256条)
    uri = f"file:{db_path.resolve().as_posix()}?mode=ro"
    con = sqlite3.connect(uri, uri=True)
    con.row_factory = sqlite3.Row
    try:
        rev_row = con.execute("SELECT value FROM meta WHERE key='reference_revision'").fetchone()
        ref_rev = int(json.loads(rev_row["value"])) if rev_row else 1
        db_rows = con.execute(
            """
            SELECT c.id AS clip_id, c.purity_json, s.score
            FROM clips c
            LEFT JOIN clip_scores s ON s.clip_id = c.id AND s.reference_revision = ?
            WHERE c.archived = 0 AND c.audio_status = 'keep'
            """,
            [ref_rev],
        ).fetchall()
    finally:
        con.close()
    db_meta = {r["clip_id"]: (json.loads(r["purity_json"] or "{}"), float(r["score"] or 0.0)) for r in db_rows}

    apex_manifest_path = apex_data_dir / "apex_dataset_manifest.json"
    # 利用 gsv.list + refs.json 与只读顺序映射每个 wav 到 clip_id
    # 注：构建 gsv.list 时与 db_rows 同按 ep.name ASC, start_sample ASC；通过读取 studio.db 重建 wav->clip_id 精确映射
    con2 = sqlite3.connect(uri, uri=True)
    con2.row_factory = sqlite3.Row
    try:
        ordered_rows = con2.execute(
            """
            SELECT c.id AS clip_id, c.purity_json, s.score
            FROM clips c
            JOIN episodes ep ON ep.id = c.episode_id
            LEFT JOIN clip_scores s ON s.clip_id = c.id AND s.reference_revision = ?
            WHERE c.archived = 0 AND c.audio_status = 'keep'
            ORDER BY ep.name ASC, c.start_sample ASC
            """,
            [ref_rev],
        ).fetchall()
    finally:
        con2.close()

    # 若 apex 446 条完整无跳过，顺序 1:1；严谨起见，同时用 refs.json 校验并记录 ultra_wavs
    list_lines = [ln.strip() for ln in (crown_pkg / "gsv.list").read_text(encoding="utf-8").splitlines() if ln.strip()]
    ultra_wavs: list[str] = []
    if len(ordered_rows) == len(list_lines):
        for ln, r in zip(list_lines, ordered_rows):
            rel_w = ln.split("|", 3)[0]
            wav_name = Path(rel_w).name
            pj = json.loads(r["purity_json"] or "{}")
            sc = float(r["score"] or 0.0)
            if (
                pj.get("grade") == "clean"
                and sc >= 0.855
                and float(pj.get("snr_db", 0.0)) >= 55.0
                and float(pj.get("side_mid_db", 0.0)) <= -35.0
            ):
                ultra_wavs.append(wav_name)
    else:
        raise RuntimeError(f"行数不匹配: list={len(list_lines)} vs db={len(ordered_rows)}")

    (crown_pkg / "ultra_wavs.json").write_text(json.dumps(ultra_wavs, ensure_ascii=False, indent=2), encoding="utf-8")
    elite_wavs = json.loads((crown_pkg / "elite_wavs.json").read_text(encoding="utf-8"))
    refs_meta = json.loads((crown_pkg / "refs" / "refs.json").read_text(encoding="utf-8"))
    ref_wav_names = {r["wav"] for r in refs_meta}

    # 2. 声学静音包络扫描，筛出有“呼吸气口与逗号失配”嫌疑的候选 + 6 条黄金参考音
    candidates: list[dict[str, Any]] = []
    entries: list[tuple[str, str, str, str]] = []
    for ln in list_lines:
        rel_w, spk, lang, txt = ln.split("|", 3)
        entries.append((rel_w, spk, lang, txt))
        info = _analyze_pauses(crown_pkg / rel_w)
        inner_punct = sum(1 for c in txt[:-1] if c in "、。！？…")
        long_pauses = [p for p in info["pauses"] if p["ms"] >= 140]
        is_unmarked = len(long_pauses) > inner_punct and len(long_pauses) >= 1
        is_fast_comma = ("、" in txt[:-1]) and info["max_pause_ms"] <= 45
        if is_unmarked or is_fast_comma or (Path(rel_w).name in ref_wav_names):
            candidates.append({
                "wav": rel_w,
                "text": txt,
                "reason_trigger": "ref" if Path(rel_w).name in ref_wav_names else ("unmarked_pause" if is_unmarked else "fast_comma"),
                **info,
            })

    print(
        f"[crown-data] 全量={len(entries)} | Elite={len(elite_wavs)} | Ultra-Pure={len(ultra_wavs)} | 气口标点送检={len(candidates)}",
        flush=True,
    )

    # 3. 本机 GPU 算词级时间戳后，通过标准 OpenAI 兼容接口执行听写与气口标点对齐
    align_map: dict[str, str] = {}
    audit_rows: list[dict[str, Any]] = []
    if not skip_openai_align and candidates:
        print(f"[crown-data] 正在使用本机 Whisper large-v3 提取 {len(candidates)} 条候选词级时间戳 ...", flush=True)
        _attach_local_word_gaps(candidates, crown_pkg)
        raw_results = _run_openai_align_batch(candidates, crown_pkg)

        accepted = 0
        rejected_gate = 0
        for r in raw_results:
            orig_t = r["orig_text"]
            new_t = r["aligned_text"].replace(",", "、").replace("，", "、")
            passed = _zero_char_diff_ok(orig_t, new_t)
            changed = passed and (new_t != orig_t)
            if not passed:
                rejected_gate += 1
                final_t = orig_t
            elif changed:
                accepted += 1
                final_t = new_t
                align_map[r["wav"]] = final_t
            else:
                final_t = orig_t
            audit_rows.append({**r, "gate_passed": passed, "applied": changed, "final_text": final_t})
        print(f"[crown-data] OpenAI 对齐门控完毕: 采纳修改={accepted}, 门控拦截={rejected_gate}", flush=True)

    # 4. 写出气口对齐后的 gsv.list 与 refs.json，并打包 tar.gz
    new_lines: list[str] = []
    for rel_w, spk, lang, txt in entries:
        final_txt = align_map.get(rel_w, txt)
        new_lines.append(f"{rel_w}|{spk}|{lang}|{final_txt}")
    (crown_pkg / "gsv.list").write_text("\n".join(new_lines) + "\n", encoding="utf-8")

    for ref_item in refs_meta:
        rel_w = f"wavs/{ref_item['wav']}"
        if rel_w in align_map:
            ref_item["text"] = align_map[rel_w]
    (crown_pkg / "refs" / "refs.json").write_text(json.dumps(refs_meta, ensure_ascii=False, indent=2), encoding="utf-8")

    tar_path = out_dir / "gsv_crown_dataset.tar.gz"
    with tarfile.open(tar_path, "w:gz") as tf:
        tf.add(crown_pkg, arcname="gsv_data")

    try:
        tar_rel = tar_path.resolve().relative_to(ROOT_DIR.resolve()).as_posix()
    except ValueError:
        tar_rel = tar_path.name

    summary = {
        "speaker": speaker,
        "full_count": len(new_lines),
        "elite_count": len(elite_wavs),
        "ultra_count": len(ultra_wavs),
        "candidates_checked": len(candidates),
        "comma_changes_applied": len(align_map),
        "golden_refs_count": len(refs_meta),
        "tar_path": tar_rel,
        "tar_size_mb": round(tar_path.stat().st_size / 1048576, 2),
    }
    (out_dir / "crown_align_audit.json").write_text(json.dumps(audit_rows, ensure_ascii=False, indent=2), encoding="utf-8")
    (out_dir / "crown_dataset_manifest.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="构建 V5.0 Nocturne Crown 三层气口对齐数据集")
    parser.add_argument("--db-path", type=Path, default=ROOT_DIR / "data" / "workspace" / "studio.db")
    parser.add_argument("--apex-data-dir", type=Path, default=ROOT_DIR / "runs" / "v4_gptsovits_apex" / "dataset")
    parser.add_argument("--out-dir", type=Path, default=ROOT_DIR / "runs" / "v5_gptsovits_crown" / "dataset")
    parser.add_argument("--speaker", type=str, default="shionji_yuko")
    parser.add_argument("--skip-openai-align", action="store_true")
    args = parser.parse_args()

    res = build_crown_dataset(
        db_path=args.db_path.resolve(),
        apex_data_dir=args.apex_data_dir.resolve(),
        out_dir=args.out_dir.resolve(),
        speaker=args.speaker,
        skip_openai_align=args.skip_openai_align,
    )
    print(json.dumps(res, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
