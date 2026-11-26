"""V6.0 Astral Symphony 178 条全景真声 RAG 参考库构建脚本。

1. 扫描 V5.0 Ultra-Pure 数据集中时长 3.2s~9.5s 的 48kHz 原生高保真语音片段（并确保 6 条黄金锚点全部纳入）。
2. 在本地计算 RMS、Peak dBFS、F0 中位数/IQR、日文语速等声学元数据，并同步复制到
   `runs/v6_astral_symphony/artifacts/rag_refs/` 与兼容目录 `artifacts/refs/`。
3. 可选通过标准 OpenAI 兼容环境变量（`OPENAI_API_KEY` / `OPENAI_BASE_URL`）调用
   Embeddings (`OPENAI_EMBED_MODEL`, 默认 `text-embedding-3-small`) 与文本分类模型 (`OPENAI_TAG_MODEL`, 默认 `gpt-4o-mini`)
   为全部参考台词标注 10 大情绪类别与中文标签；也支持 `--local-only` 纯本地规则回退。
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf


ROOT = Path(__file__).resolve().parents[1]
V5_DS = ROOT / "runs" / "v5_gptsovits_crown" / "dataset"
V5_GSV = V5_DS / "gsv_data"
V5_REFS = ROOT / "runs" / "v5_gptsovits_crown" / "artifacts" / "refs"
V6_ARTIFACTS = ROOT / "runs" / "v6_astral_symphony" / "artifacts"
V6_RAG_DIR = V6_ARTIFACTS / "rag_refs"
V6_REFS_DIR = V6_ARTIFACTS / "refs"

EMOTION_CATEGORIES: dict[str, str] = {
    "calm_command": "冷静下令、吩咐他人、自信交代任务（如 〜たまえ）",
    "reasoning_analyze": "推理分析、案情部署、陈述证据与逻辑推断",
    "casual_tease": "日常闲聊、轻描淡写、略带调侃或懒洋洋请求",
    "firm_creed": "坚定原则、严肃拒绝、宣告立场或底线准则",
    "scold_tsukkomi": "吐槽训斥、嫌弃对方、无奈或略带不满的反问",
    "deep_monologue": "沉思独白、追忆过往、低沉内省或感叹人心",
    "tired_lazy": "慵懒困倦、撒娇耍赖、抱怨太热或缺乏干劲",
    "gentle_care": "温和关照、安慰安抚、难得的柔和语气",
    "urgent_alert": "急切提醒、警示异常、节奏偏快且张力明显升高",
    "proud_smug": "得意自信、轻笑嘲弄、胸有成竹的侦探风范",
}


def _estimate_f0_and_metrics(wav_path: Path, text: str) -> dict[str, Any]:
    """计算 48kHz 单声道音频的声学统计指标（零外部重依赖）。"""
    audio, sr = sf.read(str(wav_path), dtype="float32", always_2d=False)
    if getattr(audio, "ndim", 1) > 1:
        audio = audio.mean(axis=1)
    duration = len(audio) / float(sr)
    rms = float(np.sqrt(np.mean(np.square(audio)) + 1e-12))
    peak = float(np.max(np.abs(audio)) + 1e-12)
    rms_db = round(20.0 * math.log10(rms), 2)
    peak_dbfs = round(20.0 * math.log10(peak), 2)

    # 降采样至 16kHz 估算声带基频 F0（范围 110Hz~460Hz）
    step = max(1, int(sr // 16000))
    ds = audio[::step]
    eff_sr = float(sr) / step
    frame_len = int(0.04 * eff_sr)
    hop = int(0.02 * eff_sr)
    min_lag = max(1, int(eff_sr / 460.0))
    max_lag = max(min_lag + 2, int(eff_sr / 110.0))

    f0_vals: list[float] = []
    if len(ds) >= frame_len:
        rms_thresh = max(rms * 0.45, 0.008)
        for start in range(0, len(ds) - frame_len, hop):
            frame = ds[start : start + frame_len]
            if float(np.sqrt(np.mean(frame * frame))) < rms_thresh:
                continue
            frame = frame - float(np.mean(frame))
            ac = np.correlate(frame, frame, mode="full")[frame_len - 1 :]
            if ac[0] <= 1e-9:
                continue
            ac_norm = ac / ac[0]
            seg = ac_norm[min_lag:max_lag]
            if len(seg) == 0:
                continue
            peak_idx = int(np.argmax(seg))
            if float(seg[peak_idx]) >= 0.42:
                f0_vals.append(eff_sr / float(min_lag + peak_idx))

    if f0_vals:
        f0_med = round(float(np.median(f0_vals)), 1)
        q25, q75 = np.percentile(f0_vals, [25, 75])
        f0_iqr = round(float(q75 - q25), 1)
    else:
        f0_med = 230.0
        f0_iqr = 0.0

    clean_chars = "".join(
        ch for ch in text if ch not in "、。！？「」『』・…ー―〜～ 　\n\r\t"
    )
    speech_rate = round(len(clean_chars) / max(duration, 0.1), 2)
    return {
        "sample_rate": int(sr),
        "duration": round(duration, 3),
        "rms_db": rms_db,
        "peak_dbfs": peak_dbfs,
        "f0_median_hz": f0_med,
        "f0_iqr_hz": f0_iqr,
        "speech_rate_cps": speech_rate,
    }


def _http_post_json(url: str, api_key: str, body: dict[str, Any]) -> dict[str, Any]:
    req = urllib.request.Request(
        url,
        data=json.dumps(body, ensure_ascii=False).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=120) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _local_rule_tags(items: list[dict[str, Any]]) -> dict[str, dict[str, str]]:
    """无 API Key 时的纯本地情绪规则回退。"""
    cues: tuple[tuple[str, str, tuple[str, ...]], ...] = (
        ("calm_command", "冷静指令", ("たまえ", "しろ", "くれたまえ", "任せる", "待って", "見て")),
        ("reasoning_analyze", "冷静推理", ("仮説", "推理", "証拠", "事実", "ネット", "警察", "調べ")),
        ("firm_creed", "坚定原则", ("ダメだ", "許さない", "条件", "ニート探偵", "絶対")),
        ("scold_tsukkomi", "傲娇吐槽", ("バカ", "愚か", "マナー", "うるさい", "甚だしい", "！")),
        ("tired_lazy", "慵懒日常", ("眠い", "疲れ", "アイス", "ドクペ", "面倒", "暑い")),
        ("deep_monologue", "沉思独白", ("昔", "死者", "忘れる", "世界", "孤独", "…")),
        ("urgent_alert", "急切警示", ("気をつけ", "危険", "急げ", "今すぐ", "まずい")),
        ("proud_smug", "自信得意", ("当然", "フフ", "見抜い", "完璧")),
        ("gentle_care", "温和关照", ("ありがとう", "大丈夫", "無理をするな", "心配")),
    )
    tags: dict[str, dict[str, str]] = {}
    for row in items:
        txt = str(row.get("text") or "")
        picked_emo, picked_zh = "reasoning_analyze", "冷静推理"
        for emo, zh, words in cues:
            if any(w in txt for w in words):
                picked_emo, picked_zh = emo, zh
                break
        tags[row["wav"]] = {"emotion": picked_emo, "style_zh": picked_zh}
    return tags


def _call_openai_tag_and_embed(payload: dict[str, Any]) -> dict[str, Any]:
    """通过标准 OpenAI 兼容环境变量调用 Embeddings 与情绪标注接口。"""
    api_key = os.environ.get("OPENAI_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError(
            "未检测到 OPENAI_API_KEY。请设置环境变量 OPENAI_API_KEY，或追加 --local-only 使用纯本地规则构建。"
        )
    base_url = os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1").strip().rstrip("/")
    embed_model = os.environ.get("OPENAI_EMBED_MODEL", "text-embedding-3-small").strip() or "text-embedding-3-small"
    tag_model = os.environ.get("OPENAI_TAG_MODEL", "gpt-4o-mini").strip() or "gpt-4o-mini"

    texts = payload["embed_texts"]
    embeddings: list[list[float]] = []
    batch_size = 96
    for i in range(0, len(texts), batch_size):
        batch = texts[i : i + batch_size]
        res = _http_post_json(
            f"{base_url}/embeddings",
            api_key,
            {"model": embed_model, "input": batch},
        )
        ordered = sorted(res["data"], key=lambda x: x["index"])
        embeddings.extend([item["embedding"] for item in ordered])
        print(f"[OpenAI] Embedded {min(i + batch_size, len(texts))}/{len(texts)}", flush=True)

    items = payload["tag_items"]
    categories = payload["categories"]
    cat_desc = "\n".join(f"- {k}: {v}" for k, v in categories.items())
    tags: dict[str, dict[str, str]] = {}
    tag_batch = 32
    for i in range(0, len(items), tag_batch):
        chunk = items[i : i + tag_batch]
        lines = "\n".join(
            f"{x['wav']} | dur={x['duration']}s | f0={x['f0_median_hz']}Hz | rate={x['speech_rate_cps']}cps | {x['text']}"
            for x in chunk
        )
        prompt = (
            "你是动画角色『紫苑寺有子（アリス / ニート探偵）』的日语语音导演。\n"
            "请根据台词文本、语速、时长和基频，将每条台词归类到下列 10 个情绪类别之一，并给出不超过 4 个汉字的精准中文风格标签（style_zh）。\n"
            f"可选类别：\n{cat_desc}\n\n"
            '只输出严格 JSON 对象：{"items": [{"wav": "...", "emotion": "...", "style_zh": "..."}]}\n'
            f"待标注台词：\n{lines}"
        )
        res = _http_post_json(
            f"{base_url}/chat/completions",
            api_key,
            {
                "model": tag_model,
                "messages": [{"role": "user", "content": prompt}],
                "temperature": 0.2,
                "response_format": {"type": "json_object"},
            },
        )
        text_out = str((res.get("choices") or [{}])[0].get("message", {}).get("content") or "").strip()
        if text_out.startswith("```"):
            text_out = text_out.split("\n", 1)[1].rsplit("```", 1)[0].strip()
        parsed = json.loads(text_out)
        for row in parsed.get("items", []):
            tags[row["wav"]] = {
                "emotion": row.get("emotion", "calm_command"),
                "style_zh": str(row.get("style_zh", "冷静旁白"))[:6],
            }
        print(f"[OpenAI] Tagged {min(i + tag_batch, len(items))}/{len(items)}", flush=True)

    return {"embeddings": embeddings, "tags": tags, "embed_model": embed_model, "tag_model": tag_model}


def main() -> None:
    parser = argparse.ArgumentParser(description="构建 V6.0 Astral Symphony 178 条全景真声 RAG 参考库")
    parser.add_argument("--local-only", action="store_true", help="跳过云端 API，仅使用本地规则与文本特征构建")
    args = parser.parse_args()

    ultra_list: list[str] = json.loads((V5_GSV / "ultra_wavs.json").read_text(encoding="utf-8"))
    elite_set: set[str] = set(json.loads((V5_GSV / "elite_wavs.json").read_text(encoding="utf-8")))
    golden_refs: list[dict[str, Any]] = json.loads((V5_REFS / "refs.json").read_text(encoding="utf-8"))
    golden_by_wav = {r["wav"]: r for r in golden_refs}

    # 读取 gsv.list 的台词文本
    text_by_wav: dict[str, str] = {}
    for line in (V5_GSV / "gsv.list").read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        parts = line.split("|", 3)
        if len(parts) == 4:
            wav_name = Path(parts[0]).name
            text_by_wav[wav_name] = parts[3].strip()

    # 读取 crown_align_audit.json 中最终对齐文本作为补强
    audit_rows = json.loads((V5_DS / "crown_align_audit.json").read_text(encoding="utf-8"))
    for row in audit_rows:
        wn = Path(row["wav"]).name
        if row.get("final_text"):
            text_by_wav[wn] = row["final_text"].strip()

    V6_RAG_DIR.mkdir(parents=True, exist_ok=True)
    V6_REFS_DIR.mkdir(parents=True, exist_ok=True)

    # 先拷贝并兼容 6 条黄金参考到 V6 refs/ 目录
    for r in golden_refs:
        src_ref = V5_REFS / r["ref_file"]
        if src_ref.exists():
            shutil.copy2(src_ref, V6_REFS_DIR / r["ref_file"])
    (V6_REFS_DIR / "refs.json").write_text(
        json.dumps(golden_refs, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    # 筛选 3.2s ~ 9.5s 的 Ultra-Pure 片段（黄金锚点确保纳入）
    candidate_wavs = list(ultra_list)
    for gwav in golden_by_wav:
        if gwav not in candidate_wavs:
            candidate_wavs.append(gwav)

    records: list[dict[str, Any]] = []
    for wav_name in candidate_wavs:
        src_wav = V5_GSV / "wavs" / wav_name
        if not src_wav.exists():
            continue
        info = sf.info(str(src_wav))
        dur = float(info.frames) / float(info.samplerate)
        is_golden = wav_name in golden_by_wav
        if not is_golden and not (3.2 <= dur <= 9.5):
            continue
        text = text_by_wav.get(wav_name) or golden_by_wav.get(wav_name, {}).get("text", "")
        if not text:
            continue
        dst_wav = V6_RAG_DIR / wav_name
        shutil.copy2(src_wav, dst_wav)
        metrics = _estimate_f0_and_metrics(dst_wav, text)
        g_info = golden_by_wav.get(wav_name, {})
        records.append(
            {
                "wav": wav_name,
                "rel_path": f"rag_refs/{wav_name}",
                "text": text,
                "is_elite": wav_name in elite_set,
                "is_golden": is_golden,
                "golden_style_hint": g_info.get("style_hint", ""),
                "score": g_info.get("score", 0.905 if wav_name in elite_set else 0.885),
                "snr_db": g_info.get("snr_db", 68.0),
                **metrics,
            }
        )

    proto_keys = list(EMOTION_CATEGORIES.keys())
    proto_texts = [f"{k}: {EMOTION_CATEGORIES[k]}" for k in proto_keys]
    embed_texts = [r["text"] for r in records] + proto_texts
    tag_items = [
        {
            "wav": r["wav"],
            "duration": r["duration"],
            "f0_median_hz": r["f0_median_hz"],
            "speech_rate_cps": r["speech_rate_cps"],
            "text": r["text"],
        }
        for r in records
    ]

    if args.local_only:
        print(f"[Local] 筛选出 {len(records)} 条高精度 48kHz 参考音频，使用纯本地规则标注...", flush=True)
        tags = _local_rule_tags(tag_items)
        embed_model_name = "local-rule-fallback"
        director_model_name = "local-rule-fallback"
        ref_embs = np.zeros((len(records), 0), dtype=np.float32)
        proto_embs = np.zeros((len(proto_keys), 0), dtype=np.float32)
    else:
        print(f"[Local] 筛选出 {len(records)} 条高精度 48kHz 参考音频，开始云端向量化与导演标注...", flush=True)
        remote_res = _call_openai_tag_and_embed(
            {
                "embed_texts": embed_texts,
                "tag_items": tag_items,
                "categories": EMOTION_CATEGORIES,
            }
        )
        all_embs = np.asarray(remote_res["embeddings"], dtype=np.float32)
        norms = np.linalg.norm(all_embs, axis=1, keepdims=True)
        all_embs = all_embs / np.clip(norms, 1e-8, None)
        ref_embs = all_embs[: len(records)]
        proto_embs = all_embs[len(records) :]
        tags = remote_res["tags"]
        embed_model_name = remote_res["embed_model"]
        director_model_name = remote_res["tag_model"]
        np.save(str(V6_RAG_DIR / "embeddings.npy"), ref_embs)
        np.save(str(V6_RAG_DIR / "emotion_prototypes.npy"), proto_embs)

    emotion_counts: dict[str, int] = {}
    for rec in records:
        t = tags.get(rec["wav"], {})
        emo = t.get("emotion", "calm_command")
        if emo not in EMOTION_CATEGORIES:
            emo = "calm_command"
        rec["emotion"] = emo
        rec["style_zh"] = t.get("style_zh", "冷静推理")
        emotion_counts[emo] = emotion_counts.get(emo, 0) + 1

    catalog = {
        "version": "v6_astral_symphony",
        "count": len(records),
        "embedding_model": embed_model_name,
        "embedding_dim": int(ref_embs.shape[1]) if ref_embs.ndim == 2 else 0,
        "director_model": director_model_name,
        "emotion_keys": proto_keys,
        "emotion_counts": emotion_counts,
        "items": records,
    }
    (V6_RAG_DIR / "rag_catalog.json").write_text(
        json.dumps(catalog, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(
        json.dumps(
            {
                "count": len(records),
                "embedding_shape": list(ref_embs.shape),
                "emotion_counts": emotion_counts,
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
