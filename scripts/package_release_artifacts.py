# -*- coding: utf-8 -*-
"""一键脱敏整理并打包四端发布离线资产至 release_staging/。

生成产物：
1. release_staging/google_drive_dataset/ + ShionjiYuko_Dataset_v6_48k_Sanitized.zip
   （私人 Google Drive 完整训练集归档：446条 48kHz WAV + 44.1kHz SBV2 + 178 RAG + 三层索引与校验和）
2. release_staging/hf_dataset/
   （HuggingFace 非商用 audiofolder 数据集：446条 48kHz FLAC + metadata.jsonl + splits/ + Dataset Card）
3. release_staging/hf_model/
   （HuggingFace Model 仓库：V6.0 Soup + 0.36MB BWE + 178 RAG + SBV2 e26_s1500 + 脱敏报告与图表）
4. release_staging/hf_space/showcase/
   （同步本地 GPU 预渲染试听素材与图表至 HF Space）

红线约束：绝不修改 studio.db、data/* 或 runs/* 任何原始文件。
"""
from __future__ import annotations

import csv
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import sqlite3
from typing import Any
import zipfile

import soundfile as sf

ROOT_DIR = Path(__file__).resolve().parent.parent
STAGING_DIR = ROOT_DIR / "release_staging"
SHOWCASE_SRC = STAGING_DIR / "showcase_cache"

V5_DS = ROOT_DIR / "runs" / "v5_gptsovits_crown" / "dataset"
V5_GSV = V5_DS / "gsv_data"
V4_SBV2_DS = ROOT_DIR / "runs" / "v4_sbv2_jp_extra" / "dataset" / "Data" / "shionji_yuko"
V4_SBV2_ART = ROOT_DIR / "runs" / "v4_sbv2_jp_extra" / "artifacts" / "model_assets" / "shionji_yuko"
V6_ART = ROOT_DIR / "runs" / "v6_astral_symphony" / "artifacts"
DB_PATH = ROOT_DIR / "data" / "workspace" / "studio.db"


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _anon_episode_tag(ep_name: str) -> str:
    m = re.search(r"\[(\d{2})\]", ep_name)
    if m:
        return f"ep{m.group(1)}"
    m2 = re.search(r"(\d{2})", ep_name)
    if m2:
        return f"ep{m2.group(1)}"
    return "ep00"


def _load_db_clip_metadata() -> list[dict[str, Any]]:
    """按 build_gsv_apex_dataset 的相同顺序只读读取 keep 片段元数据（脱敏 episode 名称）。"""
    uri = f"file:{DB_PATH.resolve().as_posix()}?mode=ro"
    con = sqlite3.connect(uri, uri=True)
    con.row_factory = sqlite3.Row
    try:
        rev_row = con.execute("SELECT value FROM meta WHERE key='reference_revision'").fetchone()
        ref_rev = int(json.loads(rev_row["value"])) if rev_row else 1
        rows = con.execute(
            """
            SELECT c.id AS clip_id, c.layer, c.sample_count, c.purity_json,
                   ep.name AS ep_name, s.score
            FROM clips c
            JOIN episodes ep ON ep.id = c.episode_id
            LEFT JOIN clip_scores s ON s.clip_id = c.id AND s.reference_revision = ?
            WHERE c.archived = 0 AND c.audio_status = 'keep'
            ORDER BY ep.name ASC, c.start_sample ASC
            """,
            [ref_rev],
        ).fetchall()
    finally:
        con.close()

    out: list[dict[str, Any]] = []
    for r in rows:
        pj = json.loads(r["purity_json"] or "{}")
        out.append({
            "clip_id": r["clip_id"],
            "episode": _anon_episode_tag(str(r["ep_name"] or "")),
            "layer": r["layer"] or "vocal",
            "duration_db_sec": round(float(r["sample_count"] or 0) / 48000.0, 3),
            "snr_db": round(float(pj.get("snr_db", 0.0)), 2),
            "speaker_sim": round(float(r["score"] or 0.0), 4),
            "grade": str(pj.get("grade") or "clean"),
        })
    return out


def _sanitize_refs_json(src_refs_json: Path) -> list[dict[str, Any]]:
    raw = json.loads(src_refs_json.read_text(encoding="utf-8"))
    cleaned: list[dict[str, Any]] = []
    for row in raw:
        item = {k: v for k, v in row.items() if k != "source_name"}
        item["episode"] = _anon_episode_tag(str(row.get("source_name") or ""))
        cleaned.append(item)
    return cleaned


def _sanitize_rag_catalog(src_catalog: Path) -> dict[str, Any]:
    raw = json.loads(src_catalog.read_text(encoding="utf-8"))
    raw["director_model"] = "curated_director"
    cleaned_items: list[dict[str, Any]] = []
    for it in raw.get("items", []):
        row = {k: v for k, v in it.items() if k != "source_name"}
        cleaned_items.append(row)
    raw["items"] = cleaned_items
    return raw


def _build_unified_records() -> tuple[list[dict[str, Any]], list[str], list[str], dict[str, dict[str, str]]]:
    gsv_lines = [
        ln.strip()
        for ln in (V5_GSV / "gsv.list").read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    elite_set = set(json.loads((V5_GSV / "elite_wavs.json").read_text(encoding="utf-8")))
    ultra_set = set(json.loads((V5_GSV / "ultra_wavs.json").read_text(encoding="utf-8")))

    audit_rows = json.loads((V5_DS / "crown_align_audit.json").read_text(encoding="utf-8"))
    aligned_changed = {Path(r["wav"]).name for r in audit_rows if r.get("applied")}

    rag_cat = _sanitize_rag_catalog(V6_ART / "rag_refs" / "rag_catalog.json")
    rag_emo_map = {
        it["wav"]: {"emotion": it.get("emotion", ""), "style_zh": it.get("style_zh", "")}
        for it in rag_cat.get("items", [])
    }

    db_rows = _load_db_clip_metadata()
    if len(db_rows) != len(gsv_lines):
        raise RuntimeError(f"DB keep 行数 ({len(db_rows)}) 与 gsv.list ({len(gsv_lines)}) 不一致")

    records: list[dict[str, Any]] = []
    for ln, db_meta in zip(gsv_lines, db_rows):
        rel_w, spk, lang, txt = ln.split("|", 3)
        wav_name = Path(rel_w).name
        wav_path = V5_GSV / "wavs" / wav_name
        info = sf.info(str(wav_path))
        dur = round(float(info.frames) / float(info.samplerate), 3)
        is_elite = wav_name in elite_set
        is_ultra = wav_name in ultra_set
        tier = "ultra_pure" if is_ultra else ("elite" if is_elite else "full")
        emo_info = rag_emo_map.get(wav_name, {})
        records.append({
            "id": Path(wav_name).stem,
            "wav_name": wav_name,
            "speaker": spk,
            "lang": lang,
            "text": txt,
            "duration_sec": dur,
            "sample_rate": int(info.samplerate),
            "tier": tier,
            "is_elite": is_elite,
            "is_ultra_pure": is_ultra,
            "snr_db": db_meta["snr_db"],
            "speaker_sim": db_meta["speaker_sim"],
            "layer": db_meta["layer"],
            "breath_aligned": wav_name in aligned_changed,
            "emotion": emo_info.get("emotion", ""),
            "style_zh": emo_info.get("style_zh", ""),
            "episode": db_meta["episode"],
        })

    return records, sorted(elite_set), sorted(ultra_set), rag_emo_map


def _package_google_drive(
    records: list[dict[str, Any]],
    elite_list: list[str],
    ultra_list: list[str],
) -> Path:
    gd_dir = STAGING_DIR / "google_drive_dataset"
    if gd_dir.exists():
        shutil.rmtree(gd_dir)
    gd_dir.mkdir(parents=True, exist_ok=True)

    # 1. 48kHz 原生 WAV (446条)
    wavs_out = gd_dir / "wavs_48k"
    shutil.copytree(V5_GSV / "wavs", wavs_out)

    # 2. GPT-SoVITS 48kHz 列表与脱敏参考音
    gsv_out = gd_dir / "gptsovits_48k"
    gsv_out.mkdir(parents=True, exist_ok=True)
    # 覆写为标准相对路径 wavs_48k/000001.wav 方便直接复用
    gsv_lines_norm = [
        f"wavs_48k/{r['wav_name']}|{r['speaker']}|{r['lang']}|{r['text']}"
        for r in records
    ]
    (gsv_out / "gsv.list").write_text("\n".join(gsv_lines_norm) + "\n", encoding="utf-8")
    (gsv_out / "elite_wavs.json").write_text(json.dumps(elite_list, ensure_ascii=False, indent=2), encoding="utf-8")
    (gsv_out / "ultra_wavs.json").write_text(json.dumps(ultra_list, ensure_ascii=False, indent=2), encoding="utf-8")
    shutil.copytree(V5_GSV / "refs", gsv_out / "refs")
    (gsv_out / "refs" / "refs.json").write_text(
        json.dumps(_sanitize_refs_json(V5_GSV / "refs" / "refs.json"), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    # 3. SBV2 44.1kHz 训练包
    sbv2_out = gd_dir / "sbv2_44k"
    shutil.copytree(V4_SBV2_DS, sbv2_out)

    # 4. 178 条全景真声 RAG 池（脱敏目录）
    rag_out = gd_dir / "rag_refs_178"
    shutil.copytree(V6_ART / "rag_refs", rag_out)
    (rag_out / "rag_catalog.json").write_text(
        json.dumps(_sanitize_rag_catalog(V6_ART / "rag_refs" / "rag_catalog.json"), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    # 5. metadata.jsonl & metadata.csv
    jsonl_lines = []
    for r in records:
        row = {
            "id": r["id"],
            "file_name": f"wavs_48k/{r['wav_name']}",
            "text": r["text"],
            "duration_sec": r["duration_sec"],
            "tier": r["tier"],
            "is_elite": r["is_elite"],
            "is_ultra_pure": r["is_ultra_pure"],
            "snr_db": r["snr_db"],
            "speaker_sim": r["speaker_sim"],
            "layer": r["layer"],
            "breath_aligned": r["breath_aligned"],
            "emotion": r["emotion"],
            "style_zh": r["style_zh"],
            "episode": r["episode"],
        }
        jsonl_lines.append(json.dumps(row, ensure_ascii=False))
    (gd_dir / "metadata.jsonl").write_text("\n".join(jsonl_lines) + "\n", encoding="utf-8")

    csv_fields = [
        "id", "file_name", "text", "duration_sec", "tier", "is_elite",
        "is_ultra_pure", "snr_db", "speaker_sim", "layer", "breath_aligned",
        "emotion", "style_zh", "episode",
    ]
    with (gd_dir / "metadata.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=csv_fields)
        writer.writeheader()
        for ln in jsonl_lines:
            writer.writerow(json.loads(ln))

    total_sec = round(sum(r["duration_sec"] for r in records), 2)
    readme_txt = (
        "# 紫苑寺有子（アリス）高纯净日语 TTS 完整训练集归档（V6.0 脱敏版）\n\n"
        f"- **总规模**：{len(records)} 条 / {total_sec} 秒（{round(total_sec / 60.0, 2)} 分钟）\n"
        f"- **三层子集**：Full={len(records)} | Elite={len(elite_list)} | Ultra-Pure={len(ultra_list)}\n"
        "- **目录说明**：\n"
        "  - `wavs_48k/`：48 kHz 16-bit PCM 无损单声道母带（供 GPT-SoVITS 与 YukoHiFiBWE 训练）\n"
        "  - `gptsovits_48k/`：`gsv.list`、分层清单与 6 路黄金参考锚点\n"
        "  - `sbv2_44k/`：44.1 kHz 重采样集与 `esd.list`（直接对接 Style-Bert-VITS2）\n"
        "  - `rag_refs_178/`：178 条全景真声情绪参考库与语义向量矩阵\n"
        "  - `metadata.jsonl` / `metadata.csv`：全量脱敏质量与情绪标注总表\n\n"
        "> 仅限个人存档与非商业学术研究，严禁用于任何商业用途。\n"
    )
    (gd_dir / "DATASET_README.md").write_text(readme_txt, encoding="utf-8")

    # 生成 SHA256SUMS.txt
    sums: list[str] = []
    for p in sorted(gd_dir.rglob("*")):
        if p.is_file() and p.name != "SHA256SUMS.txt":
            rel = p.relative_to(gd_dir).as_posix()
            sums.append(f"{_sha256_file(p)}  {rel}")
    (gd_dir / "SHA256SUMS.txt").write_text("\n".join(sums) + "\n", encoding="utf-8")

    # 打包成单一 ZIP 方便直接拖入 Google Drive
    zip_path = STAGING_DIR / "ShionjiYuko_Dataset_v6_48k_Sanitized.zip"
    if zip_path.exists():
        zip_path.unlink()
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for p in sorted(gd_dir.rglob("*")):
            if p.is_file():
                zf.write(p, arcname=p.relative_to(gd_dir).as_posix())
    print(f"[pkg] Google Drive 归档完成: {zip_path.name} ({round(zip_path.stat().st_size / 1048576, 2)} MB)", flush=True)
    return zip_path


def _package_hf_dataset(
    records: list[dict[str, Any]],
    elite_list: list[str],
    ultra_list: list[str],
) -> None:
    ds_dir = STAGING_DIR / "hf_dataset"
    if ds_dir.exists():
        shutil.rmtree(ds_dir)
    audio_dir = ds_dir / "audio"
    splits_dir = ds_dir / "splits"
    audio_dir.mkdir(parents=True, exist_ok=True)
    splits_dir.mkdir(parents=True, exist_ok=True)

    meta_lines: list[str] = []
    for r in records:
        src_wav = V5_GSV / "wavs" / r["wav_name"]
        flac_name = f"{r['id']}.flac"
        data, sr = sf.read(str(src_wav), dtype="float32", always_2d=False)
        sf.write(str(audio_dir / flac_name), data, int(sr), format="FLAC", subtype="PCM_16")
        row = {
            "file_name": f"audio/{flac_name}",
            "text": r["text"],
            "duration_sec": r["duration_sec"],
            "tier": r["tier"],
            "snr_db": r["snr_db"],
            "speaker_sim": r["speaker_sim"],
            "layer": r["layer"],
            "breath_aligned": r["breath_aligned"],
            "emotion": r["emotion"],
            "style_zh": r["style_zh"],
            "episode": r["episode"],
        }
        meta_lines.append(json.dumps(row, ensure_ascii=False))

    (ds_dir / "metadata.jsonl").write_text("\n".join(meta_lines) + "\n", encoding="utf-8")
    (splits_dir / "elite_320.txt").write_text(
        "\n".join(w.replace(".wav", ".flac") for w in elite_list) + "\n", encoding="utf-8"
    )
    (splits_dir / "ultra_pure_256.txt").write_text(
        "\n".join(w.replace(".wav", ".flac") for w in ultra_list) + "\n", encoding="utf-8"
    )
    (splits_dir / "golden_refs_6.json").write_text(
        json.dumps(_sanitize_refs_json(V5_GSV / "refs" / "refs.json"), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    total_min = round(sum(r["duration_sec"] for r in records) / 60.0, 2)
    ds_readme = f"""---
license: cc-by-nc-4.0
language:
  - ja
task_categories:
  - text-to-speech
  - audio-classification
pretty_name: YukoShionji Japanese Anime Voice Dataset (48kHz Clean Corpus)
size_categories:
  - n<1K
tags:
  - anime
  - japanese
  - tts
  - voice-synthesis
  - 48khz
---

# 🎙️ YukoShionji (アリス / CV: 小倉唯) 48 kHz 高纯净日语语音数据集

本数据集基于 **Timeline-First EDL** 声学工坊与 **两级自适应 OST 物理抵消** 从全季 12 集母带中提取并人工精校，包含 **{len(records)} 条 / {total_min} 分钟** 48 kHz 无损 FLAC 单角色干声（句长 `1.05s ~ 11.52s`）。

## 📊 分层结构 (`tier`)
- **Full (`{len(records)}` 条)**：全量精校干声（已清理串音、数字与多音读音陷阱，44 条关键句经过气口标点微调）；
- **Elite (`{len(elite_list)}` 条)**：`grade == clean` 且 `VoxBlink2 >= 0.835`、`SNR >= 45.0 dB`；
- **Ultra-Pure (`{len(ultra_list)}` 条)**：`VoxBlink2 >= 0.855`、`SNR >= 55.0 dB`、`side_mid_db <= -35.0 dB` 极致无混响母带。

## 📑 字段说明 (`metadata.jsonl`)
- `audio` / `file_name`：48 kHz 单声道无损 FLAC；
- `text`：精校日语文本（附 OpenJTalk 安全化与呼吸逗号对齐）；
- `duration_sec` / `snr_db` / `speaker_sim`：物理时长、信噪比估计与 VoxBlink2 声纹相似度；
- `layer`：`vocal`（RoFormer 干声）或 `ost_clean`（OST 物理抵消后干声）；
- `breath_aligned`：是否经静音谷与词级停顿对齐微调标点；
- `emotion` / `style_zh`：10 大角色情绪标注（覆盖 RAG 参考库条目）；
- `episode`：匿名集数编号（`ep01` ~ `ep12`）。

## 🐍 加载方式
```python
from datasets import load_dataset
ds = load_dataset("<YOUR_HF_USERNAME>/YukoShionji-Dataset-48k", split="train")
```

## ⚖️ 非商业与版权声明 (Non-Commercial Only)
- **License**: `CC-BY-NC-4.0`（**Strictly Non-Commercial & Research Use Only**）。
- 严禁用于任何商业用途、盈利分发、声优本人冒充或违法内容生成；
- 如原版权方或声优事务所对本数据集有下架要求，请联系仓库维护者，收到通知后将立即配合下架。
"""
    (ds_dir / "README.md").write_text(ds_readme, encoding="utf-8")
    print(f"[pkg] HF Dataset 打包完成: {ds_dir} ({len(records)} FLAC)", flush=True)


def _sanitize_benchmark_report() -> str:
    raw = (ROOT_DIR / "runs" / "tts_benchmark_report.md").read_text(encoding="utf-8")
    root_win = str(ROOT_DIR.resolve())
    root_prefix_slash = root_win.replace("\\", "/")
    pat = re.compile(rf"(?:{re.escape(root_win)}|{re.escape(root_prefix_slash)})[\\/][^\s`]+", re.I)

    def _rel_repl(m: re.Match[str]) -> str:
        text = m.group(0).replace("\\", "/")
        prefix = root_prefix_slash.rstrip("/") + "/"
        if text.lower().startswith(prefix.lower()):
            return text[len(prefix) :]
        return text

    return pat.sub(_rel_repl, raw)


def _package_hf_model() -> None:
    m_dir = STAGING_DIR / "hf_model"
    if m_dir.exists():
        shutil.rmtree(m_dir)

    # 1. V6.0 Astral Symphony
    v6_dst = m_dir / "v6_astral_symphony"
    v6_dst.mkdir(parents=True, exist_ok=True)
    shutil.copytree(V6_ART / "weights", v6_dst / "weights")
    shutil.copytree(V6_ART / "refs", v6_dst / "refs")
    (v6_dst / "refs" / "refs.json").write_text(
        json.dumps(_sanitize_refs_json(V6_ART / "refs" / "refs.json"), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    shutil.copytree(V6_ART / "rag_refs", v6_dst / "rag_refs")
    (v6_dst / "rag_refs" / "rag_catalog.json").write_text(
        json.dumps(_sanitize_rag_catalog(V6_ART / "rag_refs" / "rag_catalog.json"), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    shutil.copy2(V6_ART / "gsv_bundle.json", v6_dst / "gsv_bundle.json")

    # 2. SBV2 JP-Extra 精选冠军档 (e26_s1500)
    sb_dst = m_dir / "v4_sbv2_jp_extra"
    sb_dst.mkdir(parents=True, exist_ok=True)
    for fname in ("shionji_yuko_e26_s1500.safetensors", "config.json", "style_vectors.npy"):
        shutil.copy2(V4_SBV2_ART / fname, sb_dst / fname)

    # 3. 脱敏评测报告与图表
    assets_dst = m_dir / "assets"
    assets_dst.mkdir(parents=True, exist_ok=True)
    for png in ("evolution_chart.png", "bwe_spectrogram_compare.png"):
        src_png = SHOWCASE_SRC / "charts" / png
        if src_png.is_file():
            shutil.copy2(src_png, assets_dst / png)

    docs_dst = m_dir / "docs"
    docs_dst.mkdir(parents=True, exist_ok=True)
    (docs_dst / "benchmark_report.md").write_text(_sanitize_benchmark_report(), encoding="utf-8")

    model_readme = """---
license: cc-by-nc-4.0
language:
  - ja
tags:
  - text-to-speech
  - gpt-sovits
  - style-bert-vits2
  - anime
  - voice-synthesis
  - bandwidth-extension
  - model-soup
pipeline_tag: text-to-speech
---

# 👑 紫苑寺有子（アリス / CV: 小倉唯）V6.0 Astral Symphony & SBV2 双引擎模型库

本仓库收录 **YukoShionji** 历经 **V4.0 → V4.5 Apex → V5.0 Crown → V6.0 Astral Symphony** 四代演进与 40 组同题盲测后选出的最优生产权重集合。

![Evolution Chart](assets/evolution_chart.png)

---

## 📦 包含权重与文件结构

1. **`v6_astral_symphony/`（旗舰 GPT-SoVITS v2ProPlus + 48kHz BWE）**：
   - `weights/shionji_yuko_v6_s1soup.ckpt`（148.1 MB）：S1-DPO 同流形参数汤 (`0.65×e20 + 0.35×e16`)；
   - `weights/shionji_yuko_v6_omni_soup.pth`（164.8 MB）：S2 Omni-Soup (`0.55×cur4 + 0.30×cur6 + 0.15×elite12`)；
   - `weights/shionji_yuko_v6_cur_soup.pth`（164.8 MB）：S2 Cur-Soup (`0.65×cur4 + 0.35×cur6`)；
   - `weights/yuko_bwe_48k.pt`（**0.36 MB**）：88,081 参数 `YukoHiFiBWE` 32kHz→48kHz 零漂移高频超分权重（`<=14.5kHz` `-99.8 dB` 物理直通）；
   - `rag_refs/`：178 条 48 kHz 全景真声与 10 大情绪先验索引；
   - `refs/`：6 条精选黄金参考锚点；
   - `gsv_bundle.json`：即插即用推理配置清单。
2. **`v4_sbv2_jp_extra/`（极速 CPU 友好 Style-Bert-VITS2 `JP-Extra`）**：
   - `shionji_yuko_e26_s1500.safetensors`（239.5 MB）+ `config.json` + `style_vectors.npy`；
   - 推荐推理时施加 `-1.5 dB`（`× 0.8414`）安全余量即可彻底消除削波。
3. **`docs/benchmark_report.md`**：40 组全世代同题客观横评完整明细。

![BWE Spectrogram Compare](assets/bwe_spectrogram_compare.png)

---

## 🏆 关键客观评测表现（8 句标准盲测）

| 模型代号 | 采样率 | VoxBlink2 平均声纹 | 最低句声纹 | OpenJTalk `Kana CER` | 削波数 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`v6_soup_omni_fusion_32k`** | 32 kHz | **0.9266** | 0.9108 | **0.0069** | **0** |
| **`v6_astral_bo3_fusion_48k`** | **48 kHz** | **0.9261** | **0.9165** | **0.0069** | **0** |
| **`v6_astral_bo3_rag178_48k`** | **48 kHz** | **0.9292** | **0.9174** | 0.0137 | **0** |
| **`sbv2_v4_shionji_yuko_e26_s1500`** | 44.1 kHz | 0.9042 | 0.8359 | 0.0209 | 0*(降幅后) |

---

## 🚀 快速推理

配合开源 GitHub 工坊仓库中的 `scripts/infer_standalone.py` 即可命令行出音：

```bash
python scripts/infer_standalone.py \\
  --engine gsv \\
  --model-dir ./v6_astral_symphony \\
  --gsv-repo ./GPT-SoVITS \\
  --text "私はアリス。ニート探偵だよ。よろしくね、ナルミ。" \\
  --style Astral_RAG_Local \\
  --out yuko_48k.wav
```

---

## ⚖️ 非商业与版权声明 (Non-Commercial Only)
- **License**: `CC-BY-NC-4.0`（仅限非商业学术研究与同人技术交流）。
- 严禁用于任何商业盈利、冒充声优本人或不当内容生成；如版权方或声优事务所联系要求下架，将立即配合移除。
"""
    (m_dir / "README.md").write_text(model_readme, encoding="utf-8")
    print(f"[pkg] HF Model 打包完成: {m_dir}", flush=True)


def _sync_hf_space_showcase() -> None:
    dst_showcase = STAGING_DIR / "hf_space" / "showcase"
    if dst_showcase.exists():
        shutil.rmtree(dst_showcase)
    shutil.copytree(SHOWCASE_SRC, dst_showcase)
    print(f"[pkg] HF Space showcase 同步完成: {dst_showcase}", flush=True)


def main() -> None:
    if not (SHOWCASE_SRC / "showcase_manifest.json").is_file():
        raise FileNotFoundError("请先运行 scripts/build_release_showcase.py 生成 showcase_cache/")

    records, elite_list, ultra_list, _ = _build_unified_records()
    _package_google_drive(records, elite_list, ultra_list)
    _package_hf_dataset(records, elite_list, ultra_list)
    _package_hf_model()
    _sync_hf_space_showcase()
    print("[pkg] 全部四端离线发布资产构建完毕！", flush=True)


if __name__ == "__main__":
    main()
