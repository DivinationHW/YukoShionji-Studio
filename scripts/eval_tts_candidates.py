# -*- coding: utf-8 -*-
"""本机 RTX 4070 SUPER 统一客观横向评测脚本（VoxBlink2 声纹相似度 + Whisper ASR 字错率 + 声学响度）。

只读扫描指定训练产物目录与只读数据库中的参考声纹，绝不修改 studio.db 或源素材。
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import sqlite3
import subprocess
import sys
import unicodedata
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app.engines.models import ModelEngine, _ref_similarity  # noqa: E402
from app.media.edl_stream import load_16k_mono_from_file  # noqa: E402

_PUNCT_RE = re.compile(r"[\s。、．，！？!?…・「」『』（）()〜～―ー\-]+")


def _norm_ja(text: str) -> str:
    return _PUNCT_RE.sub("", unicodedata.normalize("NFKC", text or ""))


def _levenshtein_cer(ref: str, hyp: str) -> float:
    r = _norm_ja(ref)
    h = _norm_ja(hyp)
    if not r:
        return 0.0 if not h else 1.0
    dp = list(range(len(h) + 1))
    for i, rc in enumerate(r, 1):
        prev = dp[0]
        dp[0] = i
        for j, hc in enumerate(h, 1):
            cur = dp[j]
            cost = 0 if rc == hc else 1
            dp[j] = min(dp[j] + 1, dp[j - 1] + 1, prev + cost)
            prev = cur
    return round(dp[-1] / len(r), 4)


def _discover_sample_groups(runs_dir: Path) -> list[tuple[str, Path]]:
    groups: list[tuple[str, Path]] = []
    # 1. 旧试训基线
    old_samples = runs_dir / "sbv2_clean_trial" / "artifacts" / "samples"
    if (old_samples / "prompts.json").is_file():
        groups.append(("baseline_sbv2_trial_43clips", old_samples))

    # 2. V4 SBV2 多档 checkpoint 试听
    sbv2_samples = runs_dir / "v4_sbv2_jp_extra" / "artifacts" / "samples"
    if sbv2_samples.is_dir():
        for sub in sorted(sbv2_samples.iterdir()):
            if sub.is_dir() and (sub / "prompts.json").is_file():
                groups.append((f"sbv2_v4_{sub.name}", sub))
        if not any(g[0].startswith("sbv2_v4_") for g in groups) and (sbv2_samples / "prompts.json").is_file():
            groups.append(("sbv2_v4_final", sbv2_samples))

    # 3. V4 GPT-SoVITS 各版本/轮数试听
    gsv_samples = runs_dir / "v4_gptsovits" / "artifacts" / "samples"
    if gsv_samples.is_dir():
        for sub in sorted(gsv_samples.iterdir()):
            if sub.is_dir() and (sub / "prompts.json").is_file():
                groups.append((sub.name, sub))

    # 4. V4.5 Apex GPT-SoVITS 消融与进化实验试听
    apex_samples = runs_dir / "v4_gptsovits_apex" / "artifacts" / "samples"
    if apex_samples.is_dir():
        for sub in sorted(apex_samples.iterdir()):
            if sub.is_dir() and (sub / "prompts.json").is_file():
                groups.append((sub.name, sub))

    # 5. V5.0 Crown GPT-SoVITS 课程微调与多籽试验试听（bo3 重排目录由本脚本实时重建，此处跳过防重复）
    crown_samples = runs_dir / "v5_gptsovits_crown" / "artifacts" / "samples"
    if crown_samples.is_dir():
        for sub in sorted(crown_samples.iterdir()):
            if (
                sub.is_dir()
                and not sub.name.startswith("crown_bo3_reranked_")
                and (sub / "prompts.json").is_file()
            ):
                groups.append((sub.name, sub))

    # 6. V6.0 Astral Symphony 消融试听（bo3 重排目录同样由本脚本实时重建）
    v6_samples = runs_dir / "v6_astral_symphony" / "artifacts" / "samples"
    if v6_samples.is_dir():
        for sub in sorted(v6_samples.iterdir()):
            if (
                sub.is_dir()
                and not sub.name.startswith("v6_astral_bo3_")
                and (sub / "prompts.json").is_file()
            ):
                groups.append((sub.name, sub))
    return groups


def _batch_to_kana(texts: list[str]) -> dict[str, str]:
    """借助 .venv-sbv2 内置 pyopenjtalk 批量转片假名读音，消除同音汉字识别差异。"""
    unique_texts = sorted({t for t in texts if t and t.strip()})
    if not unique_texts:
        return {}
    py_exe = ROOT_DIR / ".venv-sbv2" / "Scripts" / "python.exe"
    if not py_exe.is_file():
        py_exe = Path(sys.executable)
    snippet = (
        "import json, sys, pyopenjtalk\n"
        "texts = json.loads(sys.stdin.read())\n"
        "out = {}\n"
        "for t in texts:\n"
        "    try:\n"
        "        out[t] = pyopenjtalk.g2p(t, kana=True)\n"
        "    except Exception:\n"
        "        out[t] = t\n"
        "sys.stdout.write(json.dumps(out, ensure_ascii=False))\n"
    )
    try:
        proc = subprocess.run(
            [str(py_exe), "-c", snippet],
            input=json.dumps(unique_texts, ensure_ascii=False),
            text=True,
            encoding="utf-8",
            capture_output=True,
            timeout=60,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            data = json.loads(proc.stdout)
            if isinstance(data, dict):
                return {str(k): str(v) for k, v in data.items()}
    except Exception as exc:
        print(f"[eval] pyopenjtalk 假名批转换回退 ({exc})", flush=True)
    return {}


def _attach_kana_metrics(reports: list[dict[str, Any]]) -> None:
    """为所有评测报告及明细补充假名读音级 Kana CER 指标。"""
    all_texts: list[str] = []
    for r in reports:
        for it in r["items"]:
            all_texts.append(it["target_text"])
            all_texts.append(it["whisper_asr"])
    kana_map = _batch_to_kana(all_texts)

    for r in reports:
        kana_cers: list[float] = []
        for it in r["items"]:
            rk = kana_map.get(it["target_text"], it["target_text"])
            hk = kana_map.get(it["whisper_asr"], it["whisper_asr"])
            kcer = _levenshtein_cer(rk, hk) if kana_map else it["cer"]
            it["kana_cer"] = kcer
            kana_cers.append(kcer)
        r["avg_kana_cer"] = round(sum(kana_cers) / len(kana_cers), 4) if kana_cers else r["avg_cer"]
        r["zero_kana_cer_count"] = sum(1 for c in kana_cers if c == 0.0)


def _hf_band_ratio_db(arr: np.ndarray, sample_rate: int) -> float:
    """计算 16kHz~23kHz 空气感高频功率相对于 100Hz~15kHz 基频主带的 dB 差值（纯 numpy）。"""
    if arr.size < 256 or sample_rate <= 32000:
        return -90.0
    spec = np.abs(np.fft.rfft(arr.astype(np.float64))) ** 2
    freqs = np.fft.rfftfreq(arr.size, d=1.0 / float(sample_rate))
    base_mask = (freqs >= 100.0) & (freqs <= 15000.0)
    hf_mask = (freqs >= 16000.0) & (freqs <= min(23000.0, sample_rate * 0.48))
    base_p = float(np.sum(spec[base_mask])) + 1e-18
    hf_p = float(np.sum(spec[hf_mask])) + 1e-18
    return round(float(10.0 * np.log10(hf_p / base_p)), 2)


def _summarize_items(group_name: str, sample_dir: Path, items: list[dict[str, Any]]) -> dict[str, Any]:
    sims = [it["speaker_sim"] for it in items]
    cers = [it["cer"] for it in items]
    kana_cers = [it.get("kana_cer", it["cer"]) for it in items]
    hf_dbs = [it.get("hf_ratio_db", -90.0) for it in items]
    return {
        "candidate": group_name,
        "sample_dir": str(sample_dir),
        "count": len(items),
        "sample_rate": items[0]["sample_rate"] if items else 0,
        "avg_speaker_sim": round(sum(sims) / len(sims), 4) if sims else 0.0,
        "min_speaker_sim": round(min(sims), 4) if sims else 0.0,
        "avg_cer": round(sum(cers) / len(cers), 4) if cers else 1.0,
        "max_cer": round(max(cers), 4) if cers else 1.0,
        "zero_cer_count": sum(1 for c in cers if c == 0.0),
        "avg_kana_cer": round(sum(kana_cers) / len(kana_cers), 4) if kana_cers else 1.0,
        "zero_kana_cer_count": sum(1 for c in kana_cers if c == 0.0),
        "avg_hf_ratio_db": round(sum(hf_dbs) / len(hf_dbs), 2) if hf_dbs else -90.0,
        "clipping_count": sum(1 for it in items if it["clipping"]),
        "items": items,
    }


def _build_bo3_reranked_groups(
    engine: ModelEngine,
    refs: list[dict[str, Any]],
    crown_artifacts_dir: Path,
    base_reports_by_name: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    """从 V5.0 Crown 3 组随机种子池中逐句优选最佳音频并落地为 Best-of-3 重排候选。"""
    bo3_dir = crown_artifacts_dir / "bo3_pool"
    samples_dir = crown_artifacts_dir / "samples"
    if not bo3_dir.is_dir():
        return []

    specs = [
        (
            "crown_bo3_reranked_fusion",
            "crown_dpo20_cur4_fusion",
            ["cur4_fusion_seed777", "cur4_fusion_seed2026"],
        ),
        (
            "crown_bo3_reranked_director",
            "crown_dpo20_elite12_director",
            ["elite12_director_seed777", "elite12_director_seed2026"],
        ),
    ]
    reranked_reports: list[dict[str, Any]] = []
    for target_name, base_name, pool_subdirs in specs:
        base_rep = base_reports_by_name.get(base_name)
        if not base_rep:
            continue
        candidate_reports: list[tuple[str, Path, dict[str, Any]]] = [
            ("seed42", samples_dir / base_name, base_rep)
        ]
        for sub in pool_subdirs:
            sdir = bo3_dir / sub
            if (sdir / "prompts.json").is_file():
                print(f"[eval] 正在评测 Bo3 种子池 {sub} ({sdir}) ...", flush=True)
                rep = evaluate_group(engine, refs, sub, sdir)
                _attach_kana_metrics([rep])
                candidate_reports.append((sub, sdir, rep))
        if len(candidate_reports) < 2:
            continue

        out_dir = samples_dir / target_name
        if out_dir.exists():
            shutil.rmtree(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

        picked_items: list[dict[str, Any]] = []
        prompts_rows: list[dict[str, Any]] = []
        base_files = [it["file"] for it in base_rep["items"]]
        for fname in base_files:
            best_score = -1e9
            best_tuple: tuple[str, Path, dict[str, Any]] | None = None
            for tag, sdir, rep in candidate_reports:
                item = next((it for it in rep["items"] if it["file"] == fname), None)
                if not item:
                    continue
                kcer = item.get("kana_cer", item["cer"])
                score = float(item["speaker_sim"]) - float(kcer) * 0.6 - (0.2 if item["clipping"] else 0.0)
                if score > best_score:
                    best_score = score
                    best_tuple = (tag, sdir, item)
            if best_tuple is None:
                continue
            tag, sdir, best_item = best_tuple
            src_wav = sdir / fname
            if src_wav.is_file():
                shutil.copy2(src_wav, out_dir / fname)
            cloned = dict(best_item)
            cloned["bo3_source"] = tag
            picked_items.append(cloned)
            prompts_rows.append({
                "file": fname,
                "text": cloned["target_text"],
                "bo3_source": tag,
            })

        if picked_items:
            (out_dir / "prompts.json").write_text(
                json.dumps(prompts_rows, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            reranked_reports.append(_summarize_items(target_name, out_dir, picked_items))
    return reranked_reports


def _build_v6_bo3_reranked_groups(
    engine: ModelEngine,
    refs: list[dict[str, Any]],
    v6_artifacts_dir: Path,
    base_reports_by_name: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    """从 V6.0 Astral Symphony 48kHz 种子池逐句择优并落地 Best-of-3 重排组。"""
    bo3_dir = v6_artifacts_dir / "bo3_pool"
    samples_dir = v6_artifacts_dir / "samples"
    if not bo3_dir.is_dir():
        return []

    specs = [
        (
            "v6_astral_bo3_fusion_48k",
            None,
            ["v6_cur_fusion_48k_seed42", "v6_cur_fusion_48k_seed777", "v6_cur_fusion_48k_seed2026"],
        ),
        (
            "v6_astral_bo3_rag178_48k",
            "v6_soup_cur_rag178_48k",
            ["v6_cur_rag178_48k_seed777", "v6_cur_rag178_48k_seed2026"],
        ),
    ]
    reranked_reports: list[dict[str, Any]] = []
    for target_name, base_name, pool_subdirs in specs:
        candidate_reports: list[tuple[str, Path, dict[str, Any]]] = []
        if base_name and base_name in base_reports_by_name:
            candidate_reports.append(("seed42", samples_dir / base_name, base_reports_by_name[base_name]))
        for sub in pool_subdirs:
            sdir = bo3_dir / sub
            if (sdir / "prompts.json").is_file():
                print(f"[eval] 正在评测 V6 Bo3 种子池 {sub} ({sdir}) ...", flush=True)
                rep = evaluate_group(engine, refs, sub, sdir)
                _attach_kana_metrics([rep])
                candidate_reports.append((sub, sdir, rep))
        if not candidate_reports:
            continue

        out_dir = samples_dir / target_name
        if out_dir.exists():
            shutil.rmtree(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

        picked_items: list[dict[str, Any]] = []
        prompts_rows: list[dict[str, Any]] = []
        ref_files = [it["file"] for it in candidate_reports[0][2]["items"]]
        for fname in ref_files:
            best_score = -1e9
            best_tuple: tuple[str, Path, dict[str, Any]] | None = None
            for tag, sdir, rep in candidate_reports:
                item = next((it for it in rep["items"] if it["file"] == fname), None)
                if not item:
                    continue
                kcer = item.get("kana_cer", item["cer"])
                score = float(item["speaker_sim"]) - float(kcer) * 0.6 - (0.2 if item["clipping"] else 0.0)
                if score > best_score:
                    best_score = score
                    best_tuple = (tag, sdir, item)
            if best_tuple is None:
                continue
            tag, sdir, best_item = best_tuple
            src_wav = sdir / fname
            if src_wav.is_file():
                shutil.copy2(src_wav, out_dir / fname)
            cloned = dict(best_item)
            cloned["bo3_source"] = tag
            picked_items.append(cloned)
            prompts_rows.append({
                "file": fname,
                "text": cloned["target_text"],
                "bo3_source": tag,
            })

        if picked_items:
            (out_dir / "prompts.json").write_text(
                json.dumps(prompts_rows, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            reranked_reports.append(_summarize_items(target_name, out_dir, picked_items))
    return reranked_reports


def _load_active_references_ro(db_path: Path) -> list[dict[str, Any]]:
    uri = f"file:{db_path.resolve().as_posix()}?mode=ro"
    con = sqlite3.connect(uri, uri=True)
    con.row_factory = sqlite3.Row
    try:
        rows = con.execute(
            "SELECT id, name, path, fingerprint FROM references_library WHERE enabled = 1 ORDER BY created_at, id"
        ).fetchall()
        refs = [dict(r) for r in rows if Path(r["path"]).is_file()]
        if not refs:
            raise RuntimeError("studio.db 中没有可用的已启用参考样本 (references_library)")
        return refs
    finally:
        con.close()


def evaluate_group(
    engine: ModelEngine,
    refs: list[dict[str, Any]],
    group_name: str,
    sample_dir: Path,
) -> dict[str, Any]:
    prompts = json.loads((sample_dir / "prompts.json").read_text(encoding="utf-8"))
    with engine._lock:
        ref_matrix = engine._ensure_ref_matrix_locked(refs, device_mode="auto", batch_size=8)

    items: list[dict[str, Any]] = []
    for p in prompts:
        wav_path = sample_dir / p["file"]
        if not wav_path.is_file():
            continue
        pcm, sr = sf.read(str(wav_path), dtype="float32", always_2d=False)
        arr = np.asarray(pcm, dtype=np.float32)
        if arr.ndim > 1:
            arr = arr.mean(axis=1)
        peak = float(np.max(np.abs(arr))) if arr.size else 0.0
        peak_dbfs = round(20.0 * np.log10(max(peak, 1e-9)), 2)
        rms = float(np.sqrt(np.mean(arr * arr))) if arr.size else 0.0

        samples_16k = load_16k_mono_from_file(wav_path)
        vec = engine.embed_single_slice(samples_16k, device_mode="auto")
        sim = float(_ref_similarity(vec, ref_matrix) or 0.0)

        asr_res = engine.run_transcribe(samples_16k, device_mode="auto")
        hyp = asr_res.get("text", "")
        cer = _levenshtein_cer(p["text"], hyp)

        items.append({
            "file": p["file"],
            "target_text": p["text"],
            "whisper_asr": hyp,
            "cer": cer,
            "speaker_sim": round(sim, 4),
            "sample_rate": int(sr),
            "duration_sec": round(len(arr) / float(sr), 3),
            "rms": round(rms, 4),
            "peak_dbfs": peak_dbfs,
            "hf_ratio_db": _hf_band_ratio_db(arr, int(sr)),
            "clipping": peak >= 0.99,
        })

    sims = [it["speaker_sim"] for it in items]
    cers = [it["cer"] for it in items]
    hf_dbs = [it["hf_ratio_db"] for it in items]
    return {
        "candidate": group_name,
        "sample_dir": str(sample_dir),
        "count": len(items),
        "sample_rate": items[0]["sample_rate"] if items else 0,
        "avg_speaker_sim": round(sum(sims) / len(sims), 4) if sims else 0.0,
        "min_speaker_sim": round(min(sims), 4) if sims else 0.0,
        "avg_cer": round(sum(cers) / len(cers), 4) if cers else 1.0,
        "max_cer": round(max(cers), 4) if cers else 1.0,
        "zero_cer_count": sum(1 for c in cers if c == 0.0),
        "avg_hf_ratio_db": round(sum(hf_dbs) / len(hf_dbs), 2) if hf_dbs else -90.0,
        "clipping_count": sum(1 for it in items if it["clipping"]),
        "items": items,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="客观评测 SBV2 与 GPT-SoVITS 候选模型")
    parser.add_argument("--runs-dir", type=Path, default=ROOT_DIR / "runs", help="训练运行产物根目录")
    parser.add_argument("--db-path", type=Path, default=ROOT_DIR / "data" / "workspace" / "studio.db", help="只读参考声纹库")
    parser.add_argument("--out-md", type=Path, default=ROOT_DIR / "runs" / "tts_benchmark_report.md", help="评测报告输出路径")
    parser.add_argument("--out-json", type=Path, default=ROOT_DIR / "runs" / "tts_benchmark.json", help="评测 JSON 输出路径")
    args = parser.parse_args()

    groups = _discover_sample_groups(args.runs_dir.resolve())
    if not groups:
        raise RuntimeError(f"未在 {args.runs_dir} 发现任何带 prompts.json 的试听结果")

    refs = _load_active_references_ro(args.db_path.resolve())
    engine = ModelEngine(ROOT_DIR / "data" / "models", ROOT_DIR / "data" / "workspace" / "cache")

    reports: list[dict[str, Any]] = []
    try:
        for name, sdir in groups:
            print(f"[eval] 正在评测 {name} ({sdir}) ...", flush=True)
            reports.append(evaluate_group(engine, refs, name, sdir))

        _attach_kana_metrics(reports)
        crown_artifacts_dir = args.runs_dir.resolve() / "v5_gptsovits_crown" / "artifacts"
        if crown_artifacts_dir.is_dir():
            reports_by_name = {r["candidate"]: r for r in reports}
            bo3_reports = _build_bo3_reranked_groups(engine, refs, crown_artifacts_dir, reports_by_name)
            reports.extend(bo3_reports)
        v6_artifacts_dir = args.runs_dir.resolve() / "v6_astral_symphony" / "artifacts"
        if v6_artifacts_dir.is_dir():
            reports_by_name = {r["candidate"]: r for r in reports}
            v6_bo3_reports = _build_v6_bo3_reranked_groups(engine, refs, v6_artifacts_dir, reports_by_name)
            reports.extend(v6_bo3_reports)
    finally:
        engine.unload_speaker()
        engine.unload_whisper()

    # 综合排行（兼顾高声纹相似度与低字错率）
    reports.sort(key=lambda r: (r["avg_speaker_sim"] - r["avg_cer"] * 0.5), reverse=True)
    args.out_json.write_text(json.dumps(reports, ensure_ascii=False, indent=2), encoding="utf-8")

    md = [
        "# 紫苑寺有子（アリス）TTS 候选模型统一客观横评报告",
        "",
        "| 排名 | 模型候选 | 样本数 | 采样率 | 平均声纹相似度 | 最低声纹相似度 | 平均 ASR CER | 平均读音 CER | 零错字句 | 读音零错句 | 高频空气感(dB) | 削波数 | 试听目录 |",
        "| :---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |",
    ]
    for idx, r in enumerate(reports, 1):
        zero_cer = r.get("zero_cer_count", sum(1 for it in r["items"] if it["cer"] == 0.0))
        avg_kcer = r.get("avg_kana_cer", r["avg_cer"])
        zero_kcer = r.get("zero_kana_cer_count", sum(1 for it in r["items"] if it.get("kana_cer", it["cer"]) == 0.0))
        hf_db = r.get("avg_hf_ratio_db", -90.0)
        hf_str = f"{hf_db:.1f}" if r.get("sample_rate", 32000) > 32000 else "32k截断"
        md.append(
            f"| {idx} | `{r['candidate']}` | {r['count']} | {r['sample_rate']} Hz | "
            f"**{r['avg_speaker_sim']:.4f}** | {r['min_speaker_sim']:.4f} | **{r['avg_cer']:.4f}** | "
            f"{avg_kcer:.4f} | {zero_cer}/{r['count']} | {zero_kcer}/{r['count']} | {hf_str} | {r['clipping_count']} | `{r['sample_dir']}` |"
        )
    md.append("")
    for r in reports:
        md.append(f"## {r['candidate']}")
        md.append("")
        md.append("| 音频 | 声纹相似度 | CER | 读音CER | 峰值 dBFS | 目标文本 | Whisper 识别 |")
        md.append("| :--- | ---: | ---: | ---: | ---: | :--- | :--- |")
        for it in r["items"]:
            kcer = it.get("kana_cer", it["cer"])
            md.append(
                f"| `{it['file']}` | {it['speaker_sim']:.4f} | {it['cer']:.4f} | {kcer:.4f} | {it['peak_dbfs']} | "
                f"{it['target_text']} | {it['whisper_asr']} |"
            )
        md.append("")

    args.out_md.write_text("\n".join(md), encoding="utf-8")
    print(f"[eval] 评测完成！报告已写入: {args.out_md}", flush=True)


if __name__ == "__main__":
    main()
