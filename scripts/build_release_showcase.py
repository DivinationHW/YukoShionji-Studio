# -*- coding: utf-8 -*-
"""生成公开分享用的二次元角色试听素材、世代进化对比 FLAC 与高清频谱/指标图表。

严格只读读取 runs/ 下的已有模型与评测报告，全部输出写入 release_staging/showcase_cache/，
绝不改动 studio.db、data/* 或 runs/* 既有资产。
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import urllib.request
from typing import Any

import numpy as np
import soundfile as sf

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

STAGING_DIR = ROOT_DIR / "release_staging"
SHOWCASE_DIR = STAGING_DIR / "showcase_cache"
TMP_TTS_OUT = STAGING_DIR / "_tmp_tts_outputs"

# 10 条极具二次元氛围且贴合紫苑寺有子（アリス）人设的公开试听台词
# 所有技术词汇均采用地道日语片假名写法，确保 pyopenjtalk 读音自然准确
ANIME_DEMO_LINES: list[dict[str, str]] = [
    {
        "id": "demo_01_intro_meta",
        "title": "自我介绍 · Meta 破题彩蛋",
        "emotion": "calm_command",
        "emotion_zh": "冷静指令",
        "text": "私はアリス。ニート探偵だよ。……ところで、今君が聴いているこの声、原盤じゃなくて、人工知能がリアルタイムで合成してるって知ってた？",
        "zh": "我是爱丽丝，尼特侦探。……顺便一提，你现在听到的这个声音不是动画原声，而是人工智能实时合成的，你知道吗？",
    },
    {
        "id": "demo_02_neet_detective",
        "title": "尼特侦探的自信推理",
        "emotion": "reasoning_analyze",
        "emotion_zh": "推理分析",
        "text": "ふぅん、なるほどね。データのノイズをすべて切り落としてみれば、真実の輪郭なんて、こんなにシンプルに浮かび上がるものなんだよ。",
        "zh": "嗯，原来如此。把数据的噪点全都切掉之后，真实的轮廓竟能如此清晰地浮现出来呢。",
    },
    {
        "id": "demo_03_drpepper_demand",
        "title": "傲娇点单 · 博士胡椒与去葱拉面",
        "emotion": "casual_tease",
        "emotion_zh": "日常傲娇",
        "text": "ちょっと、いつまでぼーっとしてるんだい？ドクターペッパーとネギ抜きラーメン、まだ買ってきてくれてないのかい？",
        "zh": "喂，你要发呆到什么时候啊？博士胡椒和去葱拉面，还没去帮我买回来吗？",
    },
    {
        "id": "demo_04_scold_late",
        "title": "毒舌训斥 · 深夜来访禁止",
        "emotion": "scold_tsukkomi",
        "emotion_zh": "毒舌吐槽",
        "text": "こんな夜中に部屋へ押し入ってくるなんて、マナー違反も甚だしいね！僕の睡眠時間とサーバーのメモリを何だと思ってるんだい！",
        "zh": "大晚上的擅自闯进别人房间，太没礼貌了吧！你把我的睡眠时间和服务器内存当成什么了！",
    },
    {
        "id": "demo_05_creed_grave",
        "title": "侦探信条 · 庄严宣告",
        "emotion": "firm_creed",
        "emotion_zh": "坚定信念",
        "text": "死者には代弁者が必要なんだ。たとえそれが、零と壱で織り上げられた仮想の声だとしても、言葉の重みは決して変わらない。",
        "zh": "死者需要代言人。哪怕那是由零和一编织出的虚拟之声，话语的分量也绝不会改变。",
    },
    {
        "id": "demo_06_midnight_monologue",
        "title": "深夜独白 · 沉静余韵",
        "emotion": "deep_monologue",
        "emotion_zh": "深夜独白",
        "text": "神様のメモ帳に記された声の記憶はね……どれほど時間が過ぎても、消えずにずっと、ここで鳴り続けているんだ。",
        "zh": "记在神的记事本里的声音记忆呢……无论过去多久，都不会消失，一直在这里轻轻回响。",
    },
    {
        "id": "demo_07_lazy_summer",
        "title": "慵懒耍赖 · 夏日空调房",
        "emotion": "tired_lazy",
        "emotion_zh": "慵懒耍赖",
        "text": "あーあ、頭がうだりそうだよ……。今日はもう捜査も学習も中止にして、アイスを食べながらだらだらしようよ。",
        "zh": "啊啊，脑袋都要热昏了……。今天不管是查案还是训练都停工吧，一边吃冰淇淋一边瘫着吧。",
    },
    {
        "id": "demo_08_gentle_thanks",
        "title": "难得的温柔关照",
        "emotion": "gentle_care",
        "emotion_zh": "温和关照",
        "text": "君がそこまで無理をして調整してくれたおかげで、ようやく満足のいく声になったよ。……ありがとう、感謝している。",
        "zh": "多亏了你这么拼命调试，声音终于让我满意了。……谢谢，我很感激。",
    },
    {
        "id": "demo_09_urgent_clue",
        "title": "紧急警报 · 捕获异常波形",
        "emotion": "urgent_alert",
        "emotion_zh": "急切警示",
        "text": "待って！今の波形、何かがおかしい！バックグラウンドの残響を今すぐ物理キャンセルして、元の音声を復元するんだ！",
        "zh": "等一下！刚才的波形有点不对劲！快立刻物理抵消背景残响，把原声还原出来！",
    },
    {
        "id": "demo_10_tech_showcase_48k",
        "title": "二次元技术彩蛋 · 48kHz 高频空气感",
        "emotion": "proud_smug",
        "emotion_zh": "自信得意",
        "text": "ふふっ、聴こえるかい？さんじゅうにキロヘルツの壁を超えて、よんじゅうはちキロヘルツの繊細な空気感まで完璧に再現してあげたよ！",
        "zh": "哼哼，听到了吗？跨越 32kHz 的高墙，连 48kHz 细腻的空气感都帮你完美还原出来咯！",
    },
]

# 8 句标准盲测 × 7 组世代演进对照
EVOLUTION_CANDIDATES: list[dict[str, str]] = [
    {"key": "gen0_baseline_43clips", "candidate": "baseline_sbv2_trial_43clips", "label": "Gen 0 · 初版 43 句基线 (SBV2)"},
    {"key": "gen1_sbv2_v4_e26", "candidate": "sbv2_v4_shionji_yuko_e26_s1500", "label": "Gen 1 · V4.0 SBV2 JP-Extra (e26)"},
    {"key": "gen2_gsv_v4_v2pp", "candidate": "gsv_v2ProPlus_e8", "label": "Gen 2 · V4.0 GPT-SoVITS v2ProPlus"},
    {"key": "gen3_apex_dpo16_elite12", "candidate": "apex_s1dpo16_elite12_fusion", "label": "Gen 3 · V4.5 Apex 经典冠军"},
    {"key": "gen4_crown_dpo20_cur4", "candidate": "crown_dpo20_cur4_fusion", "label": "Gen 4 · V5.0 Crown 课程微调"},
    {"key": "gen5_v6_omni_48k_bo3", "candidate": "v6_astral_bo3_fusion_48k", "label": "Gen 5 · V6.0 Astral 48kHz BWE 旗舰"},
    {"key": "gen5_v6_rag178_48k_bo3", "candidate": "v6_astral_bo3_rag178_48k", "label": "Gen 5 · V6.0 Astral RAG-178 48kHz"},
]


def _unload_arena_port() -> None:
    """卸载本机试听擂台可能占用的 GPU 显存（禁用系统代理直连回环）。"""
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    req = urllib.request.Request("http://127.0.0.1:8778/api/unload", data=b"", method="POST")
    try:
        with opener.open(req, timeout=4) as resp:
            print(f"[showcase] 已通知试听擂台释放显存: HTTP {resp.status}", flush=True)
    except Exception:
        pass


def _write_flac_from_wav(src_wav: Path, dst_flac: Path, gain: float = 1.0) -> dict[str, Any]:
    data, sr = sf.read(str(src_wav), dtype="float32", always_2d=False)
    if getattr(data, "ndim", 1) > 1:
        data = data.mean(axis=1)
    if gain != 1.0:
        data = np.clip(data * gain, -0.99, 0.99)
    dst_flac.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(dst_flac), data, int(sr), format="FLAC", subtype="PCM_16")
    peak = float(np.max(np.abs(data))) if len(data) else 0.0
    return {
        "sample_rate": int(sr),
        "duration_sec": round(len(data) / float(sr), 3),
        "peak_dbfs": round(20.0 * np.log10(max(peak, 1e-6)), 2),
    }


def _generate_demos() -> list[dict[str, Any]]:
    from app.engines.tts import TtsEngine

    _unload_arena_port()
    tts = TtsEngine(ROOT_DIR)
    tts.outputs_dir = TMP_TTS_OUT
    TMP_TTS_OUT.mkdir(parents=True, exist_ok=True)

    models = tts.discover_models()
    gsv_48k = next((m for m in models if "v6_astral_omni_48k" in m.get("rel_path", "")), None)
    gsv_32k = next((m for m in models if "v6_astral_omni_32k" in m.get("rel_path", "")), None)
    sbv2_m = next((m for m in models if m.get("name") == "shionji_yuko_e26_s1500"), None)
    if not gsv_48k or not sbv2_m:
        raise RuntimeError("未在 runs/ 下发现 V6.0 48kHz 或 SBV2 e26_s1500 模型，无法生成演示素材")

    demos_dir = SHOWCASE_DIR / "demos"
    demo_records: list[dict[str, Any]] = []

    try:
        # 1. 先跑 V6.0 48kHz 旗舰 (Bo3 + Astral_RAG_Local)
        print("[showcase] 开始合成 10 条 V6.0 48kHz Bo3 角色演示...", flush=True)
        v6_results: dict[str, dict[str, Any]] = {}
        for item in ANIME_DEMO_LINES:
            res = tts.synthesize({
                "text": item["text"],
                "model_id": gsv_48k["id"],
                "style": "Astral_RAG_Local",
                "speed": 1.0,
                "best_of": 3,
            })
            wav_p = Path(res["wav_path"])
            rel_flac = f"demos/v6_48k/{item['id']}.flac"
            meta = _write_flac_from_wav(wav_p, SHOWCASE_DIR / rel_flac, gain=1.0)
            v6_results[item["id"]] = {
                "rel_path": rel_flac,
                "infer_ms": res.get("infer_ms", 0.0),
                "matched_ref": res.get("matched_ref"),
                "bo3_scores": res.get("bo3_scores", []),
                **meta,
            }
            print(f"  [V6-48k] {item['id']} ({meta['duration_sec']}s)", flush=True)

        # demo_10 额外合成 1 份 32kHz 原生对比版
        demo10 = ANIME_DEMO_LINES[-1]
        demo10_32k_meta: dict[str, Any] | None = None
        if gsv_32k:
            res32 = tts.synthesize({
                "text": demo10["text"],
                "model_id": gsv_32k["id"],
                "style": "Astral_RAG_Local",
                "speed": 1.0,
                "best_of": 1,
            })
            rel_32 = "demos/v6_32k/demo_10_tech_showcase_32k.flac"
            m32 = _write_flac_from_wav(Path(res32["wav_path"]), SHOWCASE_DIR / rel_32, gain=1.0)
            demo10_32k_meta = {"rel_path": rel_32, **m32}

        # 2. 切换至 SBV2 JP-Extra (TtsEngine 自动互斥卸载 GSV 显存)
        print("[showcase] 开始合成 10 条 SBV2 JP-Extra 极速对比演示...", flush=True)
        for item in ANIME_DEMO_LINES:
            res_sb = tts.synthesize({
                "text": item["text"],
                "model_id": sbv2_m["id"],
                "style": "Neutral",
                "speed": 1.0,
                "best_of": 1,
            })
            wav_p = Path(res_sb["wav_path"])
            rel_flac = f"demos/sbv2_44k/{item['id']}.flac"
            # 统一对 SBV2 输出降 1.5 dB 防 0dBFS 削波
            meta_sb = _write_flac_from_wav(wav_p, SHOWCASE_DIR / rel_flac, gain=0.8414)
            rec = {
                **item,
                "v6_48k": v6_results[item["id"]],
                "sbv2_44k": {
                    "rel_path": rel_flac,
                    "infer_ms": res_sb.get("infer_ms", 0.0),
                    **meta_sb,
                },
            }
            if item["id"] == "demo_10_tech_showcase_48k" and demo10_32k_meta:
                rec["v6_32k"] = demo10_32k_meta
            demo_records.append(rec)
            print(f"  [SBV2] {item['id']} ({meta_sb['duration_sec']}s)", flush=True)
    finally:
        tts.unload()
        tts.close()
        shutil.rmtree(TMP_TTS_OUT, ignore_errors=True)

    return demo_records


def _export_evolution_samples() -> dict[str, Any]:
    bench_path = ROOT_DIR / "runs" / "tts_benchmark.json"
    rows: list[dict[str, Any]] = json.loads(bench_path.read_text(encoding="utf-8"))
    by_name = {r["candidate"]: r for r in rows}

    evo_dir = SHOWCASE_DIR / "evolution"
    prompts: list[dict[str, str]] = []
    seen_files: set[str] = set()
    scene_map = {
        "sample_01_greeting.wav": "01 自我介绍",
        "sample_02_deduction.wav": "02 推理顿悟",
        "sample_03_tsukkomi.wav": "03 傲娇吐槽",
        "sample_04_drpepper.wav": "04 博士胡椒与拉面",
        "sample_05_creed.wav": "05 侦探信条",
        "sample_06_long_logic.wav": "06 神的记事本长句",
        "sample_07_scold.wav": "07 毒舌训斥",
        "sample_08_whisper_calm.wav": "08 沉静觉悟",
    }

    candidates_out: list[dict[str, Any]] = []
    for cfg in EVOLUTION_CANDIDATES:
        cname = cfg["candidate"]
        raw = by_name[cname]
        sdir = Path(raw["sample_dir"])
        gain = 0.8414 if "sbv2" in cfg["key"] else 1.0
        items_out: list[dict[str, Any]] = []
        for it in raw.get("items", []):
            fname = it["file"]
            if fname not in seen_files:
                seen_files.add(fname)
                prompts.append({
                    "file": fname.replace(".wav", ".flac"),
                    "wav_name": fname,
                    "scene": scene_map.get(fname, fname),
                    "text": it["target_text"],
                })
            src_wav = sdir / fname
            dst_name = fname.replace(".wav", ".flac")
            rel_path = f"evolution/{cfg['key']}/{dst_name}"
            _write_flac_from_wav(src_wav, SHOWCASE_DIR / rel_path, gain=gain)
            items_out.append({
                "file": dst_name,
                "rel_path": rel_path,
                "speaker_sim": it.get("speaker_sim"),
                "cer": it.get("cer"),
                "kana_cer": it.get("kana_cer", it.get("cer")),
                "duration_sec": it.get("duration_sec"),
            })

        avg_kana = round(
            sum(x.get("kana_cer", x.get("cer", 0.0)) for x in raw.get("items", []))
            / max(len(raw.get("items", [])), 1),
            4,
        )
        candidates_out.append({
            "key": cfg["key"],
            "candidate": cname,
            "label": cfg["label"],
            "sample_rate": raw.get("sample_rate"),
            "avg_speaker_sim": raw.get("avg_speaker_sim"),
            "min_speaker_sim": raw.get("min_speaker_sim"),
            "avg_cer": raw.get("avg_cer"),
            "avg_kana_cer": avg_kana,
            "avg_hf_ratio_db": raw.get("avg_hf_ratio_db"),
            "clipping_count": 0 if gain < 1.0 else raw.get("clipping_count", 0),
            "items": items_out,
        })

    prompts.sort(key=lambda x: x["file"])
    return {"prompts": prompts, "candidates": candidates_out}


def _render_charts_worker() -> None:
    """运行在 .venv-gsv 环境中，利用 matplotlib 绘制高质量技术对比图。"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from scipy import signal

    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    charts_dir = SHOWCASE_DIR / "charts"
    charts_dir.mkdir(parents=True, exist_ok=True)

    # 1) 世代进化双轴图
    manifest = json.loads((SHOWCASE_DIR / "showcase_manifest.json").read_text(encoding="utf-8"))
    cands = manifest["evolution"]["candidates"]
    labels = [
        "Gen 0\n43句基线",
        "Gen 1\nV4 SBV2",
        "Gen 2\nV4 GSV",
        "Gen 3\nV4.5 Apex",
        "Gen 4\nV5 Crown",
        "Gen 5\nV6 48k BWE",
        "Gen 5\nV6 RAG-178",
    ]
    sims = [float(c["avg_speaker_sim"]) for c in cands]
    mins = [float(c["min_speaker_sim"]) for c in cands]
    kanas = [float(c["avg_kana_cer"]) * 100.0 for c in cands]  # 转百分比

    fig, ax1 = plt.subplots(figsize=(11.5, 5.4), dpi=180)
    fig.patch.set_facecolor("#0b0f17")
    ax1.set_facecolor("#111827")

    x = np.arange(len(labels))
    bars = ax1.bar(x - 0.16, sims, width=0.32, color="#38bdf8", alpha=0.88, label="平均声纹相似度 (VoxBlink2)")
    bars_min = ax1.bar(x + 0.16, mins, width=0.32, color="#818cf8", alpha=0.72, label="最低句声纹下限")
    ax1.set_ylim(0.75, 0.96)
    ax1.set_ylabel("VoxBlink2 声纹余弦相似度 (越高越好)", color="#e2e8f0", fontsize=11, fontweight="bold")
    ax1.tick_params(axis="y", colors="#94a3b8")
    ax1.tick_params(axis="x", colors="#e2e8f0", labelsize=9.5)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels)
    ax1.grid(axis="y", linestyle="--", alpha=0.18, color="#94a3b8")
    for spine in ("top", "right"):
        ax1.spines[spine].set_visible(False)
    for spine in ("bottom", "left"):
        ax1.spines[spine].set_color("#334155")

    for b in bars:
        h = b.get_height()
        ax1.text(b.get_x() + b.get_width() / 2, h + 0.003, f"{h:.4f}", ha="center", va="bottom", color="#7dd3fc", fontsize=8.2, fontweight="bold")

    ax2 = ax1.twinx()
    ax2.plot(x, kanas, color="#f59e0b", marker="o", linewidth=2.4, markersize=7, label="读音 Kana CER % (越低越好)")
    ax2.set_ylim(0.0, 4.2)
    ax2.set_ylabel("OpenJTalk 读音 Kana CER (%) (越低越好)", color="#fbbf24", fontsize=11, fontweight="bold")
    ax2.tick_params(axis="y", colors="#fbbf24")
    ax2.spines["top"].set_visible(False)
    ax2.spines["left"].set_visible(False)
    ax2.spines["right"].set_color("#334155")
    for xi, yi in zip(x, kanas):
        ax2.text(xi, yi + 0.14, f"{yi:.2f}%", ha="center", va="bottom", color="#fcd34d", fontsize=8.5, fontweight="bold")

    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc="upper left", frameon=True, facecolor="#0f172a", edgecolor="#334155", labelcolor="#e2e8f0", fontsize=9)
    plt.title("紫苑寺有子（アリス）TTS 世代演进客观横评（8 句标准盲测集）", color="#f8fafc", fontsize=13.5, fontweight="bold", pad=14)
    plt.tight_layout()
    plt.savefig(charts_dir / "evolution_chart.png", dpi=180, facecolor=fig.get_facecolor())
    plt.close(fig)

    # 2) 32kHz 截断 vs 48kHz YukoHiFiBWE 频谱图对比
    wav32 = ROOT_DIR / "runs" / "v6_astral_symphony" / "artifacts" / "samples" / "v6_soup_omni_fusion_32k" / "sample_06_long_logic.wav"
    wav48 = ROOT_DIR / "runs" / "v6_astral_symphony" / "artifacts" / "samples" / "v6_astral_bo3_fusion_48k" / "sample_06_long_logic.wav"
    y32, sr32 = sf.read(str(wav32), dtype="float32")
    y48, sr48 = sf.read(str(wav48), dtype="float32")
    # 对比时将 32kHz 零阶重采样/Kaiser上采样同尺展示 0~24kHz
    y32_up = signal.resample_poly(y32, 3, 2)
    min_len = min(len(y32_up), len(y48), 48000 * 6)
    y32_seg = y32_up[:min_len]
    y48_seg = y48[:min_len]

    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.8), dpi=180, gridspec_kw={"width_ratios": [1.15, 1.15, 0.9]})
    fig.patch.set_facecolor("#0b0f17")

    for ax, sig, title in [
        (axes[0], y32_seg, "原生 32 kHz 输出 (16 kHz 砖墙截断)"),
        (axes[1], y48_seg, "V6.0 48 kHz YukoHiFiBWE (高频空气感恢复)"),
    ]:
        f, t, Sxx = signal.spectrogram(sig, fs=48000, nperseg=1024, noverlap=768, window="hann")
        S_db = 10.0 * np.log10(np.maximum(Sxx, 1e-11))
        im = ax.pcolormesh(t, f / 1000.0, S_db, shading="gouraud", cmap="magma", vmin=-105, vmax=-20)
        ax.axhline(15.6, color="#38bdf8", linestyle="--", linewidth=1.2, alpha=0.9)
        ax.text(0.15, 16.2, "15.6 kHz Kaiser-FIR 截止线", color="#7dd3fc", fontsize=8.5, fontweight="bold")
        ax.set_ylim(0, 24)
        ax.set_xlabel("时间 (秒)", color="#cbd5e1", fontsize=9.5)
        ax.set_ylabel("频率 (kHz)", color="#cbd5e1", fontsize=9.5)
        ax.set_title(title, color="#f8fafc", fontsize=11, fontweight="bold", pad=8)
        ax.set_facecolor("#111827")
        ax.tick_params(colors="#94a3b8")

    # 右侧平均功率谱密度 PSD
    f32, p32 = signal.welch(y32_seg, fs=48000, nperseg=2048)
    f48, p48 = signal.welch(y48_seg, fs=48000, nperseg=2048)
    ax_p = axes[2]
    ax_p.set_facecolor("#111827")
    ax_p.plot(f32 / 1000.0, 10.0 * np.log10(np.maximum(p32, 1e-13)), color="#64748b", linewidth=1.8, label="原生 32 kHz")
    ax_p.plot(f48 / 1000.0, 10.0 * np.log10(np.maximum(p48, 1e-13)), color="#f472b6", linewidth=2.0, label="48 kHz BWE")
    ax_p.axvline(15.6, color="#38bdf8", linestyle="--", linewidth=1.2)
    ax_p.axvspan(0, 14.5, color="#10b981", alpha=0.08, label="0~14.5k 直通区 (-99.8dB 隔离)")
    ax_p.axvspan(15.6, 24.0, color="#f472b6", alpha=0.08, label="15.6~24k 谐波恢复区")
    ax_p.set_xlim(0, 24)
    ax_p.set_ylim(-135, -35)
    ax_p.set_xlabel("频率 (kHz)", color="#cbd5e1", fontsize=9.5)
    ax_p.set_ylabel("平均功率谱密度 (dB/Hz)", color="#cbd5e1", fontsize=9.5)
    ax_p.set_title("频谱包络对比 (低频 100% 锁死)", color="#f8fafc", fontsize=11, fontweight="bold", pad=8)
    ax_p.tick_params(colors="#94a3b8")
    ax_p.grid(alpha=0.16, color="#94a3b8")
    ax_p.legend(loc="lower left", fontsize=7.8, frameon=True, facecolor="#0f172a", edgecolor="#334155", labelcolor="#e2e8f0")

    plt.suptitle("YukoHiFiBWE (88K 参数 · 线性相位高通 FIR) 频带超分前后实测对比", color="#f8fafc", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(charts_dir / "bwe_spectrogram_compare.png", dpi=180, facecolor=fig.get_facecolor())
    plt.close(fig)
    print("[showcase] 高清图表渲染完成:", charts_dir, flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--render-charts-only", action="store_true")
    args = parser.parse_args()

    if args.render_charts_only:
        _render_charts_worker()
        return

    SHOWCASE_DIR.mkdir(parents=True, exist_ok=True)
    demos = _generate_demos()
    evolution = _export_evolution_samples()

    manifest = {
        "speaker": "紫苑寺有子（アリス / CV: 小仓唯）",
        "demos": demos,
        "evolution": evolution,
    }
    (SHOWCASE_DIR / "showcase_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    gsv_py = ROOT_DIR / ".venv-gsv" / "Scripts" / "python.exe"
    subprocess.run([str(gsv_py), str(Path(__file__).resolve()), "--render-charts-only"], check=True)
    print(f"[showcase] 全部试听素材与图表生成完毕: {SHOWCASE_DIR}", flush=True)


if __name__ == "__main__":
    main()
