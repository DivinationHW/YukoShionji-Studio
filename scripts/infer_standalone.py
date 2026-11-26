# -*- coding: utf-8 -*-
"""紫苑寺有子（アリス）独立轻量命令行推理脚本。

无需启动完整 Web 工坊即可直接加载公开模型包（V6.0 Astral Symphony 48kHz / SBV2 JP-Extra）
执行高质量日语 TTS 合成。
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
from typing import Any

import numpy as np
import soundfile as sf

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))


def _resolve_gsv_bundle(model_dir: Path, variant: str) -> dict[str, Any]:
    bundle_file = model_dir / "gsv_bundle.json"
    if not bundle_file.is_file():
        raise FileNotFoundError(f"未找到 gsv_bundle.json: {bundle_file}")
    payload = json.loads(bundle_file.read_text(encoding="utf-8"))
    bundles = payload.get("bundles") or []
    if not bundles:
        raise RuntimeError(f"gsv_bundle.json 中没有可用模型配置: {bundle_file}")
    for b in bundles:
        if b.get("id") == variant:
            return b
    return bundles[0]


def _run_gsv(args: argparse.Namespace) -> None:
    model_dir = args.model_dir.resolve()
    bundle = _resolve_gsv_bundle(model_dir, args.variant)

    gsv_repo = args.gsv_repo
    if gsv_repo is None:
        cand = ROOT_DIR / "runs" / "gsv_runtime" / "GPT-SoVITS"
        if cand.is_dir():
            gsv_repo = cand
    if gsv_repo is None or not gsv_repo.is_dir():
        raise FileNotFoundError(
            "请通过 --gsv-repo 指定 GPT-SoVITS 源码根目录（例如 ./GPT-SoVITS）"
        )

    gsv_repo = gsv_repo.resolve()
    inner_pkg = gsv_repo / "GPT_SoVITS"
    for p in (str(gsv_repo), str(inner_pkg)):
        if p not in sys.path:
            sys.path.insert(0, p)

    # 跳过中文 g2pw 延迟导入开销（纯日语推理不经过 g2pw）
    import types

    stub = types.ModuleType("text.g2pw")
    stub.G2PWPinyin = lambda *a, **kw: None  # type: ignore[attr-defined]
    stub.correct_pronunciation = lambda *a, **kw: None  # type: ignore[attr-defined]
    sys.modules.setdefault("text.g2pw", stub)
    sys.modules.setdefault("GPT_SoVITS.text.g2pw", stub)

    import torch
    from GPT_SoVITS.TTS_infer_pack.TTS import TTS, TTS_Config  # type: ignore
    from app.engines._gsv_worker import _route_reference  # type: ignore
    from app.engines.rag_director import AstralRagDirector  # type: ignore

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    is_half = device == "cuda"

    s1_ckpt = (model_dir / bundle["s1_ckpt"]).resolve()
    s2_ckpt = (model_dir / bundle["s2_ckpt"]).resolve()
    refs_dir = (model_dir / bundle["refs_dir"]).resolve()
    rag_dir = (model_dir / bundle["rag_dir"]).resolve() if bundle.get("rag_dir") else None
    bwe_ckpt = (model_dir / bundle["bwe_ckpt"]).resolve() if (bundle.get("bwe_ckpt") and not args.no_bwe) else None

    cfg_dict: dict[str, Any] = {
        "device": device,
        "is_half": is_half,
        "version": bundle.get("version", "v2ProPlus"),
        "t2s_weights_path": str(s1_ckpt),
        "vits_weights_path": str(s2_ckpt),
    }
    cnhubert_dir = gsv_repo / "GPT_SoVITS" / "pretrained_models" / "chinese-hubert-base"
    bert_dir = gsv_repo / "GPT_SoVITS" / "pretrained_models" / "chinese-roberta-wwm-ext-large"
    if cnhubert_dir.is_dir():
        cfg_dict["cnhuhbert_base_path"] = str(cnhubert_dir)
    if bert_dir.is_dir():
        cfg_dict["bert_base_path"] = str(bert_dir)

    tts = TTS(TTS_Config({"custom": cfg_dict}))
    rag_director = AstralRagDirector(rag_dir) if (rag_dir and rag_dir.is_dir()) else None

    main_ref, prompt_text, aux_refs, meta = _route_reference(
        text=args.text,
        style=args.style,
        default_ref=bundle.get("default_ref", "ref_05_scold_tsukkomi.wav"),
        refs_dir=refs_dir,
        rag_director=rag_director,
        explicit_ref_wav=args.explicit_ref,
    )

    dp = bundle.get("default_params") or {}
    gen = tts.run({
        "text": args.text,
        "text_lang": "all_ja",
        "ref_audio_path": main_ref,
        "aux_ref_audio_paths": aux_refs,
        "prompt_text": prompt_text,
        "prompt_lang": "all_ja",
        "top_k": int(dp.get("top_k", 15)),
        "top_p": float(dp.get("top_p", 1.0)),
        "temperature": float(dp.get("temperature", 0.85)),
        "text_split_method": "cut5",
        "batch_size": 1,
        "speed_factor": float(args.speed),
        "fragment_interval": float(dp.get("fragment_interval", 0.28)),
        "seed": int(args.seed),
        "parallel_infer": True,
        "repetition_penalty": float(dp.get("repetition_penalty", 1.35)),
    })

    sr: int | None = None
    audio: Any = None
    for sr, audio in gen:
        pass
    if sr is None or audio is None:
        raise RuntimeError("GPT-SoVITS 未返回有效音频")

    arr = np.asarray(audio, dtype=np.float32).squeeze()
    if arr.size and float(np.max(np.abs(arr))) > 1.5:
        arr = arr / 32768.0

    bwe_used = False
    if bwe_ckpt is not None and bwe_ckpt.is_file() and int(sr) == 32000:
        from app.dsp.hifi_bwe import load_bwe_model

        bwe_model = load_bwe_model(bwe_ckpt, device=device)
        arr = bwe_model.enhance_32k_numpy(arr)
        sr = 48000
        bwe_used = True

    arr = np.clip(arr, -0.99, 0.99)
    out_path = args.out.resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(out_path), arr, int(sr), subtype="PCM_16", format="WAV")
    print(
        json.dumps(
            {
                "engine": "gsv",
                "variant": bundle.get("id"),
                "sample_rate": int(sr),
                "bwe_enabled": bwe_used,
                "matched_ref": meta,
                "out": str(out_path),
            },
            ensure_ascii=False,
            indent=2,
        )
    )


def _run_sbv2(args: argparse.Namespace) -> None:
    import torch
    from style_bert_vits2.constants import Languages  # type: ignore
    from style_bert_vits2.nlp import bert_models  # type: ignore
    from style_bert_vits2.tts_model import TTSModel  # type: ignore

    model_dir = args.model_dir.resolve()
    ckpts = sorted(model_dir.glob("*.safetensors"))
    if not ckpts:
        raise FileNotFoundError(f"未在 {model_dir} 找到 .safetensors 权重")
    ckpt_path = ckpts[0]
    cfg_path = model_dir / "config.json"
    style_path = model_dir / "style_vectors.npy"

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    bert_ref = str(args.bert_dir.resolve()) if (args.bert_dir and args.bert_dir.is_dir()) else "ku-nlp/deberta-v2-large-japanese-char-wwm"
    bert_models.load_model(Languages.JP, bert_ref)
    if device == "cuda":
        bert_models.transfer_model(Languages.JP, "cuda")
    bert_models.load_tokenizer(Languages.JP, bert_ref)

    tts_model = TTSModel(
        model_path=ckpt_path,
        config_path=cfg_path,
        style_vec_path=style_path,
        device=device,
    )
    tts_model.load()
    style = args.style if args.style in tts_model.style2id else next(iter(tts_model.style2id.keys()), "Neutral")

    sr, audio = tts_model.infer(
        text=args.text,
        language=Languages.JP,
        style=style,
        length=round(1.0 / max(0.5, min(2.0, float(args.speed))), 4),
        line_split=True,
        split_interval=0.5,
    )
    arr = np.asarray(audio, dtype=np.float32).squeeze()
    if arr.size and float(np.max(np.abs(arr))) > 1.5:
        arr = arr / 32768.0
    # 施加 -1.5 dB 防削波安全余量
    arr = np.clip(arr * 0.8414, -0.99, 0.99)

    out_path = args.out.resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(out_path), arr, int(sr), subtype="PCM_16", format="WAV")
    print(
        json.dumps(
            {
                "engine": "sbv2",
                "checkpoint": ckpt_path.name,
                "style": style,
                "sample_rate": int(sr),
                "out": str(out_path),
            },
            ensure_ascii=False,
            indent=2,
        )
    )


def main() -> None:
    os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")
    parser = argparse.ArgumentParser(description="紫苑寺有子（アリス）独立 TTS 命令行推理脚本")
    parser.add_argument("--engine", choices=["gsv", "sbv2"], default="gsv", help="推理引擎: gsv(V6.0) 或 sbv2")
    parser.add_argument("--model-dir", type=Path, required=True, help="模型目录（例如 v6_astral_symphony 或 v4_sbv2_jp_extra）")
    parser.add_argument("--variant", type=str, default="v6_astral_omni_48k", help="gsv_bundle.json 中的模型 ID")
    parser.add_argument("--gsv-repo", type=Path, default=None, help="GPT-SoVITS 源码仓库路径")
    parser.add_argument("--bert-dir", type=Path, default=None, help="本地 Japanese DeBERTa 缓存目录（可选）")
    parser.add_argument("--text", type=str, required=True, help="待合成的日语文本")
    parser.add_argument("--style", type=str, default="Astral_RAG_Local", help="情绪或导演模式")
    parser.add_argument("--explicit-ref", type=str, default=None, help="显式指定参考音频文件名（可选）")
    parser.add_argument("--speed", type=float, default=1.0, help="语速倍率 (0.6~1.6)")
    parser.add_argument("--seed", type=int, default=42, help="GSV 推理随机种子")
    parser.add_argument("--no-bwe", action="store_true", help="关闭 YukoHiFiBWE 48kHz 超分，输出原生 32kHz")
    parser.add_argument("--device", type=str, default=None, help="cuda 或 cpu（默认自动检测）")
    parser.add_argument("--out", type=Path, default=Path("output.wav"), help="输出 WAV 路径")
    args = parser.parse_args()

    if args.engine == "gsv":
        _run_gsv(args)
    else:
        _run_sbv2(args)


if __name__ == "__main__":
    main()
