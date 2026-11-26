"""V6.0 Astral Symphony 消融实验试听批量合成脚本（运行于本机 RTX 4070 SUPER / .venv-gsv）。

输出 4 个直出消融组 + 2 个 Best-of-3 种子池：
1. `v6_soup_cur_fusion_32k`: S1-Soup + S2 Cur-Soup + 黄金多参考 Fusion_Default
2. `v6_soup_omni_fusion_32k`: S1-Soup + S2 Omni-Soup + 黄金多参考 Fusion_Default
3. `v6_soup_cur_rag178_32k`: S1-Soup + S2 Cur-Soup + 178 条全景真声 RAG 导演
4. `v6_soup_cur_rag178_48k`: S1-Soup + S2 Cur-Soup + RAG-178 + YukoHiFiBWE (48kHz)
5. `bo3_pool/v6_cur_fusion_48k_seed{42,777,2026}` -> 供评测脚本选出 `v6_astral_bo3_fusion_48k`
6. `bo3_pool/v6_cur_rag178_48k_seed{42,777,2026}` -> 供评测脚本选出 `v6_astral_bo3_rag178_48k`
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
V6_ART = ROOT / "runs" / "v6_astral_symphony" / "artifacts"
V6_WEIGHTS = V6_ART / "weights"
V6_REFS = V6_ART / "refs"
V6_RAG = V6_ART / "rag_refs"
V6_SAMPLES = V6_ART / "samples"
V6_BO3_POOL = V6_ART / "bo3_pool"

GSV_PY = ROOT / ".venv-gsv" / "Scripts" / "python.exe"
GSV_REPO = ROOT / "runs" / "gsv_runtime" / "GPT-SoVITS"
WORKER_SCRIPT = ROOT / "app" / "engines" / "_gsv_worker.py"

STANDARD_PROMPTS = [
    ("sample_01_greeting.wav", "私はアリス。ニート探偵だよ。よろしくね、ナルミ。"),
    ("sample_02_deduction.wav", "ふぅん、そういうことだったんだ。やっとパズルのピースが揃ったよ。"),
    ("sample_03_tsukkomi.wav", "ちょっと！勝手に部屋に入ってこないでって言ってるでしょ！"),
    ("sample_04_drpepper.wav", "ドクターペッパーとネギ抜きラーメン、ちゃんと買ってきてくれた？"),
    ("sample_05_creed.wav", "死者には代弁者が必要なんだ。それが探偵の役目だからね。"),
    ("sample_06_long_logic.wav", "あらかじめ神様のメモ帳に記されている事実に過ぎない。僕たちにできるのは、そこから失われた言葉を掘り起こすことだけだ。"),
    ("sample_07_scold.wav", "まったく、この程度のことで僕の時間を空費させないでくれたまえ。少しは観察力を養ったらどうだい？"),
    ("sample_08_whisper_calm.wav", "真の探偵は、俗人には理解されない仕事だからね。だから鳴海、君も覚悟を決めるんだ。"),
]


def _run_group(
    proc: subprocess.Popen[str],
    out_dir: Path,
    *,
    s1_ckpt: Path,
    s2_ckpt: Path,
    style: str,
    seed: int,
    use_rag: bool,
    bwe_ckpt: Path | None,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    prompts_rows: list[dict[str, Any]] = []
    timings: list[float] = []
    sr_out = 32000

    for fname, text in STANDARD_PROMPTS:
        wav_out = out_dir / fname
        req: dict[str, Any] = {
            "id": f"{out_dir.name}_{fname}_s{seed}",
            "version": "v2ProPlus",
            "s1_ckpt": str(s1_ckpt.resolve()),
            "s2_ckpt": str(s2_ckpt.resolve()),
            "refs_dir": str(V6_REFS.resolve()),
            "default_ref": "ref_05_scold_tsukkomi.wav",
            "output_wav": str(wav_out.resolve()),
            "text": text,
            "style": style,
            "speed": 1.0,
            "top_k": 15,
            "top_p": 1.0,
            "temperature": 0.85,
            "repetition_penalty": 1.35,
            "fragment_interval": 0.28,
            "seed": seed,
        }
        if use_rag:
            req["rag_dir"] = str(V6_RAG.resolve())
        if bwe_ckpt is not None:
            req["bwe_ckpt"] = str(bwe_ckpt.resolve())

        assert proc.stdin and proc.stdout
        proc.stdin.write(json.dumps(req, ensure_ascii=False) + "\n")
        proc.stdin.flush()
        line = proc.stdout.readline()
        if not line:
            raise RuntimeError(f"GSV worker 意外中断于 {out_dir.name}/{fname}")
        resp = json.loads(line)
        if not resp.get("ok"):
            raise RuntimeError(f"合成失败 {out_dir.name}/{fname}: {resp.get('error')}")
        sr_out = int(resp.get("sample_rate", 32000))
        timings.append(float(resp.get("infer_ms", 0.0)))
        prompts_rows.append({
            "file": fname,
            "text": text,
            "seed": seed,
            "style": style,
            "matched_ref": resp.get("matched_ref"),
            "bwe_enabled": resp.get("bwe_enabled", False),
        })

    (out_dir / "prompts.json").write_text(
        json.dumps(prompts_rows, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return {
        "dir": out_dir.name,
        "count": len(prompts_rows),
        "sample_rate": sr_out,
        "avg_infer_ms": round(sum(timings) / max(len(timings), 1), 1),
    }


def main() -> None:
    s1_soup = V6_WEIGHTS / "shionji_yuko_v6_s1soup.ckpt"
    s2_cur_soup = V6_WEIGHTS / "shionji_yuko_v6_cur_soup.pth"
    s2_omni_soup = V6_WEIGHTS / "shionji_yuko_v6_omni_soup.pth"
    bwe_ckpt = V6_WEIGHTS / "yuko_bwe_48k.pt"

    for p in (s1_soup, s2_cur_soup, s2_omni_soup, bwe_ckpt):
        if not p.is_file():
            raise FileNotFoundError(f"缺少 V6 核心权重: {p}")

    flags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
    proc = subprocess.Popen(
        [str(GSV_PY), "-u", str(WORKER_SCRIPT), str(GSV_REPO)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=sys.stderr,
        text=True,
        encoding="utf-8",
        creationflags=flags,
    )
    assert proc.stdin and proc.stdout
    try:
        proc.stdin.write(json.dumps({"cmd": "ping"}) + "\n")
        proc.stdin.flush()
        pong = json.loads(proc.stdout.readline())
        print("[Synth] Worker ready:", json.dumps(pong, ensure_ascii=False), flush=True)

        t0 = time.perf_counter()
        tasks = [
            # 1-4: 消融对比主线
            (V6_SAMPLES / "v6_soup_cur_fusion_32k", s2_cur_soup, "Fusion_Default", 42, False, None),
            (V6_SAMPLES / "v6_soup_omni_fusion_32k", s2_omni_soup, "Fusion_Default", 42, False, None),
            (V6_SAMPLES / "v6_soup_cur_rag178_32k", s2_cur_soup, "Astral_RAG_Local", 42, True, None),
            (V6_SAMPLES / "v6_soup_cur_rag178_48k", s2_cur_soup, "Astral_RAG_Local", 42, True, bwe_ckpt),
            # 5: Fusion 48kHz Bo3 种子池 (42, 777, 2026)
            (V6_BO3_POOL / "v6_cur_fusion_48k_seed42", s2_cur_soup, "Fusion_Default", 42, False, bwe_ckpt),
            (V6_BO3_POOL / "v6_cur_fusion_48k_seed777", s2_cur_soup, "Fusion_Default", 777, False, bwe_ckpt),
            (V6_BO3_POOL / "v6_cur_fusion_48k_seed2026", s2_cur_soup, "Fusion_Default", 2026, False, bwe_ckpt),
            # 6: RAG178 48kHz Bo3 补充种子池 (seed42 已由上面 v6_soup_cur_rag178_48k 生成!)
            (V6_BO3_POOL / "v6_cur_rag178_48k_seed777", s2_cur_soup, "Astral_RAG_Local", 777, True, bwe_ckpt),
            (V6_BO3_POOL / "v6_cur_rag178_48k_seed2026", s2_cur_soup, "Astral_RAG_Local", 2026, True, bwe_ckpt),
        ]

        results = []
        for idx, (out_dir, s2_path, style, seed, use_rag, bwe) in enumerate(tasks, 1):
            print(f"[Synth {idx}/{len(tasks)}] 生成 {out_dir.name} (seed={seed}, style={style}, bwe={bwe is not None}) ...", flush=True)
            res = _run_group(
                proc,
                out_dir,
                s1_ckpt=s1_soup,
                s2_ckpt=s2_path,
                style=style,
                seed=seed,
                use_rag=use_rag,
                bwe_ckpt=bwe,
            )
            results.append(res)
            print("  ->", json.dumps(res, ensure_ascii=False), flush=True)

        total_sec = round(time.perf_counter() - t0, 1)
        print(f"[Synth] 全部 {len(tasks)} 组 V6 试听生成完毕，总耗时 {total_sec}s！", flush=True)
    finally:
        try:
            proc.stdin.write(json.dumps({"cmd": "quit"}) + "\n")
            proc.stdin.flush()
            proc.wait(timeout=5)
        except Exception:
            proc.kill()


if __name__ == "__main__":
    main()
