"""运行于独立隔离环境 (.venv-sbv2) 的常驻 Style-Bert-VITS2 推理子进程。"""
from __future__ import annotations

import json
import os
import sys
import time
import traceback
from pathlib import Path

# 重定向第三方库普通打印至 stderr，保证协议管道纯 JSON 通信
PROTO_OUT = sys.stdout
sys.stdout = sys.stderr

_DIC_DIR = Path(__file__).resolve().parent.parent / "runs" / "sbv2_bert_cache" / "open_jtalk_dic_utf_8-1.11"
if (_DIC_DIR / "sys.dic").is_file():
    os.environ["OPEN_JTALK_DICT_DIR"] = str(_DIC_DIR)

import numpy as np  # noqa: E402
import soundfile as sf  # noqa: E402
import torch  # noqa: E402
from style_bert_vits2.constants import Languages  # noqa: E402
from style_bert_vits2.nlp import bert_models  # noqa: E402
from style_bert_vits2.tts_model import TTSModel  # noqa: E402


def main() -> None:
    bert_dir = Path(sys.argv[1]).resolve()
    use_cuda = torch.cuda.is_available()
    device = "cuda" if use_cuda else "cpu"
    gpu_name = torch.cuda.get_device_name(0) if use_cuda else "CPU"

    bert_loaded = False
    current_ckpt: str | None = None
    tts_model: TTSModel | None = None

    for raw_line in sys.stdin:
        line = raw_line.strip()
        if not line:
            continue
        req = json.loads(line)
        cmd = req.get("cmd")
        if cmd == "ping":
            PROTO_OUT.write(json.dumps({"ok": True, "device": device, "gpu": gpu_name}) + "\n")
            PROTO_OUT.flush()
            continue
        if cmd == "quit":
            break

        req_id = req.get("id", "")
        try:
            if not bert_loaded:
                import pyopenjtalk

                if (_DIC_DIR / "sys.dic").is_file():
                    pyopenjtalk.OPEN_JTALK_DICT_DIR = str(_DIC_DIR).encode("utf-8")
                pyopenjtalk.run_frontend("テスト")
                bert_ref = str(bert_dir) if (bert_dir / "pytorch_model.bin").is_file() else "ku-nlp/deberta-v2-large-japanese-char-wwm"
                bert_models.load_model(Languages.JP, bert_ref)
                if use_cuda:
                    bert_models.transfer_model(Languages.JP, "cuda")
                bert_models.load_tokenizer(Languages.JP, bert_ref)
                bert_loaded = True

            ckpt_path = Path(req["model_path"]).resolve()
            cfg_path = Path(req["config_path"]).resolve()
            style_path = Path(req["style_vec_path"]).resolve()
            out_path = Path(req["output_wav"]).resolve()

            ckpt_key = str(ckpt_path)
            if tts_model is None or current_ckpt != ckpt_key:
                if tts_model is not None:
                    tts_model.unload()
                tts_model = TTSModel(
                    model_path=ckpt_path,
                    config_path=cfg_path,
                    style_vec_path=style_path,
                    device=device,
                )
                tts_model.load()
                current_ckpt = ckpt_key

            text = str(req["text"]).strip()
            style = str(req.get("style") or "Neutral")
            if style not in tts_model.style2id:
                style = next(iter(tts_model.style2id.keys()), "Neutral")

            assist_text = str(req.get("assist_text") or "").strip()
            t0 = time.perf_counter()
            sr, audio = tts_model.infer(
                text=text,
                language=Languages.JP,
                style=style,
                style_weight=float(req.get("style_weight", 1.0)),
                sdp_ratio=float(req.get("sdp_ratio", 0.2)),
                noise=float(req.get("noise", 0.6)),
                noise_w=float(req.get("noise_w", 0.8)),
                length=float(req.get("length", 1.0)),
                line_split=bool(req.get("line_split", True)),
                split_interval=float(req.get("split_interval", 0.5)),
                assist_text=assist_text if assist_text else None,
                assist_text_weight=float(req.get("assist_text_weight", 0.7)),
                use_assist_text=bool(assist_text),
                pitch_scale=float(req.get("pitch_scale", 1.0)),
                intonation_scale=float(req.get("intonation_scale", 1.0)),
            )
            infer_ms = round((time.perf_counter() - t0) * 1000.0, 1)

            arr = np.asarray(audio, dtype=np.float32)
            if arr.ndim > 1:
                arr = arr.squeeze()
            if arr.size and float(np.max(np.abs(arr))) > 1.5:
                arr = arr / 32768.0

            out_path.parent.mkdir(parents=True, exist_ok=True)
            tmp_out = out_path.with_suffix(".tmp.wav")
            sf.write(str(tmp_out), arr, int(sr), subtype="PCM_16", format="WAV")
            os.replace(tmp_out, out_path)

            PROTO_OUT.write(
                json.dumps({
                    "id": req_id,
                    "ok": True,
                    "device": device,
                    "gpu": gpu_name,
                    "sample_rate": int(sr),
                    "duration_sec": round(len(arr) / float(sr), 3) if sr else 0.0,
                    "infer_ms": infer_ms,
                })
                + "\n"
            )
            PROTO_OUT.flush()
        except Exception as exc:
            PROTO_OUT.write(
                json.dumps({
                    "id": req_id,
                    "ok": False,
                    "error": f"{type(exc).__name__}: {exc}",
                    "trace": traceback.format_exc()[-2000:],
                })
                + "\n"
            )
            PROTO_OUT.flush()


if __name__ == "__main__":
    main()
