"""创建独立隔离的人声提纯环境 (.venv-purify) 并支持断点续传预下载 Mel-Band-RoFormer 三大掩码分离模型。

运行方式:
    .\\.venv\\Scripts\\python.exe scripts\\setup_purifier.py
不会触碰主环境 .venv 中的 onnxruntime-gpu 与定制版 faster-whisper。
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PURIFY_VENV = ROOT / ".venv-purify"
PURIFY_PYTHON = PURIFY_VENV / ("Scripts/python.exe" if os.name == "nt" else "bin/python")

MIRRORS = (
    "https://github.com/nomadkaraoke/python-audio-separator/releases/download/model-configs",
    "https://github.com/TRvlvr/model_repo/releases/download/all_public_uvr_models",
)

ROFORMER_ARTIFACTS = {
    "bgm": [
        "vocals_mel_band_roformer.ckpt",
        "vocals_mel_band_roformer.yaml",
    ],
    "denoise": [
        "denoise_mel_band_roformer_aufr33_sdr_27.9959.ckpt",
        "denoise_mel_band_roformer_aufr33_sdr_27.9959_config.yaml",
    ],
    "dereverb": [
        "dereverb_mel_band_roformer_anvuew_sdr_19.1729.ckpt",
        "dereverb_mel_band_roformer_anvuew.yaml",
    ],
}


def run(cmd: list[str]) -> None:
    print(">>", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)


def ensure_venv() -> Path:
    uv = shutil.which("uv")
    if not uv:
        raise RuntimeError("未检测到 uv，请先安装 uv 包管理器")

    if not PURIFY_PYTHON.is_file():
        run([uv, "venv", str(PURIFY_VENV), "--python", "3.11"])

    chk = subprocess.run(
        [str(PURIFY_PYTHON), "-c", "import torch; assert torch.cuda.is_available() or '+cu' in torch.__version__"],
        capture_output=True,
    )
    if chk.returncode != 0:
        run([
            uv,
            "pip",
            "install",
            "--python",
            str(PURIFY_PYTHON),
            "torch",
            "torchaudio",
            "--index-url",
            "https://download.pytorch.org/whl/cu124",
        ])

    chk_sep = subprocess.run(
        [str(PURIFY_PYTHON), "-c", "import audio_separator, soundfile"],
        capture_output=True,
    )
    if chk_sep.returncode != 0:
        run([
            uv,
            "pip",
            "install",
            "--python",
            str(PURIFY_PYTHON),
            "audio-separator>=0.30.0",
            "onnxruntime",
            "soundfile",
        ])

    return PURIFY_PYTHON


def resumable_fetch(filename: str, dest_dir: Path) -> Path:
    target = dest_dir / filename
    if target.is_file() and target.stat().st_size > 256:
        print(f"[purifier] 已存在并跳过: {filename} ({target.stat().st_size:,} bytes)", flush=True)
        return target

    part = dest_dir / f"{filename}.part"
    curl = shutil.which("curl.exe") or shutil.which("curl")
    if not curl:
        raise RuntimeError("未找到 curl，无法执行断点续传下载")

    last_err: Exception | None = None
    for base_url in MIRRORS:
        url = f"{base_url}/{filename}"
        for attempt in range(1, 9):
            try:
                print(f"[purifier] 正在断点续传 {filename} (源={base_url.split('/')[3]}, 尝试 #{attempt}) ...", flush=True)
                subprocess.run(
                    [
                        curl,
                        "-fL",
                        "-C",
                        "-",
                        "--retry",
                        "8",
                        "--retry-delay",
                        "2",
                        "--connect-timeout",
                        "20",
                        "-o",
                        str(part),
                        url,
                    ],
                    check=True,
                )
                if part.is_file() and part.stat().st_size > 0:
                    os.replace(part, target)
                    return target
            except Exception as exc:
                last_err = exc
                continue

    raise RuntimeError(f"下载失败 {filename}: {last_err}")


def download_and_verify(py_exe: Path, model_dir: Path, keys: list[str]) -> dict:
    roformer_dir = (model_dir / "roformer").resolve()
    roformer_dir.mkdir(parents=True, exist_ok=True)

    for k in keys:
        for fname in ROFORMER_ARTIFACTS[k]:
            resumable_fetch(fname, roformer_dir)

    ckpts = {k: ROFORMER_ARTIFACTS[k][0] for k in keys}
    verify_code = """
import json, sys, torch
from pathlib import Path
from audio_separator.separator import Separator

out_dir = Path(sys.argv[1])
ckpts = json.loads(sys.argv[2])
sep = Separator(model_file_dir=str(out_dir), log_level=40)
info = {"cuda": torch.cuda.is_available(), "torch": torch.__version__, "models": {}}

for key, ckpt in ckpts.items():
    sep.load_model(model_filename=ckpt)
    info["models"][key] = {
        "checkpoint": ckpt,
        "ready": True,
        "size": (out_dir / ckpt).stat().st_size,
    }

(out_dir / "ready.json").write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
print(json.dumps(info, ensure_ascii=False), flush=True)
"""
    subprocess.run([str(py_exe), "-c", verify_code, str(roformer_dir), json.dumps(ckpts)], check=True)
    return json.loads((roformer_dir / "ready.json").read_text(encoding="utf-8"))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", default=str(ROOT / "data" / "models"))
    parser.add_argument(
        "--models",
        nargs="+",
        choices=["all", "bgm", "denoise", "dereverb"],
        default=["all"],
    )
    args = parser.parse_args()
    keys = list(ROFORMER_ARTIFACTS.keys()) if "all" in args.models else args.models

    py_exe = ensure_venv()
    summary = download_and_verify(py_exe, Path(args.model_dir), keys)
    print("Mel-Band-RoFormer 隔离提纯引擎全部就绪:", json.dumps(summary, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
