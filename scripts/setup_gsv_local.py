# -*- coding: utf-8 -*-
"""本机 RTX 4070 SUPER GPT-SoVITS (v2ProPlus) 隔离推理运行时自动装配脚本。

职责：
1. 确保 runs/gsv_runtime/GPT-SoVITS 源码仓库就位；
2. 使用 uv 创建独立 Python 3.11 环境 .venv-gsv（与主后端 .venv 及 .venv-sbv2 完全隔离）；
3. 安装 PyTorch 2.7.1+cu128 与 Windows 兼容的 GPT-SoVITS 推理依赖；
4. 从 HuggingFace (lj1995/GPT-SoVITS) 拉取 v2ProPlus 必需预训练底座；
5. 预建 fast_langdetect 目录、预热 pyopenjtalk 日语词典并校验 CUDA + TTS 导入。
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
RUNTIME_DIR = ROOT_DIR / "runs" / "gsv_runtime"
GSV_REPO = RUNTIME_DIR / "GPT-SoVITS"
VENV_DIR = ROOT_DIR / ".venv-gsv"
VENV_PY = VENV_DIR / "Scripts" / "python.exe"

BASE_DEPS = [
    "setuptools<81",
    "numpy<2.0",
    "scipy",
    "librosa==0.10.2",
    "numba",
    "resampy",
    "soundfile",
    "pytorch-lightning>=2.4",
    "gradio>=4.32,<5",
    "gradio-client>=1.0,<2",
    "ffmpeg-python",
    "onnxruntime-gpu",
    "tqdm",
    "cn2an",
    "pypinyin",
    "pyopenjtalk-dict",
    "g2p_en",
    "modelscope",
    "sentencepiece",
    "transformers>=4.51,<5",
    "peft<0.18.0",
    "chardet",
    "PyYAML",
    "psutil",
    "jieba",
    "split-lang",
    "fast_langdetect>=0.3.1",
    "wordsegment",
    "rotary_embedding_torch",
    "x_transformers",
    "torchmetrics<=1.5",
    "pydantic<=2.10.6",
    "ctranslate2>=4.0,<5",
    "av>=11",
    "huggingface_hub",
    "einops",
    "omegaconf",
    "ToJyutping",
    "g2pk2",
    "ko_pron",
    "funasr>=1.3.7",
]


def _run(cmd: list[str], cwd: Path | None = None, env: dict[str, str] | None = None) -> None:
    print(f"[setup-gsv] RUN: {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, cwd=str(cwd or ROOT_DIR), env=env, check=True)


def _ensure_repo() -> None:
    RUNTIME_DIR.mkdir(parents=True, exist_ok=True)
    if (GSV_REPO / ".git").exists():
        print(f"[setup-gsv] GPT-SoVITS 源码已存在: {GSV_REPO}", flush=True)
        return
    _run(["git", "clone", "--depth", "1", "https://github.com/RVC-Boss/GPT-SoVITS.git", str(GSV_REPO)])


def _ensure_venv() -> None:
    uv_bin = shutil.which("uv")
    if not uv_bin:
        raise RuntimeError("未找到 uv 命令，无法创建隔离环境 .venv-gsv")
    if not VENV_PY.is_file():
        _run([uv_bin, "venv", str(VENV_DIR), "--python", "3.11", "--seed"])
    else:
        print(f"[setup-gsv] .venv-gsv 已存在: {VENV_PY}", flush=True)

    # 先验证 torch+cu128 是否已安装正确
    probe = subprocess.run(
        [str(VENV_PY), "-c", "import torch; print(torch.__version__, torch.cuda.is_available())"],
        capture_output=True,
        text=True,
        check=False,
    )
    if probe.returncode != 0 or "cu128" not in probe.stdout or "True" not in probe.stdout:
        _run([
            uv_bin,
            "pip",
            "install",
            "--python",
            str(VENV_PY),
            "torch==2.7.1",
            "torchaudio==2.7.1",
            "torchvision==0.22.1",
            "--index-url",
            "https://download.pytorch.org/whl/cu128",
        ])
    else:
        print(f"[setup-gsv] PyTorch CUDA 已就绪: {probe.stdout.strip()}", flush=True)

    # 安装核心推理依赖（锁定 cu128 PyTorch 防止被 PyPI CPU 轮子覆盖，跳过源码编译项）
    _run([
        uv_bin,
        "pip",
        "install",
        "--python",
        str(VENV_PY),
        "--extra-index-url",
        "https://download.pytorch.org/whl/cu128",
        "--index-strategy",
        "unsafe-best-match",
        "torch==2.7.1+cu128",
        "torchaudio==2.7.1+cu128",
        "torchvision==0.22.1+cu128",
        *BASE_DEPS,
    ])

    # opencc / jieba_fast 在 Windows 尝试预编译包安装，失败则降级纯 Python 方案
    for pkg in ("opencc", "jieba_fast"):
        if pkg == "jieba_fast" and (VENV_DIR / "Lib" / "site-packages" / "jieba_fast" / "__init__.py").is_file():
            continue
        res = subprocess.run(
            [uv_bin, "pip", "install", "--python", str(VENV_PY), pkg],
            capture_output=True,
            text=True,
            check=False,
        )
        if res.returncode != 0:
            print(f"[setup-gsv] {pkg} 标准安装失败，尝试纯 Python 备选: {res.stderr.strip()[:240]}", flush=True)
            if pkg == "opencc":
                _run([uv_bin, "pip", "install", "--python", str(VENV_PY), "opencc-python-reimplemented"])
            else:
                shim_dir = VENV_DIR / "Lib" / "site-packages" / "jieba_fast"
                shim_dir.mkdir(parents=True, exist_ok=True)
                (shim_dir / "__init__.py").write_text(
                    "import jieba as _j\nfrom jieba import *\nsetLogLevel = _j.setLogLevel\n",
                    encoding="utf-8",
                )
                (shim_dir / "posseg.py").write_text(
                    "import jieba.posseg as _p\nfrom jieba.posseg import *\n",
                    encoding="utf-8",
                )
                print(f"[setup-gsv] 已注入 jieba -> jieba_fast 纯 Python 兼容垫片: {shim_dir}", flush=True)


def _download_pretrained_and_verify() -> None:
    pretrained_dir = GSV_REPO / "GPT_SoVITS" / "pretrained_models"
    (pretrained_dir / "fast_langdetect").mkdir(parents=True, exist_ok=True)

    verify_code = r"""
import os
from pathlib import Path
from huggingface_hub import snapshot_download

os.environ["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] = "1"
pretrained_dir = Path(r"__PRETRAINED__")
repo_root = Path(r"__REPO__")

snapshot_download(
    repo_id="lj1995/GPT-SoVITS",
    local_dir=str(pretrained_dir),
    allow_patterns=[
        "chinese-hubert-base/*",
        "chinese-roberta-wwm-ext-large/*",
        "sv/pretrained_eres2netv2w24s4ep4.ckpt",
        "s1v3.ckpt",
        "v2Pro/s2Gv2ProPlus.pth",
    ],
)

import pyopenjtalk
print("[setup-gsv] pyopenjtalk warmup:", pyopenjtalk.g2p("アリス、おはよう。", kana=True))

import sys
sys.path.insert(0, str(repo_root))
sys.path.insert(0, str(repo_root / "GPT_SoVITS"))
import torch
assert torch.cuda.is_available(), "CUDA 不可用"
from GPT_SoVITS.TTS_infer_pack.TTS import TTS, TTS_Config
print("[setup-gsv] VERIFY_OK:", torch.__version__, torch.cuda.get_device_name(0), TTS_Config.__name__)
""".replace("__PRETRAINED__", str(pretrained_dir)).replace("__REPO__", str(GSV_REPO))

    env = os.environ.copy()
    env["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] = "1"
    env.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "0")
    _run([str(VENV_PY), "-c", verify_code], cwd=GSV_REPO, env=env)


def main() -> None:
    _ensure_repo()
    _ensure_venv()
    _download_pretrained_and_verify()
    print("[setup-gsv] 本机 GPT-SoVITS 隔离运行时装配完成！", flush=True)


if __name__ == "__main__":
    main()
