"""初始化本机独立 Style-Bert-VITS2 推理沙箱 (.venv-sbv2) 与日语 DeBERTa 编码器缓存。

设计原则：
- 与主环境 (.venv) 及提纯环境 (.venv-purify) 完全隔离，避免 numpy<2 / transformers 版本冲突。
- 预训练编码器落盘至 runs/sbv2_bert_cache/，绝不改动受保护的 data/models/ 目录。
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tarfile
import urllib.request
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
VENV_DIR = ROOT_DIR / ".venv-sbv2"
VENV_PY = VENV_DIR / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
BERT_DIR = ROOT_DIR / "runs" / "sbv2_bert_cache" / "deberta-v2-large-japanese-char-wwm"
OPENJTALK_DIC_DIR = ROOT_DIR / "runs" / "sbv2_bert_cache" / "open_jtalk_dic_utf_8-1.11"
OPENJTALK_DIC_URL = "https://github.com/r9y9/open_jtalk/releases/download/v1.11.1/open_jtalk_dic_utf_8-1.11.tar.gz"

BERT_FILES = (
    "config.json",
    "pytorch_model.bin",
    "vocab.txt",
    "special_tokens_map.json",
    "tokenizer_config.json",
)


def run_checked(cmd: list[str]) -> None:
    print(f"[sbv2-setup] 执行: {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, check=True)


def download_bert_files() -> None:
    BERT_DIR.mkdir(parents=True, exist_ok=True)
    curl_bin = shutil.which("curl.exe") or shutil.which("curl")
    repo = "ku-nlp/deberta-v2-large-japanese-char-wwm"
    mirrors = [
        f"https://huggingface.co/{repo}/resolve/main",
        f"https://hf-mirror.com/{repo}/resolve/main",
    ]
    for fname in BERT_FILES:
        dest = BERT_DIR / fname
        if dest.is_file() and dest.stat().st_size > 64:
            if fname != "pytorch_model.bin" or dest.stat().st_size > 1_000_000_000:
                print(f"[sbv2-setup] 已就绪: {fname} ({round(dest.stat().st_size / 1048576, 2)} MB)", flush=True)
                continue
        part = BERT_DIR / f"{fname}.part"
        ok = False
        for base in mirrors:
            url = f"{base}/{fname}"
            print(f"[sbv2-setup] 正在断点续传 {fname} <- {base} ...", flush=True)
            if curl_bin:
                r = subprocess.run([
                    curl_bin, "-fL", "-C", "-", "--retry", "5", "--retry-delay", "3",
                    "-o", str(part), url,
                ])
                if r.returncode == 0 and part.is_file() and part.stat().st_size > 64:
                    os.replace(part, dest)
                    ok = True
                    break
        if not ok:
            raise RuntimeError(f"下载 DeBERTa 权重文件失败: {fname}")


def ensure_openjtalk_dict() -> None:
    """下载并按清除 mode 的方式解压 OpenJTalk 词典，防止 Windows Python 3.11 tarfile 0o700 剥离继承 DACL。"""
    OPENJTALK_DIC_DIR.parent.mkdir(parents=True, exist_ok=True)
    if not (OPENJTALK_DIC_DIR / "sys.dic").is_file():
        tar_path = OPENJTALK_DIC_DIR.parent / "open_jtalk_dic_utf_8-1.11.tar.gz"
        print(f"[sbv2-setup] 正在下载 OpenJTalk 词典 <- {OPENJTALK_DIC_URL} ...", flush=True)
        urllib.request.urlretrieve(OPENJTALK_DIC_URL, str(tar_path))
        with tarfile.open(tar_path, "r:gz") as tf:
            members = tf.getmembers()
            for m in members:
                m.mode = None
            tf.extractall(path=str(OPENJTALK_DIC_DIR.parent), members=members)
        tar_path.unlink(missing_ok=True)
        if os.name == "nt":
            subprocess.run(["icacls", str(OPENJTALK_DIC_DIR), "/inheritance:e", "/t"], check=False)

    site_pkg = VENV_DIR / ("Lib/site-packages" if os.name == "nt" else "lib/python3.11/site-packages")
    if site_pkg.is_dir():
        (site_pkg / "sitecustomize.py").write_text(
            'from __future__ import annotations\n'
            'import os\n'
            'from pathlib import Path\n'
            '_DIC = Path(__file__).resolve().parents[3] / "runs" / "sbv2_bert_cache" / "open_jtalk_dic_utf_8-1.11"\n'
            'if (_DIC / "sys.dic").is_file():\n'
            '    os.environ.setdefault("OPEN_JTALK_DICT_DIR", str(_DIC))\n',
            encoding="utf-8",
        )


def main() -> None:
    uv_bin = shutil.which("uv")
    if not uv_bin:
        raise RuntimeError("未找到 uv，请先安装 uv")

    if not VENV_PY.is_file():
        run_checked([uv_bin, "venv", "--python", "3.11", str(VENV_DIR)])

    # 1. 安装 CUDA 12.4 版 PyTorch（复用本机 uv 全局缓存，秒级硬链接）
    run_checked([
        uv_bin, "pip", "install",
        "--python", str(VENV_PY),
        "--index-url", "https://download.pytorch.org/whl/cu124",
        "torch==2.6.0+cu124",
        "torchaudio==2.6.0+cu124",
    ])

    # 2. 安装 Style-Bert-VITS2 2.7 推理所需最小纯净依赖集
    run_checked([
        uv_bin, "pip", "install",
        "--python", str(VENV_PY),
        "setuptools<80",
        "numpy>=1.26,<2.0",
        "scipy<1.13",
        "soundfile",
        "safetensors",
        "accelerate>=0.27,<1.3",
        "huggingface_hub>=0.23,<1.0",
        "transformers>=4.40,<4.49",
        "cmudict",
        "cn2an",
        "g2p_en",
        "jieba",
        "loguru",
        "nltk<=3.8.1",
        "num2words",
        "numba",
        "onnxruntime",
        "pydantic>=2.0",
        "pyopenjtalk-dict",
        "pypinyin",
        "pyworld-prebuilt",
    ])

    # 3. 安装最新 2.7.0 版 style-bert-vits2 本体（--no-deps 保护已锁定的依赖栈）
    run_checked([
        uv_bin, "pip", "install",
        "--python", str(VENV_PY),
        "--no-deps",
        "git+https://github.com/litagin02/Style-Bert-VITS2.git",
    ])

    # 4. 下载日语 DeBERTa-v2-large 编码器并预热 OpenJTalk / NLTK 词典
    download_bert_files()
    ensure_openjtalk_dict()

    probe_code = (
        "import json, nltk, pyopenjtalk, torch; "
        "nltk.download('averaged_perceptron_tagger', quiet=True); "
        "nltk.download('averaged_perceptron_tagger_eng', quiet=True); "
        "nltk.download('cmudict', quiet=True); "
        "feats = pyopenjtalk.run_frontend('私はアリス。ニート探偵だよ。'); "
        "from style_bert_vits2.tts_model import TTSModel; "
        "print(json.dumps({'ok': True, 'cuda': torch.cuda.is_available(), "
        "'gpu': torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu', "
        "'torch': torch.__version__, 'openjtalk_tokens': len(feats)}))"
    )
    out = subprocess.check_output([str(VENV_PY), "-c", probe_code], text=True, encoding="utf-8")
    print("[sbv2-setup] 本机推理环境就绪:", out.strip(), flush=True)


if __name__ == "__main__":
    main()
