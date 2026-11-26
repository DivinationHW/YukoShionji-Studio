from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import tempfile
import threading
from pathlib import Path
from typing import Sequence

THREADS = 2
MAX_WINDOW_SECONDS = 120.0


class MediaError(RuntimeError):
    pass


class MediaCancelled(MediaError):
    pass


def is_protected_output(out: Path) -> bool:
    parts = [p.lower() for p in out.parts]
    for i in range(len(parts) - 1):
        if parts[i] == "data" and parts[i + 1] in ("sources", "references", "models"):
            return True
    return False


def check_cancel(cancel: threading.Event | None) -> None:
    if cancel is not None and cancel.is_set():
        raise MediaCancelled("媒体处理已取消")


def find_binary(name: str) -> str | None:
    """定位 ffmpeg/ffprobe（环境变量 -> PATH -> C:\\Tools\\ffmpeg* 回退）。"""
    found = os.environ.get(f"YUKO_{name.upper()}") or shutil.which(name)
    if found:
        return found
    tools_root = Path(r"C:\Tools")
    candidates = [tools_root / "ffmpeg" / "bin"]
    if tools_root.is_dir():
        candidates.extend(sorted(tools_root.glob("ffmpeg-*/bin"), reverse=True))
    for bin_dir in candidates:
        fallback = bin_dir / f"{name}.exe"
        if fallback.is_file():
            return str(fallback)
    return None


def require_binary(name: str) -> str:
    found = find_binary(name)
    if not found:
        raise MediaError(f"未找到 {name}，请安装 FFmpeg 并加入 PATH")
    return found


def safe_output(output_path: str | Path, source_paths: Sequence[str | Path] = ()) -> Path:
    out = Path(output_path).resolve()
    if is_protected_output(out):
        raise MediaError("禁止向只读素材、参考音频或模型目录写入文件")
    for src in source_paths:
        if src and out == Path(src).resolve():
            raise MediaError("输出路径不能覆盖原始媒体文件")
    out.parent.mkdir(parents=True, exist_ok=True)
    return out


def temp_sibling(target: Path, suffix: str) -> Path:
    fd, name = tempfile.mkstemp(prefix=".yuko-", suffix=suffix, dir=target.parent)
    os.close(fd)
    return Path(name)


def run_cmd(args: Sequence[str], cancel: threading.Event | None = None) -> bytes:
    check_cancel(cancel)
    env = {
        **os.environ,
        "OMP_NUM_THREADS": str(THREADS),
        "OPENBLAS_NUM_THREADS": str(THREADS),
        "MKL_NUM_THREADS": str(THREADS),
    }
    flags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
    proc = subprocess.Popen(
        list(args),
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        env=env,
        creationflags=flags,
    )
    try:
        while True:
            check_cancel(cancel)
            try:
                stdout, stderr = proc.communicate(timeout=0.2)
                break
            except subprocess.TimeoutExpired:
                continue
        if proc.returncode != 0:
            detail = stderr.decode("utf-8", errors="replace").strip()[-4000:]
            raise MediaError(f"媒体工具执行失败 (code {proc.returncode}): {detail}")
        return stdout
    except BaseException:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=2)
            except subprocess.TimeoutExpired:
                proc.kill()
        raise


def ffmpeg_base() -> list[str]:
    return [
        require_binary("ffmpeg"),
        "-hide_banner",
        "-loglevel",
        "error",
        "-nostdin",
        "-y",
        "-threads",
        str(THREADS),
    ]


def probe(path: str | Path, cancel: threading.Event | None = None) -> dict:
    target = Path(path)
    if not target.is_file():
        raise MediaError(f"媒体文件不存在：{target}")
    raw = run_cmd(
        [
            require_binary("ffprobe"),
            "-v",
            "error",
            "-show_format",
            "-show_streams",
            "-of",
            "json",
            str(target.resolve()),
        ],
        cancel=cancel,
    )
    data = json.loads(raw)
    if not data.get("streams"):
        raise MediaError(f"未检测到可解码的媒体流：{target.name}")
    return data


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()
