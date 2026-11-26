"""隔离式 Mel-Band-RoFormer 人声提纯引擎管理器。"""
from __future__ import annotations

import json
import os
import subprocess
import threading
import time
from pathlib import Path
from typing import Any, Callable
from uuid import uuid4

import numpy as np
import soundfile as sf

ROFORMER_FILES = {
    "bgm": "vocals_mel_band_roformer.ckpt",
    "denoise": "denoise_mel_band_roformer_aufr33_sdr_27.9959.ckpt",
    "dereverb": "dereverb_mel_band_roformer_anvuew_sdr_19.1729.ckpt",
}

PURIFY_MODES = ("bgm_only", "denoise_only", "bgm_dereverb")


class PurifierError(RuntimeError):
    pass


class PurifierEngine:
    """管理独立 .venv-purify 常驻推理子进程，空闲 5 分钟自动释放显存。"""

    def __init__(
        self,
        root_dir: Path,
        model_dir: Path,
        idle_timeout: float = 300.0,
        custom_runner: Callable[[Path, Path, str], dict[str, Any]] | None = None,
    ):
        self.root_dir = root_dir.resolve()
        self.roformer_dir = (model_dir / "roformer").resolve()
        self.venv_python = self.root_dir / ".venv-purify" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
        self.worker_script = Path(__file__).resolve().parent / "_purify_worker.py"
        self.idle_timeout = idle_timeout
        self.custom_runner = custom_runner

        self._lock = threading.Lock()
        self._proc: subprocess.Popen[str] | None = None
        self._last_used = 0.0
        self._reaper_stop = threading.Event()
        self._reaper = threading.Thread(target=self._reap_loop, name="yuko-purify-reaper", daemon=True)
        self._reaper.start()

    def diagnostics(self) -> dict[str, Any]:
        models_info = {
            k: {
                "checkpoint": fname,
                "ready": (self.roformer_dir / fname).is_file(),
            }
            for k, fname in ROFORMER_FILES.items()
        }
        env_ready = self.venv_python.is_file() or self.custom_runner is not None
        bgm_ready = env_ready and (self.custom_runner is not None or models_info["bgm"]["ready"])
        all_ready = env_ready and (self.custom_runner is not None or all(m["ready"] for m in models_info.values()))
        return {
            "ready": bgm_ready,
            "all_models_ready": all_ready,
            "venv_ready": env_ready,
            "roformer_dir": str(self.roformer_dir),
            "worker_alive": bool(self._proc and self._proc.poll() is None),
            "models": models_info,
        }

    def _reap_loop(self) -> None:
        while not self._reaper_stop.wait(timeout=15.0):
            with self._lock:
                if self._proc and self._proc.poll() is None:
                    if time.monotonic() - self._last_used > self.idle_timeout:
                        self._kill_locked()

    def _kill_locked(self) -> None:
        if self._proc is None:
            return
        try:
            if self._proc.stdin:
                self._proc.stdin.write(json.dumps({"cmd": "quit"}) + "\n")
                self._proc.stdin.flush()
            self._proc.wait(timeout=3.0)
        except Exception:
            self._proc.kill()
        finally:
            self._proc = None

    def unload(self) -> None:
        with self._lock:
            self._kill_locked()

    def close(self) -> None:
        self._reaper_stop.set()
        self.unload()

    def _ensure_worker_locked(self, mode: str = "bgm_only") -> subprocess.Popen[str]:
        need_keys = {"bgm_only": ["bgm"], "denoise_only": ["denoise"], "bgm_dereverb": ["bgm", "dereverb"]}.get(mode, ["bgm"])
        missing = [ROFORMER_FILES[k] for k in need_keys if not (self.roformer_dir / ROFORMER_FILES[k]).is_file()]
        if missing:
            raise PurifierError(
                f"当前模式所需权重尚未下载完成 ({', '.join(missing)})，请稍候或运行 scripts\\setup_purifier.py"
            )
        if self._proc is not None and self._proc.poll() is None:
            return self._proc
        if not self.venv_python.is_file():
            raise PurifierError(
                "尚未初始化 AI 提纯隔离环境，请运行: .\\.venv\\Scripts\\python.exe scripts\\setup_purifier.py"
            )

        flags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
        proc = subprocess.Popen(
            [str(self.venv_python), "-u", str(self.worker_script), str(self.roformer_dir)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            encoding="utf-8",
            creationflags=flags,
        )
        assert proc.stdin and proc.stdout
        proc.stdin.write(json.dumps({"cmd": "ping"}) + "\n")
        proc.stdin.flush()
        pong_line = proc.stdout.readline()
        if not pong_line:
            proc.kill()
            raise PurifierError("AI 提纯子进程启动失败")
        self._proc = proc
        return proc

    def _read_resp_line(self, proc: subprocess.Popen[str], cancel: threading.Event | None) -> str:
        assert proc.stdout
        if cancel is None:
            return proc.stdout.readline()
        out: list[str] = []
        t = threading.Thread(target=lambda: out.append(proc.stdout.readline()), daemon=True)  # type: ignore[union-attr]
        t.start()
        while t.is_alive():
            t.join(timeout=0.25)
            if cancel.is_set():
                proc.kill()
                raise PurifierError("提纯任务已取消")
        return out[0] if out else ""

    @staticmethod
    def _build_local_envelope(raw_wav: Path, vocal_wav: Path, envelope_out: Path, frame_sec: float = 0.1) -> None:
        """供单元测试自定义分离器使用的本地 100ms 物理 SBR 包络生成器（全通道真功率计算）。"""
        with sf.SoundFile(str(raw_wav), "r") as fr, sf.SoundFile(str(vocal_wav), "r") as fv:
            sr = fv.samplerate
            raw = fr.read(dtype="float32", always_2d=True)
            voc = fv.read(dtype="float32", always_2d=True)
        n = min(len(raw), len(voc))
        ch = min(raw.shape[1], voc.shape[1])
        r_blk = raw[:n, :ch]
        v_blk = voc[:n, :ch]
        b_blk = r_blk - v_blk
        v_pow = np.mean(v_blk * v_blk, axis=1)
        b_pow = np.mean(b_blk * b_blk, axis=1)
        win = max(1, round(sr * frame_sec))
        full = (n // win) * win
        vocal_rms: list[float] = []
        bgm_rms: list[float] = []
        if full > 0:
            vocal_rms.extend(round(float(x), 6) for x in np.sqrt(np.mean(v_pow[:full].reshape(-1, win), axis=1)))
            bgm_rms.extend(round(float(x), 6) for x in np.sqrt(np.mean(b_pow[:full].reshape(-1, win), axis=1)))
        if n > full and (n - full) >= max(1, win // 4):
            vocal_rms.append(round(float(np.sqrt(np.mean(v_pow[full:]))), 6))
            bgm_rms.append(round(float(np.sqrt(np.mean(b_pow[full:]))), 6))
        envelope_out.parent.mkdir(parents=True, exist_ok=True)
        tmp = envelope_out.with_suffix(".tmp.json")
        try:
            tmp.write_text(
                json.dumps(
                    {"frame_sec": frame_sec, "sample_rate": sr, "vocal_rms": vocal_rms, "bgm_rms": bgm_rms},
                    separators=(",", ":"),
                ),
                encoding="utf-8",
            )
            os.replace(tmp, envelope_out)
        finally:
            tmp.unlink(missing_ok=True)

    def _send_command(self, payload: dict[str, Any], mode: str, cancel: threading.Event | None) -> dict[str, Any]:
        with self._lock:
            proc = self._ensure_worker_locked(mode=mode)
            self._last_used = time.monotonic()
            assert proc.stdin
            try:
                proc.stdin.write(json.dumps(payload) + "\n")
                proc.stdin.flush()
                resp_line = self._read_resp_line(proc, cancel)
                if not resp_line:
                    self._kill_locked()
                    raise PurifierError("AI 提纯子进程意外中断")
                resp = json.loads(resp_line)
            except PurifierError:
                self._kill_locked()
                raise
            except Exception as exc:
                self._kill_locked()
                raise PurifierError(f"提纯通信异常: {exc}") from exc

            self._last_used = time.monotonic()
            if not resp.get("ok"):
                raise PurifierError(resp.get("error") or "Mel-Band-RoFormer 分离执行失败")
            return resp

    def separate_episode(
        self,
        input_wav: Path,
        vocal_out: Path,
        envelope_out: Path,
        overlap: int = 2,
        cancel: threading.Event | None = None,
    ) -> dict[str, Any]:
        """整集连续分离人声/伴奏并生成 100ms 物理 SBR 能量包络。"""
        if cancel and cancel.is_set():
            raise PurifierError("整集分离任务已取消")
        if self.custom_runner is not None:
            res = self.custom_runner(input_wav, vocal_out, "bgm_only")
            self._build_local_envelope(input_wav, vocal_out, envelope_out, frame_sec=0.1)
            return {**res, "envelope_path": str(envelope_out)}
        return self._send_command(
            {
                "id": uuid4().hex[:12],
                "cmd": "separate_episode",
                "input": str(input_wav.resolve()),
                "vocal_output": str(vocal_out.resolve()),
                "envelope_output": str(envelope_out.resolve()),
                "overlap": int(overlap),
            },
            mode="bgm_only",
            cancel=cancel,
        )

    def purify(
        self,
        input_wav: Path,
        output_wav: Path,
        mode: str = "bgm_only",
        cancel: threading.Event | None = None,
    ) -> dict[str, Any]:
        if mode not in PURIFY_MODES:
            raise PurifierError(f"未知的提纯模式：{mode}")
        if cancel and cancel.is_set():
            raise PurifierError("提纯任务已取消")

        if self.custom_runner is not None:
            return self.custom_runner(input_wav, output_wav, mode)

        return self._send_command(
            {
                "id": uuid4().hex[:12],
                "input": str(input_wav.resolve()),
                "output": str(output_wav.resolve()),
                "mode": mode,
            },
            mode=mode,
            cancel=cancel,
        )
