"""V6.0 Astral Symphony 角色专属 32kHz -> 48kHz 低频直通神经频带超分器（YukoHiFiBWE）。

核心设计原则：
1. 输入 32kHz 语音经高阶 Kaiser-sinc 重采样至 48kHz；
2. 轻量 1D ConvNeXt 频谱残差预测器生成高频谐波增量；
3. 通过 257 抽头 Kaiser 窗（beta=8.5）线性相位高通 FIR 滤波器严格锁定截止线（15.6kHz @ 48kHz）：
   - 0 ~ 14.5kHz 阻带衰减 > 80 dB，确保基频、声纹与咬字零漂移；
   - 15.8k ~ 24.0kHz 补齐清脆齿音与少女声线空气感；
4. 叠加短时能量包络门控，保证静音停顿段绝对干净无嘶嘶底噪。
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


SOURCE_SAMPLE_RATE = 32000
BWE_SAMPLE_RATE = 48000
BWE_BAND_CUTOFF_HZ = 15600.0


def _build_kaiser_highpass_kernel(
    sample_rate: int = BWE_SAMPLE_RATE,
    cutoff_hz: float = BWE_BAND_CUTOFF_HZ,
    num_taps: int = 385,
    beta: float = 9.0,
) -> torch.Tensor:
    """构造归一化奇数抽头线性相位高通 FIR 核 [1, 1, num_taps]。"""
    if num_taps % 2 == 0:
        raise ValueError("num_taps 必须为奇数以保证精确整数群延迟线性相位")
    half = (num_taps - 1) // 2
    n = torch.arange(-half, half + 1, dtype=torch.float64)
    fc = cutoff_hz / float(sample_rate)  # 归一化截止频率 (0, 0.5)

    # 理想低通脉冲响应 2*fc*sinc(2*fc*n)
    sinc_arg = 2.0 * fc * n
    lp = torch.where(
        n == 0,
        torch.full_like(n, 2.0 * fc),
        torch.sin(math.pi * sinc_arg) / (math.pi * n),
    )
    window = torch.kaiser_window(num_taps, periodic=False, beta=beta, dtype=torch.float64)
    lp = lp * window
    lp = lp / lp.sum()

    # 谱反转得到零直流增益高通 FIR：delta[n] - lp[n]
    hp = -lp
    hp[half] += 1.0
    return hp.to(torch.float32).view(1, 1, num_taps)


def upsample_32k_to_48k(audio_32k: torch.Tensor) -> torch.Tensor:
    """将 32kHz 波形重采样至 48kHz（优先使用高阶 torchaudio Kaiser-sinc）。

    支持输入形状 `[T]`、`[1, T]` 或 `[B, 1, T]`，输出对应 48kHz 张量。
    """
    orig_dim = audio_32k.ndim
    if orig_dim == 1:
        x = audio_32k.unsqueeze(0)
    elif orig_dim == 2:
        x = audio_32k
    elif orig_dim == 3:
        b, c, t = audio_32k.shape
        if c != 1:
            raise ValueError(f"仅支持单声道输入，收到 shape={tuple(audio_32k.shape)}")
        x = audio_32k.view(b, t)
    else:
        raise ValueError(f"不支持的张量维度: {tuple(audio_32k.shape)}")

    try:
        import torchaudio  # type: ignore

        y = torchaudio.functional.resample(
            x,
            orig_freq=SOURCE_SAMPLE_RATE,
            new_freq=BWE_SAMPLE_RATE,
            lowpass_filter_width=24,
            rolloff=0.985,
            resampling_method="sinc_interp_kaiser",
        )
    except Exception:
        target_len = int(round(x.shape[-1] * BWE_SAMPLE_RATE / SOURCE_SAMPLE_RATE))
        y = F.interpolate(
            x.unsqueeze(1),
            size=target_len,
            mode="linear",
            align_corners=False,
        ).squeeze(1)

    if orig_dim == 1:
        return y.squeeze(0)
    if orig_dim == 2:
        return y
    return y.unsqueeze(1)


class _ConvNeXt1DBlock(nn.Module):
    """带可扩张感受野的轻量 1D ConvNeXt 残差块（适合波形微秒级高频建模）。"""

    def __init__(self, channels: int, kernel_size: int = 7, dilation: int = 1, mult: int = 3) -> None:
        super().__init__()
        padding = ((kernel_size - 1) * dilation) // 2
        self.dwconv = nn.Conv1d(
            channels,
            channels,
            kernel_size=kernel_size,
            padding=padding,
            dilation=dilation,
            groups=channels,
        )
        self.norm = nn.GroupNorm(1, channels)
        self.pw1 = nn.Conv1d(channels, channels * mult, kernel_size=1)
        self.act = nn.GELU()
        self.pw2 = nn.Conv1d(channels * mult, channels, kernel_size=1)
        self.gamma = nn.Parameter(torch.full((1, channels, 1), 0.25))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.dwconv(x)
        h = self.norm(h)
        h = self.pw1(h)
        h = self.act(h)
        h = self.pw2(h)
        return x + self.gamma * h


class YukoHiFiBWE(nn.Module):
    """紫苑寺有子专属 32kHz -> 48kHz 低频锁死神经频带扩展模型。"""

    def __init__(
        self,
        channels: int = 48,
        num_blocks: int = 6,
        cutoff_hz: float = BWE_BAND_CUTOFF_HZ,
        hp_taps: int = 385,
        res_scale: float = 0.35,
    ) -> None:
        super().__init__()
        self.cutoff_hz = float(cutoff_hz)
        self.hp_taps = int(hp_taps)
        self.res_scale = float(res_scale)

        self.in_proj = nn.Conv1d(1, channels, kernel_size=7, padding=3)
        dilations = [1, 2, 4, 1, 2, 4] if num_blocks == 6 else [1 + (i % 3) for i in range(num_blocks)]
        self.blocks = nn.ModuleList(
            [_ConvNeXt1DBlock(channels, kernel_size=7, dilation=d, mult=3) for d in dilations]
        )
        self.out_proj = nn.Sequential(
            nn.GroupNorm(1, channels),
            nn.GELU(),
            nn.Conv1d(channels, 1, kernel_size=7, padding=3),
        )
        # 零残差初始化确保初始时刻即安全等价于无失真 48kHz 上采样
        nn.init.zeros_(self.out_proj[-1].weight)
        nn.init.zeros_(self.out_proj[-1].bias)

        self.register_buffer(
            "hp_kernel",
            _build_kaiser_highpass_kernel(
                sample_rate=BWE_SAMPLE_RATE,
                cutoff_hz=self.cutoff_hz,
                num_taps=self.hp_taps,
                beta=9.0,
            ),
        )

    def apply_highpass_guard(self, raw_residual: torch.Tensor) -> torch.Tensor:
        """对预测残差执行严格零直流、线性相位 15.6kHz+ 高通硬截取。"""
        pad = (self.hp_taps - 1) // 2
        padded = F.pad(raw_residual, (pad, pad), mode="reflect")
        return F.conv1d(padded, self.hp_kernel)

    @staticmethod
    def _activity_gate(x_48k: torch.Tensor, min_rms: float = 0.0025, full_rms: float = 0.012) -> torch.Tensor:
        """按 10ms 平滑 RMS 计算声音能量门控，静音段自动零残差输出。"""
        win = 481
        sq = x_48k * x_48k
        padded = F.pad(sq, (win // 2, win // 2), mode="reflect")
        rms = torch.sqrt(F.avg_pool1d(padded, kernel_size=win, stride=1) + 1e-10)
        gate = ((rms - min_rms) / max(full_rms - min_rms, 1e-6)).clamp(0.0, 1.0)
        return gate

    def forward(self, x_48k: torch.Tensor) -> torch.Tensor:
        """输入上采样后的 48kHz 波形 `[B, 1, T]`，输出频带扩展后 48kHz 波形。"""
        h = self.in_proj(x_48k)
        for blk in self.blocks:
            h = blk(h)
        raw_res = self.out_proj(h) * self.res_scale
        hf_res = self.apply_highpass_guard(raw_res)
        gate = self._activity_gate(x_48k)
        return (x_48k + gate * hf_res).clamp(-0.995, 0.995)

    @torch.inference_mode()
    def enhance_32k_numpy(self, audio_32k: np.ndarray, chunk_samples: int = 32000 * 12) -> np.ndarray:
        """将单声道 32kHz numpy 波形分块无感超分至 48kHz numpy float32。"""
        device = self.hp_kernel.device
        arr = np.asarray(audio_32k, dtype=np.float32).reshape(-1)
        if arr.size == 0:
            return arr
        if arr.size <= chunk_samples:
            t32 = torch.from_numpy(arr).to(device=device, dtype=torch.float32)
            t48_base = upsample_32k_to_48k(t32).view(1, 1, -1)
            out = self.forward(t48_base).squeeze(0).squeeze(0)
            return out.detach().cpu().numpy().astype(np.float32)

        # 长音频重叠交叉淡入淡出避免显存波动或边界接缝
        overlap_32 = 3200  # 0.1s @ 32k
        overlap_48 = 4800  # 0.1s @ 48k
        step_32 = chunk_samples - overlap_32
        pieces: list[np.ndarray] = []
        idx = 0
        while idx < arr.size:
            end = min(idx + chunk_samples, arr.size)
            seg = torch.from_numpy(arr[idx:end]).to(device=device, dtype=torch.float32)
            seg48 = self.forward(upsample_32k_to_48k(seg).view(1, 1, -1)).squeeze(0).squeeze(0)
            seg_np = seg48.detach().cpu().numpy().astype(np.float32)
            if not pieces:
                pieces.append(seg_np)
            else:
                prev = pieces[-1]
                fade_len = min(overlap_48, len(prev), len(seg_np))
                if fade_len > 0:
                    w_in = np.linspace(0.0, 1.0, fade_len, dtype=np.float32)
                    w_out = 1.0 - w_in
                    blended = prev[-fade_len:] * w_out + seg_np[:fade_len] * w_in
                    pieces[-1] = prev[:-fade_len]
                    pieces.append(blended)
                    pieces.append(seg_np[fade_len:])
                else:
                    pieces.append(seg_np)
            if end >= arr.size:
                break
            idx += step_32
        return np.concatenate(pieces, axis=0)


def load_bwe_model(ckpt_path: str | Path, device: str | torch.device = "cpu") -> YukoHiFiBWE:
    """加载已训练的 `YukoHiFiBWE` 权重。"""
    payload: dict[str, Any] = torch.load(str(ckpt_path), map_location="cpu", weights_only=True)
    cfg = payload.get("model_config", {})
    model = YukoHiFiBWE(
        channels=int(cfg.get("channels", 48)),
        num_blocks=int(cfg.get("num_blocks", 6)),
        cutoff_hz=float(cfg.get("cutoff_hz", BWE_BAND_CUTOFF_HZ)),
        hp_taps=int(cfg.get("hp_taps", 385)),
        res_scale=float(cfg.get("res_scale", 0.35)),
    )
    model.load_state_dict(payload["state_dict"], strict=True)
    model.to(device)
    model.eval()
    return model


def compute_hf_band_ratio_db(audio: np.ndarray, sample_rate: int) -> float:
    """计算高频空气感频带 (16kHz~23kHz) 与语音主频带 (100Hz~15kHz) 的功率分贝差。"""
    arr = np.asarray(audio, dtype=np.float64).reshape(-1)
    if arr.size < 256 or sample_rate <= 32000:
        return -90.0
    spec = np.abs(np.fft.rfft(arr)) ** 2
    freqs = np.fft.rfftfreq(arr.size, d=1.0 / float(sample_rate))
    base_mask = (freqs >= 100.0) & (freqs <= 15000.0)
    hf_mask = (freqs >= 16000.0) & (freqs <= min(23000.0, sample_rate * 0.48))
    base_p = float(np.sum(spec[base_mask])) + 1e-18
    hf_p = float(np.sum(spec[hf_mask])) + 1e-18
    return round(10.0 * math.log10(hf_p / base_p), 2)
