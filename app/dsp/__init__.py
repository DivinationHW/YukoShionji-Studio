"""V6.0 Astral Symphony 音频数字信号处理与神经频带超分模块。

注意：主工作流 `.venv` 未安装 PyTorch，仅推理子环境 `.venv-gsv` 与 Colab 持有 `torch`，
因此不在包初始化阶段 eager import `hifi_bwe`（避免影响 `app.dsp.ost_canceller`）。
"""

from __future__ import annotations

from typing import Any

__all__ = [
    "BWE_BAND_CUTOFF_HZ",
    "BWE_SAMPLE_RATE",
    "SOURCE_SAMPLE_RATE",
    "YukoHiFiBWE",
    "compute_hf_band_ratio_db",
    "load_bwe_model",
    "upsample_32k_to_48k",
]


def __getattr__(name: str) -> Any:
    if name in __all__:
        from . import hifi_bwe

        return getattr(hifi_bwe, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
