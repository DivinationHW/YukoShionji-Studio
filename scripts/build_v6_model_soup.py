"""V6.0 Astral Symphony 同流形权重融合（Model Soup）构建脚本。

严格遵循 GPT-SoVITS v2ProPlus 二进制格式规范（`b"06"` 魔数头），
生成 S1（e20 + e16）与 S2（Cur-e4 + Cur-e6 / Omni 三元融合）参数汤权重。
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import torch


ROOT = Path(__file__).resolve().parents[1]
GSV_REPO = ROOT / "runs" / "gsv_runtime" / "GPT-SoVITS"
V5_WEIGHTS = ROOT / "runs" / "v5_gptsovits_crown" / "artifacts" / "weights"
V6_WEIGHTS = ROOT / "runs" / "v6_astral_symphony" / "artifacts" / "weights"

if str(GSV_REPO) not in sys.path:
    sys.path.insert(0, str(GSV_REPO))
if str(GSV_REPO / "GPT_SoVITS") not in sys.path:
    sys.path.insert(0, str(GSV_REPO / "GPT_SoVITS"))

from process_ckpt import get_sovits_version_from_path_fast, load_sovits_new, my_save2  # type: ignore


def _check_finite_tensors(state_dict: dict[str, Any], label: str) -> int:
    """检查状态字典是否存在 NaN/Inf 并返回浮点张量数量。"""
    float_count = 0
    for key, val in state_dict.items():
        if isinstance(val, torch.Tensor) and val.is_floating_point():
            float_count += 1
            if not torch.isfinite(val).all():
                raise ValueError(f"{label} 张量 {key} 存在 NaN 或 Inf！")
    return float_count


def _blend_state_dicts(
    weighted_dicts: list[tuple[float, dict[str, Any]]],
    label: str,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """按权重线性融合同构 state_dict（float32 累加后恢复主权重的原始 dtype）。"""
    base_weight, base_sd = weighted_dicts[0]
    base_keys = list(base_sd.keys())
    for idx, (_, sd) in enumerate(weighted_dicts[1:], start=1):
        if list(sd.keys()) != base_keys:
            raise ValueError(f"{label} 第 {idx} 份权重的键名与主权重不一致！")

    merged: dict[str, Any] = {}
    blended_tensors = 0
    copied_nonfloat = 0
    max_abs_diff = 0.0

    for k in base_keys:
        v0 = base_sd[k]
        if isinstance(v0, torch.Tensor) and v0.is_floating_point():
            acc = v0.detach().to(torch.float32) * base_weight
            for w, sd in weighted_dicts[1:]:
                vi = sd[k]
                if not isinstance(vi, torch.Tensor) or vi.shape != v0.shape:
                    raise ValueError(f"{label} 参数 {k} 形状不匹配")
                acc = acc + vi.detach().to(torch.float32) * w
            diff = float((acc - v0.detach().to(torch.float32)).abs().max().item())
            if diff > max_abs_diff:
                max_abs_diff = diff
            merged[k] = acc.to(v0.dtype)
            blended_tensors += 1
        else:
            merged[k] = v0.clone() if isinstance(v0, torch.Tensor) else v0
            copied_nonfloat += 1

    finite_floats = _check_finite_tensors(merged, label)
    return merged, {
        "total_keys": len(base_keys),
        "blended_float_tensors": blended_tensors,
        "copied_nonfloat_items": copied_nonfloat,
        "verified_finite_floats": finite_floats,
        "max_abs_delta_vs_primary": round(max_abs_diff, 6),
    }


def _merge_s1_ckpt(sources: list[tuple[float, Path]], out_path: Path) -> dict[str, Any]:
    """融合 GPT-SoVITS Stage-1 (.ckpt) 权重。"""
    loaded: list[tuple[float, dict[str, Any]]] = []
    primary_meta: dict[str, Any] = {}
    for idx, (w, p) in enumerate(sources):
        if not p.exists():
            raise FileNotFoundError(f"缺少 S1 源权重: {p}")
        ckpt = torch.load(str(p), map_location="cpu", weights_only=False)
        if idx == 0:
            primary_meta = {"config": ckpt["config"], "info": ckpt.get("info", "v6_s1_soup")}
        loaded.append((w, ckpt["weight"]))

    merged_w, stats = _blend_state_dicts(loaded, out_path.name)
    out_obj = {
        "weight": merged_w,
        "config": primary_meta["config"],
        "info": f"{primary_meta['info']} | V6_S1_Soup(0.65*e20+0.35*e16)",
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(out_obj, str(out_path))

    # 读回校验
    reloaded = torch.load(str(out_path), map_location="cpu", weights_only=False)
    _check_finite_tensors(reloaded["weight"], f"verify:{out_path.name}")
    return {
        "path": str(out_path.relative_to(ROOT)).replace("\\", "/"),
        "size_mb": round(out_path.stat().st_size / (1024 * 1024), 2),
        "sources": [{"weight": w, "file": p.name} for w, p in sources],
        **stats,
    }


def _merge_s2_pth(sources: list[tuple[float, Path]], out_path: Path) -> dict[str, Any]:
    """融合 GPT-SoVITS Stage-2 v2ProPlus (.pth, 魔数头 b'06') 权重。"""
    loaded: list[tuple[float, dict[str, Any]]] = []
    primary_ckpt: dict[str, Any] = {}
    for idx, (w, p) in enumerate(sources):
        if not p.exists():
            raise FileNotFoundError(f"缺少 S2 源权重: {p}")
        ckpt = load_sovits_new(str(p))
        if idx == 0:
            primary_ckpt = ckpt
        loaded.append((w, ckpt["weight"]))

    merged_w, stats = _blend_state_dicts(loaded, out_path.name)
    out_obj = dict(primary_ckpt)
    out_obj["weight"] = merged_w
    out_obj["info"] = f"V6_S2_Soup:{out_path.stem}"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    my_save2(out_obj, str(out_path), "v2ProPlus")

    # 校验魔数头、版本识别及 load_sovits_new 读回
    head2 = out_path.read_bytes()[:2]
    if head2 != b"06":
        raise RuntimeError(f"{out_path.name} 魔数头异常: {head2!r} (预期 b'06')")
    ver_info = list(get_sovits_version_from_path_fast(str(out_path)))
    if ver_info[:2] != ["v2", "v2ProPlus"]:
        raise RuntimeError(f"{out_path.name} 版本解析异常: {ver_info}")
    reloaded = load_sovits_new(str(out_path))
    _check_finite_tensors(reloaded["weight"], f"verify:{out_path.name}")
    return {
        "path": str(out_path.relative_to(ROOT)).replace("\\", "/"),
        "size_mb": round(out_path.stat().st_size / (1024 * 1024), 2),
        "header_magic": head2.decode("ascii"),
        "detected_version": ver_info,
        "sources": [{"weight": w, "file": p.name} for w, p in sources],
        **stats,
    }


def main() -> None:
    s1_e20 = V5_WEIGHTS / "s1_crown_dpo" / "shionji_yuko_crowndpo-e20.ckpt"
    s1_e16 = V5_WEIGHTS / "s1_crown_dpo" / "shionji_yuko_crowndpo-e16.ckpt"
    s2_cur4 = V5_WEIGHTS / "v2ProPlus_curriculum" / "shionji_yuko_crown_cur_e4_s132.pth"
    s2_cur6 = V5_WEIGHTS / "v2ProPlus_curriculum" / "shionji_yuko_crown_cur_e6_s198.pth"
    s2_elite12 = V5_WEIGHTS / "v2ProPlus_elite" / "shionji_yuko_crown_elite_e12_s504.pth"

    manifest = {
        "s1_soup": _merge_s1_ckpt(
            [(0.65, s1_e20), (0.35, s1_e16)],
            V6_WEIGHTS / "shionji_yuko_v6_s1soup.ckpt",
        ),
        "s2_cur_soup": _merge_s2_pth(
            [(0.65, s2_cur4), (0.35, s2_cur6)],
            V6_WEIGHTS / "shionji_yuko_v6_cur_soup.pth",
        ),
        "s2_omni_soup": _merge_s2_pth(
            [(0.55, s2_cur4), (0.30, s2_cur6), (0.15, s2_elite12)],
            V6_WEIGHTS / "shionji_yuko_v6_omni_soup.pth",
        ),
    }

    manifest_path = V6_WEIGHTS / "soup_manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
