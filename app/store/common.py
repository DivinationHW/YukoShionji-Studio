from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from typing import Any
from uuid import uuid4


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def new_id() -> str:
    return uuid4().hex


def to_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def detect_speaker_drop(windows: list[dict[str, Any]], best_score: float) -> bool:
    """识别片段内部滑动窗口出现明显角色切换（极可能前后半句混入他人声音）。"""
    if len(windows) < 2 or best_score < 0.65:
        return False
    min_sc = min(float(w["score"]) for w in windows)
    return min_sc < 0.42 and (best_score - min_sc) >= 0.25


def normalize_spans(
    raw_spans: list[Any],
    max_samples: int | None = None,
    merge_gap_samples: int = 240,
    min_total_samples: int = 1,
) -> list[list[int]]:
    """规范化整集绝对采样点区间数组 [[start_sample, end_sample], ...]。

    自动升序排列、夹紧合法边界、合并相互重叠或极短缝隙（默认 < 5ms）。
    """
    from ..core.errors import ValidationError

    cleaned: list[list[int]] = []
    for sp in raw_spans:
        if isinstance(sp, dict):
            s0 = int(sp["start_sample"])
            s1 = int(sp["end_sample"])
        else:
            s0 = int(sp[0])
            s1 = int(sp[1])
        if max_samples is not None:
            s0 = max(0, min(max_samples, s0))
            s1 = max(0, min(max_samples, s1))
        else:
            s0 = max(0, s0)
            s1 = max(0, s1)
        if s1 > s0:
            cleaned.append([s0, s1])

    if not cleaned:
        raise ValidationError("音频时间轴区间不能为空")

    cleaned.sort(key=lambda x: (x[0], x[1]))
    merged: list[list[int]] = [cleaned[0][:]]
    for s0, s1 in cleaned[1:]:
        prev = merged[-1]
        if s0 <= prev[1] + merge_gap_samples:
            prev[1] = max(prev[1], s1)
        else:
            merged.append([s0, s1])

    total = sum(b - a for a, b in merged)
    if total < min_total_samples:
        raise ValidationError(f"有效保留采样数不足（{total} < {min_total_samples}）")
    return merged


def excise_span_range(spans: list[list[int]], cut_start: int, cut_end: int) -> list[list[int]]:
    """从绝对采样点区间序列中挖除 [cut_start, cut_end) 区间。"""
    from ..core.errors import ValidationError

    if cut_end <= cut_start:
        raise ValidationError("挖除区间起止无效")
    result: list[list[int]] = []
    for a, b in spans:
        if b <= cut_start or a >= cut_end:
            result.append([a, b])
        else:
            if a < cut_start:
                result.append([a, cut_start])
            if cut_end < b:
                result.append([cut_end, b])
    if not result:
        raise ValidationError("无法挖除整条片段的全部区间")
    return normalize_spans(result, merge_gap_samples=0)


def split_spans_at(spans: list[list[int]], at_sample: int) -> tuple[list[list[int]], list[list[int]]]:
    """按整集绝对采样点 at_sample 将区间一分为二。"""
    from ..core.errors import ValidationError

    left: list[list[int]] = []
    right: list[list[int]] = []
    for a, b in spans:
        if b <= at_sample:
            left.append([a, b])
        elif a >= at_sample:
            right.append([a, b])
        else:
            if at_sample - a > 0:
                left.append([a, at_sample])
            if b - at_sample > 0:
                right.append([at_sample, b])
    if not left or not right:
        raise ValidationError("拆分位置必须位于片段有效音频区间内部")
    return left, right


def compute_spans_hash(spans: list[list[int]], layer: str, override_path: str | None = None) -> str:
    """生成坐标与音轨层的稳定性指纹，用于判断声纹分是否过期。"""
    payload = json.dumps(
        {"s": spans, "l": layer, "o": override_path or ""},
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.md5(payload).hexdigest()[:16]
