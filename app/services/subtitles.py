from __future__ import annotations

import html
import re
from pathlib import Path
from typing import Any, Iterable

_TIME_SRT = re.compile(r"^(\d{1,2}):(\d{2}):(\d{2})[,.](\d{1,3})$")
_TIME_VTT = re.compile(r"^(?:(\d{1,2}):)?(\d{2}):(\d{2})\.(\d{1,3})$")
_TIME_ASS = re.compile(r"^(\d+):(\d{2}):(\d{2})\.(\d{1,2})$")

_SIMPLIFIED_ONLY = frozenset("这们么习书买价伤伪传优众仅")
_JA_SCRIPT = re.compile(r"[\u3040-\u30ff\u31f0-\u31ff]")
_CJK = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff]")
_BRACKET_LANG = re.compile(
    r"[\[(（【][^\])）】]*(?:中文|汉语|漢語|简体|繁体|中国语|chinese|mandarin|\bchs\b|\bcht\b|\bchi\b)[^\])）】]*[\])）】]",
    re.I,
)


def _parse_time(value: str, kind: str) -> float:
    pattern = _TIME_ASS if kind == "ass" else _TIME_VTT if kind == "vtt" else _TIME_SRT
    match = pattern.fullmatch(value.strip())
    if not match:
        raise ValueError(f"无效的 {kind.upper()} 字幕时间戳：{value!r}")
    h, m, s, frac = match.groups()
    hour, minute, second = int(h or 0), int(m), int(s)
    if minute >= 60 or second >= 60:
        raise ValueError(f"字幕时间戳超出有效分秒范围：{value!r}")
    return hour * 3600 + minute * 60 + second + int(frac) / (10 ** len(frac))


def _clean_cue(text: str, kind: str) -> str:
    if kind == "ass":
        text = text.replace(r"\N", "\n").replace(r"\n", "\n").replace(r"\h", " ")
        chunks: list[str] = []
        drawing = False
        pos = 0
        for tag in re.finditer(r"\{([^}]*)\}", text):
            if not drawing:
                chunks.append(text[pos : tag.start()])
            for cmd in re.finditer(r"\\p(\d+)", tag.group(1), re.I):
                drawing = int(cmd.group(1)) > 0
            pos = tag.end()
        if not drawing:
            chunks.append(text[pos:])
        return re.sub(r"\{[^}]*\}", "", "".join(chunks)).strip()

    text = re.sub(r"<[^>]*>", "", text)
    text = re.sub(r"\{\\[^}]*\}", "", text)
    return html.unescape(text).strip()


def _language_issue(text: str) -> str | None:
    if _BRACKET_LANG.search(text):
        return "包含中文标注标签，已排除"
    if any(ch in _SIMPLIFIED_ONLY for ch in text):
        return "检测到简体中文特有字形，已排除"
    if _CJK.search(text) and not _JA_SCRIPT.search(text):
        return "纯汉字无假名，无法可靠区分日中语言，留待人工确认"
    return None


def _iter_srt(content: str) -> Iterable[tuple[str, str, str]]:
    for block in re.split(r"\n\s*\n", content.strip()):
        lines = block.splitlines()
        at = next((i for i, line in enumerate(lines) if "-->" in line), None)
        if at is not None:
            left, right = lines[at].split("-->", 1)
            yield left.strip(), right.strip().split()[0], "\n".join(lines[at + 1 :])


def _iter_vtt(content: str) -> Iterable[tuple[str, str, str]]:
    content = re.sub(r"^\ufeff?WEBVTT[^\n]*(?:\n|$)", "", content, count=1)
    content = re.sub(r"^NOTE(?:\s[^\n]*)?(?:\n(?:[^\n]*\n)*?\n|$)", "", content, flags=re.M)
    lines = content.splitlines()
    i = 0
    while i < len(lines):
        if "-->" not in lines[i]:
            i += 1
            continue
        left, right = lines[i].split("-->", 1)
        i += 1
        body: list[str] = []
        while i < len(lines) and lines[i].strip():
            body.append(lines[i])
            i += 1
        yield left.strip(), right.strip().split()[0], "\n".join(body)


def _iter_ass(content: str) -> Iterable[tuple[str, str, str]]:
    fields: list[str] = []
    in_events = False
    for line in content.splitlines():
        s = line.strip()
        if s.startswith("[") and s.endswith("]"):
            in_events = s.lower() == "[events]"
            continue
        if not in_events:
            continue
        if s.lower().startswith("format:"):
            fields = [f.strip().lower() for f in s.split(":", 1)[1].split(",")]
        elif s.lower().startswith("dialogue:") and fields:
            vals = s.split(":", 1)[1].lstrip().split(",", len(fields) - 1)
            if len(vals) != len(fields):
                continue
            rec = dict(zip(fields, vals))
            if rec.get("comment", "").strip().lower() == "yes":
                continue
            text = rec.get("text", "")
            if not re.search(r"\\p[1-9]\d*", text, re.I) and "start" in rec and "end" in rec:
                yield rec["start"].strip(), rec["end"].strip(), text


def parse_subtitles(path: str | Path, offset: float = 0.0, encoding: str = "utf-8-sig") -> dict[str, Any]:
    src = Path(path)
    if not src.is_file():
        raise ValueError(f"字幕文件不存在：{src}")
    ext = src.suffix.lower()
    if ext == ".srt":
        kind, reader = "srt", _iter_srt
    elif ext in (".ass", ".ssa"):
        kind, reader = "ass", _iter_ass
    elif ext == ".vtt":
        kind, reader = "vtt", _iter_vtt
    else:
        raise ValueError(f"仅支持 .srt / .ass / .ssa / .vtt 字幕格式：{ext}")

    content = src.read_bytes().decode(encoding).replace("\r\n", "\n").replace("\r", "\n")
    entries: list[dict[str, Any]] = []
    excluded: list[dict[str, Any]] = []

    for cue_no, (raw_s, raw_e, raw_text) in enumerate(reader(content), 1):
        start = _parse_time(raw_s, kind) + offset
        end = _parse_time(raw_e, kind) + offset
        text = _clean_cue(raw_text, kind)
        if end <= start or end <= 0:
            excluded.append({"cue": cue_no, "text": text, "reason": "时间区间无效或位于零点之前"})
            continue
        if not text:
            excluded.append({"cue": cue_no, "text": "", "reason": "空字幕行"})
            continue
        issue = _language_issue(text)
        if issue:
            excluded.append({"cue": cue_no, "text": text, "reason": issue})
            continue
        entries.append({"cue": cue_no, "start": max(0.0, start), "end": end, "text": text})

    return {"entries": entries, "excluded": excluded, "path": str(src.resolve())}


def match_subtitles(entries: list[dict[str, Any]], spans: list[Any], sample_rate: int = 48000) -> list[dict[str, Any]]:
    """计算字幕时间轴与 V4 EDL 片段区间序列的交集，并映射到输出时间轴。"""
    matched: list[dict[str, Any]] = []
    out_cursor = 0.0
    mapped_spans: list[tuple[float, float, float]] = []

    for sp in spans:
        if isinstance(sp, dict):
            rate = float(sp.get("sample_rate") or sample_rate)
            s0, s1 = sp["start_sample"] / rate, sp["end_sample"] / rate
        else:
            rate = float(sample_rate)
            s0, s1 = int(sp[0]) / rate, int(sp[1]) / rate
        mapped_spans.append((s0, s1, out_cursor))
        out_cursor += s1 - s0

    for entry in entries:
        c0, c1 = entry["start"], entry["end"]
        for s0, s1, out_start in mapped_spans:
            left, right = max(c0, s0), min(c1, s1)
            if right > left:
                matched.append({
                    "cue": entry["cue"],
                    "start": out_start + (left - s0),
                    "end": out_start + (right - s0),
                    "text": entry["text"],
                })

    matched.sort(key=lambda x: (x["start"], x["end"]))
    return matched
