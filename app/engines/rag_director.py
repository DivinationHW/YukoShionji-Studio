"""V6.0 Astral Symphony 178 条全景真声 RAG 导演引擎。

提供两级导演模式：
1. `select_local`（<1ms 零网络延迟）：融合风格映射、日文语尾/n-gram 语义耦合与声学先验，从参考池快速锁定最佳原声参考；
2. `direct_with_cloud_gpt`（可选云端导演）：通过标准 OpenAI 兼容接口（`OPENAI_API_KEY` / `OPENAI_BASE_URL` / `OPENAI_DIRECTOR_MODEL`）完成零改字微调标点（去标点空白后字符 100% 严格一致）并从候选池选定最佳原声。
"""

from __future__ import annotations

import json
import os
import re
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_RAG_DIR = ROOT / "runs" / "v6_astral_symphony" / "artifacts" / "rag_refs"

# 将前端常用 style 别名映射到 10 大标准情绪标签
STYLE_TO_EMOTION: dict[str, set[str]] = {
    "neutral": {"calm_command", "reasoning_analyze", "deep_monologue"},
    "calm_command": {"calm_command"},
    "command_calm": {"calm_command"},
    "reasoning_deploy": {"reasoning_analyze", "calm_command"},
    "reasoning_analyze": {"reasoning_analyze"},
    "casual_request": {"casual_tease", "tired_lazy"},
    "casual_tease": {"casual_tease"},
    "firm_creed": {"firm_creed", "urgent_alert"},
    "scold_tsukkomi": {"scold_tsukkomi", "proud_smug"},
    "deep_monologue": {"deep_monologue", "gentle_care"},
    "tired_lazy": {"tired_lazy", "casual_tease"},
    "gentle_care": {"gentle_care", "deep_monologue"},
    "urgent_alert": {"urgent_alert", "firm_creed"},
    "proud_smug": {"proud_smug", "scold_tsukkomi"},
}

# 纯本地轻量线索词典（当使用中性/auto风格时自动推演角色语境）
JP_EMOTION_CUES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("calm_command", ("たまえ", "しろ", "くれたまえ", "任せる", "待って", "見て", "やりたまえ")),
    ("reasoning_analyze", ("仮説", "推理", "証拠", "事実", "ネット", "警察", "調べ", "なぜなら", "整理")),
    ("firm_creed", ("ダメだ", "許さない", "条件", "ニート探偵", "僕のルール", "ありえない", "絶対")),
    ("scold_tsukkomi", ("バカ", "愚か", "マナー", "うるさい", "いい加減", "甚だしい", "呆れ")),
    ("tired_lazy", ("眠い", "疲れ", "アイス", "ドクペ", "うだりそう", "面倒", "暑い", "布団")),
    ("deep_monologue", ("昔", "死者", "忘れる", "世界", "孤独", "結局", "悲しい", "夜")),
    ("urgent_alert", ("気をつけ", "危険", "急げ", "今すぐ", "まさか", "まずい", "逃げ")),
    ("proud_smug", ("当然", "フフ", "見抜い", "思い通り", "僕に任せ", "完璧")),
    ("gentle_care", ("ありがとう", "大丈夫", "無理をするな", "心配", "少し休め")),
)

_STRIP_RE = re.compile(r"[\s、。．，！？!?「」『』・…ー―〜～\-—,.]+")


def strip_for_char_equivalence(text: str) -> str:
    """剥离标点与空白，用于校验云端气口导演是否保持文字 100% 一致。"""
    return _STRIP_RE.sub("", text).strip()


def _char_ngram_set(text: str, n: int = 2) -> set[str]:
    clean = strip_for_char_equivalence(text)
    if not clean:
        return set()
    if len(clean) < n:
        return {clean}
    grams = {clean[i : i + n] for i in range(len(clean) - n + 1)}
    grams.update(clean)
    return grams


@dataclass(slots=True)
class RagSelection:
    """RAG 导演命中结果。"""

    wav: str
    wav_path: Path
    ref_text: str
    emotion: str
    style_zh: str
    duration: float
    score: float
    directed_text: str
    director_mode: str

    def to_meta(self) -> dict[str, Any]:
        return {
            "wav": self.wav,
            "ref_text": self.ref_text,
            "emotion": self.emotion,
            "style_zh": self.style_zh,
            "duration": self.duration,
            "match_score": round(self.score, 4),
            "director_mode": self.director_mode,
        }


class AstralRagDirector:
    """紫苑寺有子 178 条全景真声 RAG 检索与云端导演。"""

    def __init__(self, rag_dir: str | Path | None = None) -> None:
        self.rag_dir = Path(rag_dir) if rag_dir else DEFAULT_RAG_DIR
        self.catalog_path = self.rag_dir / "rag_catalog.json"
        self.items: list[dict[str, Any]] = []
        self._by_wav: dict[str, dict[str, Any]] = {}
        self._item_ngrams: list[set[str]] = []
        if self.catalog_path.exists():
            self._load()

    def _load(self) -> None:
        raw = json.loads(self.catalog_path.read_text(encoding="utf-8"))
        self.items = list(raw.get("items", []))
        self._by_wav = {it["wav"]: it for it in self.items}
        self._item_ngrams = [_char_ngram_set(it.get("text", ""), 2) for it in self.items]

    @property
    def is_ready(self) -> bool:
        return bool(self.items)

    def _infer_target_emotions(self, text: str, style: str) -> set[str]:
        norm = style.strip().lower()
        if norm and norm not in {"neutral", "auto", "rag", "astral_rag_local"}:
            mapped = STYLE_TO_EMOTION.get(norm)
            if mapped:
                return mapped

        inferred: set[str] = set()
        for emo, cues in JP_EMOTION_CUES:
            if any(c in text for c in cues):
                inferred.add(emo)
        if "？" in text or "?" in text:
            inferred.add("scold_tsukkomi")
            inferred.add("casual_tease")
        if "！" in text or "!" in text:
            inferred.add("firm_creed")
            inferred.add("urgent_alert")
        if "…" in text:
            inferred.add("deep_monologue")
            inferred.add("tired_lazy")
        if not inferred:
            inferred = {"calm_command", "reasoning_analyze"}
        return inferred

    def _resolve_wav_path(self, item: dict[str, Any]) -> Path:
        rel = item.get("rel_path")
        if rel:
            p = self.rag_dir.parent / rel
            if p.exists():
                return p
        return self.rag_dir / item["wav"]

    def _build_selection(
        self,
        item: dict[str, Any],
        score: float,
        directed_text: str,
        director_mode: str,
    ) -> RagSelection:
        return RagSelection(
            wav=item["wav"],
            wav_path=self._resolve_wav_path(item),
            ref_text=item["text"],
            emotion=item.get("emotion", "calm_command"),
            style_zh=item.get("style_zh", "冷静推理"),
            duration=float(item.get("duration", 5.0)),
            score=float(score),
            directed_text=directed_text,
            director_mode=director_mode,
        )

    def rank_candidates(
        self,
        text: str,
        style: str = "Neutral",
        top_k: int = 8,
    ) -> list[tuple[float, dict[str, Any]]]:
        """纯本地 <1ms 对全库参考做多维融合排序。"""
        if not self.items:
            return []

        target_emotions = self._infer_target_emotions(text, style)
        query_grams = _char_ngram_set(text, 2)
        target_len = len(strip_for_char_equivalence(text))
        is_question = ("？" in text) or ("?" in text)
        is_exclaim = ("！" in text) or ("!" in text)

        scored: list[tuple[float, dict[str, Any]]] = []
        for idx, item in enumerate(self.items):
            s = float(item.get("score", 0.88)) * 0.28
            emo = item.get("emotion", "")
            g_hint = item.get("golden_style_hint", "")
            if emo in target_emotions:
                s += 0.36
            elif style.strip().lower() and style.strip().lower() == g_hint.lower():
                s += 0.40

            ref_grams = self._item_ngrams[idx]
            if query_grams and ref_grams:
                inter = len(query_grams & ref_grams)
                union = len(query_grams | ref_grams)
                s += 0.24 * (inter / max(union, 1))

            # 时长区间甜点（4.0s~8.2s 最稳）与文本篇幅匹配
            dur = float(item.get("duration", 5.0))
            if 4.0 <= dur <= 8.2:
                s += 0.08
            ref_len = len(strip_for_char_equivalence(item.get("text", "")))
            len_ratio = min(target_len + 8, ref_len + 8) / max(target_len + 8, ref_len + 8, 1)
            s += 0.06 * len_ratio

            # 句末标点呼应（疑问对疑问、感叹对感叹）
            ref_txt = item.get("text", "")
            if is_question and ("？" in ref_txt or "?" in ref_txt):
                s += 0.05
            if is_exclaim and ("！" in ref_txt or "!" in ref_txt):
                s += 0.05

            if item.get("is_elite"):
                s += 0.03
            if item.get("is_golden"):
                s += 0.02

            scored.append((s, item))

        scored.sort(key=lambda x: x[0], reverse=True)
        return scored[: max(1, top_k)]

    def select_local(
        self,
        text: str,
        style: str = "Neutral",
        explicit_ref_wav: str | None = None,
    ) -> RagSelection | None:
        """零延迟本地 RAG 参考匹配（支持显式指定 wav 覆盖）。"""
        if not self.items:
            return None

        if explicit_ref_wav:
            key = Path(explicit_ref_wav).name
            if key in self._by_wav:
                return self._build_selection(
                    self._by_wav[key],
                    score=1.0,
                    directed_text=text,
                    director_mode="explicit_ref",
                )

        ranked = self.rank_candidates(text=text, style=style, top_k=1)
        if not ranked:
            return None
        best_score, best_item = ranked[0]
        return self._build_selection(
            best_item,
            score=best_score,
            directed_text=text,
            director_mode="astral_rag_local",
        )

    def direct_with_cloud_gpt(
        self,
        text: str,
        style: str = "Neutral",
        top_k: int = 8,
    ) -> RagSelection | None:
        """调用 OpenAI 兼容接口完成零改字呼吸标点微调并从 Top-K 选定最佳真声参考。"""
        if not self.items:
            return None

        api_key = os.environ.get("OPENAI_API_KEY", "").strip()
        if not api_key:
            raise RuntimeError(
                "未配置 OPENAI_API_KEY，请配置 OpenAI 兼容环境变量或直接使用本地零依赖 RAG-178"
            )
        base_url = os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1").strip().rstrip("/")
        model_name = os.environ.get("OPENAI_DIRECTOR_MODEL", "gpt-4o-mini").strip() or "gpt-4o-mini"

        candidates = self.rank_candidates(text=text, style=style, top_k=top_k)
        cand_payload = [
            {
                "wav": it["wav"],
                "emotion": it.get("emotion", ""),
                "style_zh": it.get("style_zh", ""),
                "duration": it.get("duration", 5.0),
                "text": it["text"],
            }
            for _, it in candidates
        ]

        cand_lines = "\n".join(
            f"- {c['wav']} | {c['emotion']}({c['style_zh']}) | {c['duration']}s | {c['text']}"
            for c in cand_payload
        )
        prompt = (
            "你是日语语音导演，负责为角色『紫苑寺有子（冷静毒舌的少女尼特侦探）』编排合成。\n"
            "任务 1：对输入台词做【仅限标点符号与气口停顿】的微调（只允许插删 、 。 ！ ？ … 或全角/半角空格），严禁修改、增删或替换任何假名、汉字或字母！\n"
            "任务 2：从以下候选参考录音中选定最适合示范本句语气的 1 条 wav。\n"
            f"用户期望风格：{style}\n"
            f"输入台词：{text}\n"
            f"候选参考录音：\n{cand_lines}\n\n"
            '仅输出 JSON：{"directed_text": "...", "selected_wav": "000xxx.wav", "reason_zh": "..."}'
        )

        body = json.dumps(
            {
                "model": model_name,
                "messages": [{"role": "user", "content": prompt}],
                "temperature": 0.2,
                "response_format": {"type": "json_object"},
            },
            ensure_ascii=False,
        ).encode("utf-8")
        req = urllib.request.Request(
            f"{base_url}/chat/completions",
            data=body,
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            },
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=60) as resp:
            res = json.loads(resp.read().decode("utf-8"))

        text_out = ""
        choices = res.get("choices") or []
        if choices and isinstance(choices[0], dict):
            msg = choices[0].get("message") or {}
            text_out = str(msg.get("content") or "").strip()
        if not text_out and isinstance(res.get("output_text"), str):
            text_out = res["output_text"].strip()
        if text_out.startswith("```"):
            text_out = text_out.split("\n", 1)[1].rsplit("```", 1)[0].strip()

        m = re.search(r"\{.*\}", text_out, re.DOTALL)
        parsed = json.loads(m.group(0)) if m else json.loads(text_out)
        directed = str(parsed.get("directed_text") or text).strip()
        # 铁律校验：去标点空白后与原文字符 100% 完全相同，否则拒用文本改动
        if strip_for_char_equivalence(directed) != strip_for_char_equivalence(text):
            directed = text

        chosen_wav = str(parsed.get("selected_wav") or "").strip()
        chosen_item = self._by_wav.get(chosen_wav) or candidates[0][1]
        return self._build_selection(
            chosen_item,
            score=1.0,
            directed_text=directed,
            director_mode="astral_gpt_director",
        )
