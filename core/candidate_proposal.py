from __future__ import annotations

import re
import unicodedata
from typing import Any, Dict, List, Sequence


TIME_PATTERN = re.compile(
    r"((?:20\d{2}[/-])?\d{1,2}[/-]\d{1,2}(?:\s+\d{1,2}:\d{2}(?::\d{2})?)?"
    r"|(?:20\d{2}\s*年)?\d{1,2}\s*月\d{1,2}\s*日(?:\s*\d{1,2}:\d{2}(?::\d{2})?)?"
    r"|\d{1,2}:\d{2}(?::\d{2})?)"
)
NUMBER_WITH_UNIT_PATTERN = re.compile(
    r"(\d+(?:\.\d+)?\s*(?:%|人|次|项|页|章|节|小时|分钟|秒|GB|MB|TB|ms|s|kg|km|m|mL|万元|亿元)?)",
    re.IGNORECASE,
)
MARKDOWN_HEADING_PATTERN = re.compile(r"^\s{0,3}#{1,6}\s+(.+?)\s*$")
LIST_PATTERN = re.compile(r"^\s*(?:[-*•]|(?:\d+|[一二三四五六七八九十]+)[.)、])\s*(.+?)\s*$")
KV_PATTERN = re.compile(r"^\s*(.{1,32}?)\s*[:：]\s*(.{1,120})\s*$")
QUESTION_PREFIX_PATTERN = re.compile(r"^\s*(?:q[:：]|问[:：])", re.IGNORECASE)
QUESTION_TOKEN_PATTERN = re.compile(r"\b(?:what|why|how|when|where|who|which|can|should|is|are|do|does|did)\b", re.IGNORECASE)
PROCESS_HINT_PATTERN = re.compile(r"(?:step\s*\d+|流程|阶段|步骤|第一步|第二步|第三步)", re.IGNORECASE)

CN_QUESTION_TOKENS = ("什么", "为何", "为什么", "如何", "多少", "几个", "哪些", "是否", "何时")
GENERIC_STOP_TERMS = {
    "说明",
    "备注",
    "附件",
    "来源",
    "目录",
    "内容",
    "问题",
    "答案",
    "标题",
    "信息",
    "要求",
    "事项",
    "表格",
    "文本",
    "文档",
    "the",
    "and",
    "for",
    "with",
    "from",
}


def normalize_surface(text: str) -> str:
    raw = unicodedata.normalize("NFKC", (text or "").strip())
    if not raw:
        return ""
    raw = re.sub(r"\s+", " ", raw)
    raw = raw.strip(",:;，。；？！()[]{}<>《》“”\"'`")
    return raw


def detect_chunk_style(text: str, chunk: Dict[str, Any] | None = None) -> str:
    metadata = chunk or {}
    source_type = str(metadata.get("source_type") or "").lower()
    file_name = str(metadata.get("file_name") or "").lower()
    lines = _non_empty_lines(text)
    if not lines:
        return "narrative"

    if source_type in {"table", "spreadsheet"} or file_name.endswith(".xlsx"):
        return "table"

    pipe_lines = sum(1 for line in lines if "|" in line or "\t" in line)
    kv_lines = sum(1 for line in lines if KV_PATTERN.match(line))
    question_lines = sum(
        1
        for line in lines
        if QUESTION_PREFIX_PATTERN.match(line)
        or line.endswith("?")
        or line.endswith("？")
        or QUESTION_TOKEN_PATTERN.search(line)
        or any(token in line for token in CN_QUESTION_TOKENS)
    )
    list_lines = sum(1 for line in lines if LIST_PATTERN.match(line))
    process_lines = sum(1 for line in lines if PROCESS_HINT_PATTERN.search(line))

    if pipe_lines >= 2:
        return "table"
    if question_lines >= 2:
        return "faq"
    if process_lines >= 2:
        return "process"
    if list_lines >= 2:
        return "list"
    if kv_lines >= max(2, len(lines) // 3):
        return "form_like"
    return "narrative"


def propose_chunk_candidates(
    text: str,
    *,
    chunk: Dict[str, Any] | None = None,
    max_candidates: int = 24,
) -> Dict[str, Any]:
    normalized_text = unicodedata.normalize("NFKC", text or "")
    lines = _non_empty_lines(normalized_text)
    chunk_style = detect_chunk_style(normalized_text, chunk)
    heading = _extract_heading(lines)
    kv_pairs = _extract_kv_pairs(lines)
    list_items = _extract_list_items(lines)
    time_spans = _extract_spans(normalized_text, TIME_PATTERN, source="time_span", limit=8)
    numeric_spans = _extract_numeric_spans(normalized_text, limit=10)
    structure_hints = _build_structure_hints(
        chunk_style=chunk_style,
        heading=heading,
        kv_pairs=kv_pairs,
        list_items=list_items,
        time_spans=time_spans,
        numeric_spans=numeric_spans,
        chunk=chunk,
    )
    candidates = _build_structure_candidates(
        heading=heading,
        kv_pairs=kv_pairs,
        list_items=list_items,
        time_spans=time_spans,
        numeric_spans=numeric_spans,
        max_candidates=max_candidates,
    )

    return {
        "chunk_id": (chunk or {}).get("chunk_id"),
        "source_doc": (chunk or {}).get("file_name"),
        "chunk_style": chunk_style,
        "heading": heading,
        "structure_hints": structure_hints,
        "kv_pairs": kv_pairs[:10],
        "time_spans": time_spans[:8],
        "numeric_spans": numeric_spans[:10],
        "candidates": candidates,
    }


def build_candidate_strings(
    proposal_result: Dict[str, Any],
    *,
    max_candidates: int = 18,
    include_sources: Sequence[str] | None = None,
) -> List[str]:
    include_sources = set(include_sources or [])
    values: List[str] = []
    seen = set()
    for item in proposal_result.get("candidates") or []:
        if include_sources and item.get("source") not in include_sources:
            continue
        text = normalize_surface(item.get("text") or "")
        if not text:
            continue
        key = text.lower()
        if key in seen:
            continue
        seen.add(key)
        values.append(text)
        if len(values) >= max_candidates:
            break
    return values


def extract_query_concepts_generic(query: str, *, max_concepts: int = 8) -> List[Dict[str, Any]]:
    proposal = propose_chunk_candidates(query, chunk={"source_type": "query"}, max_candidates=max_concepts * 2)
    keep_numeric = bool(re.search(r"\d", query)) or any(
        token in query.lower() for token in ("how many", "count", "number", "amount")
    ) or any(token in query for token in ("多少", "几个", "数量", "人数"))
    keep_time = any(token in query.lower() for token in ("when", "date", "time", "deadline")) or any(
        token in query for token in ("何时", "日期", "时间", "截止")
    )

    concepts: List[Dict[str, Any]] = []
    for item in proposal.get("candidates") or []:
        value = item.get("text") or ""
        source = item.get("source") or ""
        if source == "numeric_span" and not keep_numeric:
            continue
        if source == "time_span" and not keep_time:
            continue
        if QUESTION_TOKEN_PATTERN.search(value) or any(token in value for token in CN_QUESTION_TOKENS):
            continue
        concepts.append(
            {
                "name": value,
                "source": source,
                "confidence": item.get("confidence"),
            }
        )
        if len(concepts) >= max_concepts:
            break

    if not concepts:
        fallback = normalize_surface(query)
        if fallback and len(fallback) <= 32 and not QUESTION_TOKEN_PATTERN.search(fallback):
            concepts.append({"name": fallback, "source": "query_fallback", "confidence": 0.36})
    return concepts


def _non_empty_lines(text: str) -> List[str]:
    return [line.strip() for line in (text or "").splitlines() if line.strip()]


def _extract_heading(lines: Sequence[str]) -> str | None:
    for line in lines[:4]:
        heading_match = MARKDOWN_HEADING_PATTERN.match(line)
        candidate = heading_match.group(1) if heading_match else re.sub(r"^[#\-\d.、)\s]+", "", line)
        candidate = normalize_surface(candidate)
        if 2 <= len(candidate) <= 64:
            return candidate
    return None


def _extract_kv_pairs(lines: Sequence[str]) -> List[Dict[str, str]]:
    pairs: List[Dict[str, str]] = []
    seen = set()
    for line in lines:
        match = KV_PATTERN.match(line)
        if not match:
            continue
        key = normalize_surface(match.group(1))
        value = normalize_surface(match.group(2))
        if not key or not value or key.lower() in GENERIC_STOP_TERMS:
            continue
        dedupe_key = (key.lower(), value.lower())
        if dedupe_key in seen:
            continue
        seen.add(dedupe_key)
        pairs.append({"key": key, "value": value, "evidence_span": normalize_surface(line)[:240]})
    return pairs


def _extract_list_items(lines: Sequence[str]) -> List[Dict[str, str]]:
    items: List[Dict[str, str]] = []
    seen = set()
    for line in lines:
        match = LIST_PATTERN.match(line)
        if not match:
            continue
        value = normalize_surface(match.group(1))
        if not value or value.lower() in GENERIC_STOP_TERMS:
            continue
        key = value.lower()
        if key in seen:
            continue
        seen.add(key)
        items.append({"text": value, "evidence_span": normalize_surface(line)[:240]})
    return items


def _extract_spans(text: str, pattern: re.Pattern[str], *, source: str, limit: int) -> List[Dict[str, str]]:
    spans: List[Dict[str, str]] = []
    seen = set()
    for match in pattern.finditer(text):
        value = normalize_surface(match.group(1) if match.groups() else match.group(0))
        if not value:
            continue
        key = value.lower()
        if key in seen:
            continue
        seen.add(key)
        spans.append({"text": value, "evidence_span": value[:240], "source": source})
        if len(spans) >= limit:
            break
    return spans


def _extract_numeric_spans(text: str, *, limit: int) -> List[Dict[str, str]]:
    spans: List[Dict[str, str]] = []
    seen = set()
    for match in NUMBER_WITH_UNIT_PATTERN.finditer(text):
        value = normalize_surface(match.group(1))
        if not value or not re.search(r"\d", value):
            continue
        key = value.lower()
        if key in seen:
            continue
        seen.add(key)
        spans.append({"text": value, "evidence_span": value[:240], "source": "numeric_span"})
        if len(spans) >= limit:
            break
    return spans


def _build_structure_hints(
    *,
    chunk_style: str,
    heading: str | None,
    kv_pairs: Sequence[Dict[str, str]],
    list_items: Sequence[Dict[str, str]],
    time_spans: Sequence[Dict[str, str]],
    numeric_spans: Sequence[Dict[str, str]],
    chunk: Dict[str, Any] | None,
) -> List[str]:
    hints = [f"chunk_style:{chunk_style}"]
    if heading:
        hints.append("heading_present")
    if kv_pairs:
        hints.append("kv_pairs_present")
    if list_items:
        hints.append("list_items_present")
    if time_spans:
        hints.append("temporal_signal_present")
    if numeric_spans:
        hints.append("numeric_signal_present")

    source_type = normalize_surface(str((chunk or {}).get("source_type") or "")).lower()
    if source_type:
        hints.append(f"source_type:{source_type}")

    ordered: List[str] = []
    seen = set()
    for hint in hints:
        if hint not in seen:
            seen.add(hint)
            ordered.append(hint)
    return ordered


def _build_structure_candidates(
    *,
    heading: str | None,
    kv_pairs: Sequence[Dict[str, str]],
    list_items: Sequence[Dict[str, str]],
    time_spans: Sequence[Dict[str, str]],
    numeric_spans: Sequence[Dict[str, str]],
    max_candidates: int,
) -> List[Dict[str, Any]]:
    candidates: List[Dict[str, Any]] = []
    seen = set()

    def add(text: str, source: str, confidence: float, evidence_span: str) -> None:
        value = normalize_surface(text)
        if not value or value.lower() in GENERIC_STOP_TERMS:
            return
        key = (value.lower(), source)
        if key in seen:
            return
        seen.add(key)
        candidates.append(
            {
                "text": value,
                "normalized": value,
                "source": source,
                "confidence": round(confidence, 3),
                "evidence_span": normalize_surface(evidence_span or value)[:240],
            }
        )

    if heading:
        add(heading, "heading", 0.82, heading)
    for pair in kv_pairs[:10]:
        add(pair.get("key") or "", "kv_key", 0.66, pair.get("evidence_span") or "")
        add(pair.get("value") or "", "kv_value", 0.64, pair.get("evidence_span") or "")
    for item in list_items[:8]:
        add(item.get("text") or "", "list_item", 0.58, item.get("evidence_span") or "")
    for span in time_spans[:6]:
        add(span.get("text") or "", "time_span", 0.62, span.get("evidence_span") or "")
    for span in numeric_spans[:6]:
        add(span.get("text") or "", "numeric_span", 0.56, span.get("evidence_span") or "")

    candidates.sort(key=lambda item: (-float(item["confidence"]), _source_priority(item["source"]), len(item["text"])))
    return candidates[:max_candidates]


def _source_priority(source: str) -> int:
    order = {
        "heading": 0,
        "kv_key": 1,
        "kv_value": 2,
        "list_item": 3,
        "time_span": 4,
        "numeric_span": 5,
    }
    return order.get(source, 99)
