from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Tuple

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer


DEFAULT_MODEL_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
FALLBACK_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


@lru_cache(maxsize=4)
def _load_embedding_model(model_name: str) -> SentenceTransformer:
    """
    加载 embedding 模型；失败时回退到备用模型。
    """
    try:
        return SentenceTransformer(model_name)
    except Exception:
        return SentenceTransformer(FALLBACK_MODEL_NAME)


def build_faiss_index(
    chunks: List[Dict[str, Any]],
    model_name: str = DEFAULT_MODEL_NAME,
) -> Tuple[faiss.IndexFlatIP, List[str], int]:
    """基于 chunks 构建 FAISS 索引，返回索引与 chunk_id 列表。"""
    if not chunks:
        raise ValueError("No chunks to index.")

    model = _load_embedding_model(model_name)
    texts = [ch["text"] for ch in chunks]
    embeddings = model.encode(texts, convert_to_numpy=True, show_progress_bar=False)

    faiss.normalize_L2(embeddings)
    dim = embeddings.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(embeddings)

    chunk_ids = [ch["chunk_id"] for ch in chunks]
    return index, chunk_ids, dim


def save_faiss_index(
    index: faiss.IndexFlatIP,
    output_path: Path,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, str(output_path))


def save_index_metadata(
    output_path: Path,
    session_name: str,
    model_name: str,
    chunks: List[Dict[str, Any]],
    chunk_ids: List[str],
) -> None:
    meta = {
        "session_name": session_name,
        "embedding_model": model_name,
        "total_chunks": len(chunks),
        "chunk_ids": chunk_ids,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)


def load_faiss_index(
    index_path: Path,
) -> faiss.IndexFlatIP:
    return faiss.read_index(str(index_path))


def load_index_metadata(
    meta_path: Path,
) -> Dict[str, Any]:
    with meta_path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _parent_key_for_chunk(chunk: Dict[str, Any]) -> str:
    """
    父级 key：以“文件 + 源片段索引”作为 parent。
    """
    file_name = chunk.get("file_name") or ""
    seg_idx = chunk.get("source_segment_index")
    return f"{file_name}:{seg_idx}"


def _local_index_from_chunk_id(chunk_id: str | None) -> int | None:
    if not chunk_id:
        return None
    parts = str(chunk_id).split(":")
    if not parts:
        return None
    try:
        return int(parts[-1])
    except Exception:
        return None


def _build_parent_children_map(all_chunks: List[Dict[str, Any]]) -> Dict[str, List[Dict[str, Any]]]:
    parent_to_children: Dict[str, List[Dict[str, Any]]] = {}
    for ch in all_chunks:
        pk = _parent_key_for_chunk(ch)
        parent_to_children.setdefault(pk, []).append(ch)

    def _sort_key(ch: Dict[str, Any]) -> tuple:
        local_idx = _local_index_from_chunk_id(ch.get("chunk_id"))
        chunk_idx = ch.get("chunk_index")
        return (
            10**9 if local_idx is None else local_idx,
            10**9 if chunk_idx is None else int(chunk_idx),
        )

    for pk, children in parent_to_children.items():
        children.sort(key=_sort_key)
        parent_to_children[pk] = children

    return parent_to_children


def semantic_search(
    query: str,
    index: faiss.IndexFlatIP,
    model_name: str,
    chunk_ids: List[str],
    all_chunks: List[Dict[str, Any]],
    top_k: int = 3,
    group_by_parent: bool = False,
    parent_window: int = 1,
    max_parent_chars: int = 1800,
) -> List[Dict[str, Any]]:
    """
    对 query 做语义检索；可选按 parent 聚合结果。
    """
    query = query.strip()
    if not query:
        return []

    model = _load_embedding_model(model_name)
    q_emb = model.encode([query], convert_to_numpy=True, show_progress_bar=False)
    faiss.normalize_L2(q_emb)

    faiss_k = max(top_k * (10 if group_by_parent else 1), 8)
    scores, indices = index.search(q_emb, faiss_k)
    scores = scores[0]
    indices = indices[0]

    id_to_chunk = {ch["chunk_id"]: ch for ch in all_chunks}

    keyword_chars = {c for c in query if not c.isspace()}

    candidates: List[Dict[str, Any]] = []
    for score, idx in zip(scores, indices):
        if idx < 0 or idx >= len(chunk_ids):
            continue
        cid = chunk_ids[idx]
        ch = id_to_chunk.get(cid)
        if not ch:
            continue

        text = (ch.get("text") or "").strip()
        keyword_hits = 0
        for c in keyword_chars:
            if c and c in text:
                keyword_hits += 1

        penalty = 0.0
        if len(text) < 12:
            penalty -= 0.2
        stripped = text.lstrip()
        if stripped.startswith("#"):
            penalty -= 0.2
        if "来源" in text and len(text) < 30:
            penalty -= 0.2

        combined_score = float(score) + 0.05 * keyword_hits + penalty

        candidates.append(
            {
                "score": float(score),
                "combined_score": combined_score,
                "keyword_hits": keyword_hits,
                "chunk": ch,
            }
        )

    if not group_by_parent:
        candidates.sort(key=lambda x: x["combined_score"], reverse=True)
        return candidates[:top_k]

    parent_to_children = _build_parent_children_map(all_chunks)

    parent_buckets: Dict[str, List[Dict[str, Any]]] = {}
    for item in candidates:
        ch = item.get("chunk") or {}
        pk = _parent_key_for_chunk(ch)
        parent_buckets.setdefault(pk, []).append(item)

    parent_results: List[Dict[str, Any]] = []

    for pk, items in parent_buckets.items():
        items.sort(key=lambda x: x["combined_score"], reverse=True)
        best = items[0]

        agg = float(best["combined_score"])
        for rank, it in enumerate(items[1:4], start=1):
            agg += float(it["combined_score"]) * (0.35 / rank)

        best_child = best.get("chunk") or {}
        best_local = _local_index_from_chunk_id(best_child.get("chunk_id"))

        children_sorted = parent_to_children.get(pk) or [best_child]
        if best_local is None:
            try:
                center_pos = next(i for i, c in enumerate(children_sorted) if c.get("chunk_id") == best_child.get("chunk_id"))
            except StopIteration:
                center_pos = 0
        else:
            center_pos = None
            for i, c in enumerate(children_sorted):
                if _local_index_from_chunk_id(c.get("chunk_id")) == best_local:
                    center_pos = i
                    break
            if center_pos is None:
                try:
                    center_pos = next(i for i, c in enumerate(children_sorted) if c.get("chunk_id") == best_child.get("chunk_id"))
                except StopIteration:
                    center_pos = 0

        start = max(0, int(center_pos) - max(0, int(parent_window)))
        end = min(len(children_sorted), int(center_pos) + max(0, int(parent_window)) + 1)
        window_children = children_sorted[start:end]

        merged_text_parts: List[str] = []
        merged_char_count = 0
        used_child_chunk_ids: List[str] = []
        used_child_chunk_indices: List[int] = []

        for c in window_children:
            t = (c.get("text") or "").strip()
            if not t:
                continue
            projected = merged_char_count + len(t) + (2 if merged_text_parts else 0)
            if max_parent_chars > 0 and projected > max_parent_chars and merged_text_parts:
                break
            merged_text_parts.append(t)
            merged_char_count += len(t)
            if c.get("chunk_id"):
                used_child_chunk_ids.append(str(c.get("chunk_id")))
            if c.get("chunk_index") is not None:
                try:
                    used_child_chunk_indices.append(int(c.get("chunk_index")))
                except Exception:
                    pass

        merged_text = "\n\n".join(merged_text_parts).strip()
        if not merged_text:
            merged_text = (best_child.get("text") or "").strip()
            merged_char_count = len(merged_text)

        parent_chunk: Dict[str, Any] = {
            "chunk_id": f"parent:{pk}",
            "chunk_index": best_child.get("chunk_index"),
            "text": merged_text,
            "text_preview": merged_text[:120],
            "char_count": merged_char_count,
            "file_name": best_child.get("file_name"),
            "source_type": best_child.get("source_type"),
            "source_segment_index": best_child.get("source_segment_index"),
            "page_number": best_child.get("page_number"),
            "paragraph_id": best_child.get("paragraph_id"),
            "sheet_name": best_child.get("sheet_name"),
            "row_index": best_child.get("row_index"),
            "child_chunk_ids": used_child_chunk_ids,
            "child_chunk_indices": used_child_chunk_indices,
        }

        parent_results.append(
            {
                "score": float(best.get("score", 0.0)),
                "combined_score": float(agg),
                "keyword_hits": int(best.get("keyword_hits", 0)),
                "chunk": parent_chunk,
                "parent_key": pk,
                "matched_children": [
                    {
                        "chunk_id": (it.get("chunk") or {}).get("chunk_id"),
                        "chunk_index": (it.get("chunk") or {}).get("chunk_index"),
                        "score": it.get("score"),
                        "combined_score": it.get("combined_score"),
                    }
                    for it in items[:5]
                ],
            }
        )

    parent_results.sort(key=lambda x: x["combined_score"], reverse=True)
    return parent_results[:top_k]

