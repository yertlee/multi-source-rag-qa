from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List


def chunk_segments(
    segments: List[Dict[str, Any]],
    chunk_size: int,
    chunk_overlap: int,
) -> Dict[str, Any]:
    """将 segments 按字符窗口切分为 chunks，并返回实际使用的配置。"""
    chunks: List[Dict[str, Any]] = []
    effective_chunk_size = chunk_size if chunk_size > 0 else 100
    effective_overlap = chunk_overlap

    if effective_overlap >= effective_chunk_size:
        effective_overlap = max(0, effective_chunk_size // 2)

    step = max(1, effective_chunk_size - effective_overlap)
    global_chunk_index = 0

    for seg in segments:
        text = (seg.get("text") or "").strip()
        if not text:
            continue

        base_meta = {
            "file_name": seg.get("file_name"),
            "source_type": seg.get("source_type"),
            "source_segment_index": seg.get("segment_index"),
            "page_number": seg.get("page_number"),
            "paragraph_id": seg.get("paragraph_id"),
            "sheet_name": seg.get("sheet_name"),
            "row_index": seg.get("row_index"),
        }

        text_len = len(text)
        if text_len <= effective_chunk_size:
            chunk_text = text
            preview = chunk_text[:120]
            chunks.append(
                {
                    "chunk_id": f"{base_meta['file_name']}:{base_meta['source_segment_index']}:0",
                    "chunk_index": global_chunk_index,
                    "text": chunk_text,
                    "text_preview": preview,
                    "char_count": len(chunk_text),
                    **base_meta,
                }
            )
            global_chunk_index += 1
            continue

        start = 0
        local_index = 0
        while start < text_len:
            end = min(start + effective_chunk_size, text_len)
            chunk_text = text[start:end]
            chunk_text = chunk_text.strip()
            if chunk_text:
                preview = chunk_text[:120]
                chunks.append(
                    {
                        "chunk_id": f"{base_meta['file_name']}:{base_meta['source_segment_index']}:{local_index}",
                        "chunk_index": global_chunk_index,
                        "text": chunk_text,
                        "text_preview": preview,
                        "char_count": len(chunk_text),
                        **base_meta,
                    }
                )
                global_chunk_index += 1
                local_index += 1
            if end == text_len:
                break
            start += step

    return {
        "chunks": chunks,
        "chunk_size": effective_chunk_size,
        "chunk_overlap": effective_overlap,
    }


def save_chunks_json(
    output_path: Path,
    session_name: str,
    chunk_size: int,
    chunk_overlap: int,
    chunks: List[Dict[str, Any]],
) -> None:
    """将 chunk 结果保存为 JSON 文件。"""
    payload = {
        "session_name": session_name,
        "chunk_config": {
            "chunk_size": chunk_size,
            "chunk_overlap": chunk_overlap,
        },
        "total_chunks": len(chunks),
        "chunks": chunks,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

