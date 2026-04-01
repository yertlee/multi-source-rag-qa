from __future__ import annotations

from typing import Any, Dict, List, Tuple

from .openai_utils import get_openai_client


DEFAULT_MODEL_NAME = "gpt-4o-mini"


def _format_graph_context(graph_context: Dict[str, Any] | None) -> str:
    if not graph_context:
        return (
            "Matched Entities:\n- none\n\n"
            "Relevant Relations:\n- none\n\n"
            "Relevant Communities:\n- none\n\n"
            "Graph Trace:\n- none"
        )

    matched_entities = graph_context.get("matched_entities") or []
    relations = graph_context.get("relations") or []
    communities = graph_context.get("communities") or []
    trace = graph_context.get("trace") or []

    entity_lines = [
        f"- {item.get('name')} ({item.get('type')}, score={float(item.get('score', 0.0)):.3f}, source={item.get('source')})"
        for item in matched_entities[:10]
    ] or ["- none"]

    relation_lines = [
        (
            f"- {relation.get('head')} --{relation.get('relation')}--> {relation.get('tail')} "
            f"[chunk={relation.get('chunk_id')}, verified={relation.get('verification_status')}]"
        )
        for relation in relations[:12]
    ] or ["- none"]

    community_lines: List[str] = []
    for community in communities[:4]:
        key_facts = "；".join((community.get("key_facts") or [])[:3]) or "none"
        community_lines.append(
            (
                f"- {community.get('community_id')}: {community.get('summary') or 'none'}\n"
                f"  entities={', '.join((community.get('entity_names') or [])[:5]) or 'none'}\n"
                f"  key_facts={key_facts}"
            )
        )
    if not community_lines:
        community_lines.append("- none")

    trace_lines = [f"- {item}" for item in trace[:16]] or ["- none"]

    return "\n".join(
        [
            "Matched Entities:",
            *entity_lines,
            "",
            "Relevant Relations:",
            *relation_lines,
            "",
            "Relevant Communities:",
            *community_lines,
            "",
            "Graph Trace:",
            *trace_lines,
        ]
    )


def generate_rag_answer(
    question: str,
    retrieved_chunks: List[Dict[str, Any]],
    model_name: str | None = None,
    *,
    graph_context: Dict[str, Any] | None = None,
    retrieval_mode: str | None = None,
) -> Tuple[str, List[Dict[str, Any]]]:
    if not (question or "").strip():
        raise ValueError("Question must not be empty.")
    if not retrieved_chunks:
        raise ValueError("No retrieved chunks were provided to answer the question.")

    client = get_openai_client()
    model = model_name or DEFAULT_MODEL_NAME
    mode_label = retrieval_mode or "vector_only"

    chunk_lines: List[str] = []
    for idx, item in enumerate(retrieved_chunks, start=1):
        chunk = item.get("chunk") or {}
        matched_entities = chunk.get("graph_matched_entities") or []
        community_hits = chunk.get("community_hits") or []
        entity_names = ", ".join(entity.get("name") for entity in matched_entities[:6] if entity.get("name"))
        community_ids = ", ".join(hit.get("community_id") for hit in community_hits[:4] if hit.get("community_id"))
        chunk_lines.append(
            "\n".join(
                [
                    f"[Supporting Chunk {idx}]",
                    f"source_file: {chunk.get('file_name')}",
                    f"chunk_id: {chunk.get('chunk_id')}",
                    f"score: {float(item.get('combined_score') or item.get('score') or 0.0):.3f}",
                    f"matched_entities: {entity_names or 'n/a'}",
                    f"matched_communities: {community_ids or 'n/a'}",
                    "content:",
                    str(chunk.get("text") or ""),
                ]
            )
        )

    context_text = "\n\n".join(chunk_lines)
    graph_text = _format_graph_context(graph_context)

    system_prompt = (
        "You are a careful graph-enhanced RAG assistant. "
        "Answer only from the supplied evidence. "
        "Use graph relations and community summaries only as grounded organizers of the chunk evidence. "
        "If chunk evidence conflicts with summary-level context, trust the chunk evidence. "
        "If evidence is incomplete, say what is supported and what remains uncertain. "
        "Answer in Chinese."
    )
    user_prompt = (
        f"Retrieval mode: {mode_label}\n\n"
        f"User Query:\n{question}\n\n"
        f"{graph_text}\n\n"
        f"Supporting Chunks:\n{context_text}\n\n"
        "Please provide:\n"
        "1. A concise answer.\n"
        "2. A short evidence summary mentioning key entities, relations, and communities when useful.\n"
        "3. Do not use information outside the supplied context.\n"
        "4. If some information is only weakly supported, mark it as uncertain."
    )

    try:
        response = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.2,
        )
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError(f"Failed to call LLM API: {exc}") from exc

    answer_text = (response.choices[0].message.content or "").strip()
    used_citations: List[Dict[str, Any]] = []
    for item in retrieved_chunks:
        chunk = item.get("chunk") or {}
        used_citations.append(
            {
                "file_name": chunk.get("file_name"),
                "chunk_index": chunk.get("chunk_index"),
                "chunk_id": chunk.get("chunk_id"),
                "text_preview": chunk.get("text_preview") or (chunk.get("text") or "")[:120],
                "page_number": chunk.get("page_number"),
                "paragraph_id": chunk.get("paragraph_id"),
                "sheet_name": chunk.get("sheet_name"),
                "row_index": chunk.get("row_index"),
            }
        )
    return answer_text, used_citations
