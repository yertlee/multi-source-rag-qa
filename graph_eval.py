from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List

from core.graph_store import GraphStore
from core.session_persistence import load_chunks_from_file, load_sessions


def _save_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def _safe_div(numerator: float, denominator: float) -> float:
    return 0.0 if denominator == 0 else numerator / denominator


def _resolve_session_assets(session_name: str) -> tuple[GraphStore, List[Dict[str, Any]]]:
    sessions, current_session, error = load_sessions()
    if sessions is None:
        raise RuntimeError(error or "Unable to load sessions.json")

    resolved_name = session_name or current_session
    if not resolved_name or resolved_name not in sessions:
        raise KeyError(f"Session '{resolved_name}' was not found.")

    session = sessions[resolved_name]
    graph_info = session.get("graph_index_info") or {}
    chunk_result = session.get("chunk_result") or {}
    graph_path = Path(graph_info.get("graph_path") or "")
    chunks_path = Path(chunk_result.get("chunks_path") or "")
    if not graph_path.exists():
        raise FileNotFoundError(f"Missing graph index: {graph_path}")
    if not chunks_path.exists():
        raise FileNotFoundError(f"Missing chunks file: {chunks_path}")

    return GraphStore.load(graph_path), load_chunks_from_file(chunks_path)


def _groundedness_rate(graph_store: GraphStore, chunk_map: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    total = 0
    grounded = 0
    for item in list(graph_store.relations) + list(graph_store.attributes) + list(graph_store.events):
        total += 1
        chunk_text = (chunk_map.get(str(item.get("chunk_id") or "")) or {}).get("text") or ""
        evidence = item.get("evidence") or ((item.get("evidence_items") or [""])[:1][0])
        if evidence and evidence in chunk_text:
            grounded += 1
    return {
        "grounded_fact_count": grounded,
        "grounded_fact_total": total,
        "graph_groundedness_rate": round(_safe_div(grounded, total), 4),
    }


def _chunk_preview(
    graph_store: GraphStore,
    chunk_map: Dict[str, Dict[str, Any]],
    *,
    limit: int,
) -> List[Dict[str, Any]]:
    entities_by_chunk: Dict[str, List[Dict[str, Any]]] = {}
    for entity in graph_store.entities:
        for chunk_id in entity.get("chunk_ids") or []:
            entities_by_chunk.setdefault(str(chunk_id), []).append(
                {
                    "name": entity.get("name"),
                    "type": entity.get("type"),
                    "confidence": entity.get("confidence"),
                    "evidence_spans": entity.get("evidence_spans") or [],
                    "sources": entity.get("sources") or [],
                }
            )

    relations_by_chunk: Dict[str, List[Dict[str, Any]]] = {}
    for relation in graph_store.relations:
        chunk_id = str(relation.get("chunk_id") or "")
        relations_by_chunk.setdefault(chunk_id, []).append(
            {
                "head": relation.get("head"),
                "relation": relation.get("relation"),
                "relation_raw": relation.get("relation_raw"),
                "tail": relation.get("tail"),
                "confidence": relation.get("confidence"),
                "verification_status": relation.get("verification_status"),
                "evidence": relation.get("evidence"),
                "sources": relation.get("sources") or [],
            }
        )

    attributes_by_chunk: Dict[str, List[Dict[str, Any]]] = {}
    for attribute in graph_store.attributes:
        chunk_id = str(attribute.get("chunk_id") or "")
        attributes_by_chunk.setdefault(chunk_id, []).append(
            {
                "entity": attribute.get("entity"),
                "attribute": attribute.get("attribute"),
                "value": attribute.get("value"),
                "confidence": attribute.get("confidence"),
                "verification_status": attribute.get("verification_status"),
                "evidence": attribute.get("evidence"),
                "sources": attribute.get("sources") or [],
            }
        )

    events_by_chunk: Dict[str, List[Dict[str, Any]]] = {}
    for event in graph_store.events:
        chunk_id = str(event.get("chunk_id") or "")
        events_by_chunk.setdefault(chunk_id, []).append(
            {
                "event_name": event.get("event_name"),
                "participants": event.get("participants") or [],
                "time": event.get("time"),
                "location": event.get("location"),
                "confidence": event.get("confidence"),
                "verification_status": event.get("verification_status"),
                "evidence": event.get("evidence"),
                "sources": event.get("sources") or [],
            }
        )

    ranked_chunk_ids = sorted(
        chunk_map.keys(),
        key=lambda chunk_id: (
            -(
                len(entities_by_chunk.get(chunk_id) or [])
                + len(relations_by_chunk.get(chunk_id) or [])
                + len(attributes_by_chunk.get(chunk_id) or [])
                + len(events_by_chunk.get(chunk_id) or [])
            ),
            chunk_id,
        ),
    )

    previews: List[Dict[str, Any]] = []
    for chunk_id in ranked_chunk_ids:
        entity_items = entities_by_chunk.get(chunk_id) or []
        relation_items = relations_by_chunk.get(chunk_id) or []
        attribute_items = attributes_by_chunk.get(chunk_id) or []
        event_items = events_by_chunk.get(chunk_id) or []
        if not any([entity_items, relation_items, attribute_items, event_items]):
            continue
        chunk = chunk_map.get(chunk_id) or {}
        previews.append(
            {
                "chunk_id": chunk_id,
                "file_name": chunk.get("file_name"),
                "chunk_index": chunk.get("chunk_index"),
                "text": chunk.get("text") or "",
                "entities": entity_items,
                "relations": relation_items,
                "attributes": attribute_items,
                "events": event_items,
            }
        )
        if len(previews) >= limit:
            break
    return previews


def evaluate_graph_extraction(
    *,
    session_name: str,
    output_dir: Path,
    preview_limit: int = 40,
) -> Dict[str, Any]:
    graph_store, chunks = _resolve_session_assets(session_name)
    chunk_map = {str(chunk.get("chunk_id") or ""): chunk for chunk in chunks if chunk.get("chunk_id")}
    extraction_meta = graph_store.extraction_meta or {}
    groundedness = _groundedness_rate(graph_store, chunk_map)
    source_distribution = extraction_meta.get("source_distribution") or {}
    metrics = {
        "build_mode": graph_store.build_config.get("build_mode"),
        "extractor": graph_store.build_config.get("extractor"),
        "fallback_triggered": extraction_meta.get("fallback_triggered"),
        "graph_groundedness_rate": extraction_meta.get("graph_groundedness_rate", groundedness["graph_groundedness_rate"]),
        "avg_entities_per_chunk": extraction_meta.get("avg_entities_per_chunk", 0.0),
        "avg_relations_per_chunk": extraction_meta.get("avg_relations_per_chunk", 0.0),
        "llm_success_chunk_ratio": extraction_meta.get("llm_success_chunk_ratio", 0.0),
        "source_distribution": source_distribution,
        "grounded_fact_count": groundedness["grounded_fact_count"],
        "grounded_fact_total": groundedness["grounded_fact_total"],
        "total_entities": len(graph_store.entities),
        "total_relations": len(graph_store.relations),
        "total_attributes": len(graph_store.attributes),
        "total_events": len(graph_store.events),
    }
    preview = _chunk_preview(graph_store, chunk_map, limit=preview_limit)
    payload = {
        "session_name": session_name,
        "metrics": metrics,
        "build_config": graph_store.build_config,
        "extraction_meta": extraction_meta,
        "verifier_meta": graph_store.verifier_meta,
        "chunk_preview": preview,
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    _save_json(output_dir / "graph_eval_report.json", payload)
    _save_json(output_dir / "chunk_extraction_preview.json", preview)
    (output_dir / "graph_eval_report.md").write_text(
        "\n".join(
            [
                f"# Graph Extraction Evaluation - {session_name}",
                "",
                f"- Build mode: `{metrics['build_mode']}`",
                f"- Extractor: `{metrics['extractor']}`",
                f"- Fallback triggered: `{metrics['fallback_triggered']}`",
                f"- Graph groundedness rate: `{metrics['graph_groundedness_rate']}`",
                f"- Avg entities per chunk: `{metrics['avg_entities_per_chunk']}`",
                f"- Avg relations per chunk: `{metrics['avg_relations_per_chunk']}`",
                f"- LLM success chunk ratio: `{metrics['llm_success_chunk_ratio']}`",
                f"- Source distribution: `{json.dumps(metrics['source_distribution'], ensure_ascii=False)}`",
                f"- Grounded facts: `{metrics['grounded_fact_count']} / {metrics['grounded_fact_total']}`",
                "",
                "## Preview Export",
                "",
                f"- Chunk preview file: `{(output_dir / 'chunk_extraction_preview.json').name}`",
                f"- Previewed chunks: `{len(preview)}`",
            ]
        ),
        encoding="utf-8",
    )
    return payload


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate graph extraction quality and export chunk-level previews.")
    parser.add_argument("--session", default="", help="Session name from data/sessions/sessions.json")
    parser.add_argument("--output-dir", default="eval_outputs_graph_extraction", help="Directory for graph eval outputs")
    parser.add_argument("--preview-limit", type=int, default=40, help="Maximum number of chunk previews to export")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    sessions, current_session, error = load_sessions()
    if sessions is None:
        raise RuntimeError(error or "Unable to load sessions.json")
    session_name = args.session or current_session
    if not session_name:
        raise RuntimeError("No session is available for graph evaluation.")

    payload = evaluate_graph_extraction(
        session_name=session_name,
        output_dir=Path(args.output_dir),
        preview_limit=int(args.preview_limit),
    )
    metrics = payload["metrics"]
    print("=== GRAPH EXTRACTION EVAL ===")
    print(f"session={session_name}")
    print(f"build_mode={metrics['build_mode']}")
    print(f"fallback_triggered={metrics['fallback_triggered']}")
    print(f"graph_groundedness_rate={metrics['graph_groundedness_rate']}")
    print(f"avg_entities_per_chunk={metrics['avg_entities_per_chunk']}")
    print(f"avg_relations_per_chunk={metrics['avg_relations_per_chunk']}")
    print(f"llm_success_chunk_ratio={metrics['llm_success_chunk_ratio']}")
    print(f"source_distribution={metrics['source_distribution']}")
    print(f"preview_chunks={len(payload['chunk_preview'])}")


if __name__ == "__main__":
    main()
