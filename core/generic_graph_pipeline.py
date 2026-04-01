from __future__ import annotations

from typing import Any, Dict, List, Sequence

from .candidate_proposal import propose_chunk_candidates
from .entity_extraction import infer_entity_type, normalize_aliases, normalize_entity_name, quality_gate_entity


def build_candidate_results(
    chunks: Sequence[Dict[str, Any]],
    *,
    max_candidates: int = 24,
) -> List[Dict[str, Any]]:
    return [
        propose_chunk_candidates((chunk.get("text") or ""), chunk=chunk, max_candidates=max_candidates)
        for chunk in chunks
    ]


def build_generic_weak_extractions(
    chunks: Sequence[Dict[str, Any]],
    candidate_results: Sequence[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """
    Build a lightweight, structure-driven fallback graph.

    This path is intentionally degraded and should only be used when the
    generalized LLM extraction path is unavailable or fails quality thresholds.
    """

    results: List[Dict[str, Any]] = []
    for chunk, candidate_result in zip(chunks, candidate_results):
        results.append(_build_one_weak_extraction(chunk, candidate_result))
    return results


def _build_one_weak_extraction(chunk: Dict[str, Any], candidate_result: Dict[str, Any]) -> Dict[str, Any]:
    chunk_id = chunk.get("chunk_id")
    source_doc = chunk.get("file_name")
    chunk_style = candidate_result.get("chunk_style") or "narrative"
    heading = normalize_entity_name(candidate_result.get("heading") or "")
    structure_hints = list(candidate_result.get("structure_hints") or [])
    kv_pairs = list(candidate_result.get("kv_pairs") or [])
    time_spans = list(candidate_result.get("time_spans") or [])
    numeric_spans = list(candidate_result.get("numeric_spans") or [])
    candidates = list(candidate_result.get("candidates") or [])

    entities: List[Dict[str, Any]] = []
    relations: List[Dict[str, Any]] = []
    attributes: List[Dict[str, Any]] = []
    events: List[Dict[str, Any]] = []
    seen_entities = set()

    def add_entity(name: str, evidence_span: str, confidence: float) -> None:
        canonical = normalize_entity_name(name)
        if not quality_gate_entity(canonical):
            return
        lowered = canonical.lower()
        if lowered in seen_entities:
            return
        seen_entities.add(lowered)
        entity_type = infer_entity_type(canonical)
        entities.append(
            {
                "mention": canonical,
                "canonical_name": canonical,
                "name": canonical,
                "type": entity_type,
                "description": None,
                "aliases": normalize_aliases(canonical, entity_type),
                "confidence": confidence,
                "evidence_span": (evidence_span or canonical)[:240],
                "chunk_id": chunk_id,
                "source_doc": source_doc,
                "source": "generic_fallback",
            }
        )

    if heading:
        add_entity(heading, heading, 0.54)

    for pair in kv_pairs[:10]:
        add_entity(pair.get("key") or "", pair.get("evidence_span") or "", 0.5)
        add_entity(pair.get("value") or "", pair.get("evidence_span") or "", 0.48)

        key = normalize_entity_name(pair.get("key") or "")
        value = normalize_entity_name(pair.get("value") or "")
        if not quality_gate_entity(key) or not value:
            continue

        value_type = infer_entity_type(value)
        relation_name = "has_attribute"
        if value_type == "time":
            relation_name = "has_time"
        elif value_type == "number":
            relation_name = "has_quantity"
        elif value_type in {"location", "organization"}:
            relation_name = "belongs_to"

        relations.append(
            {
                "subject": heading or key,
                "subject_type": infer_entity_type(heading or key),
                "relation_raw": relation_name,
                "relation": relation_name,
                "object": value,
                "object_type": value_type,
                "confidence": 0.48 if heading else 0.46,
                "evidence_span": pair.get("evidence_span") or f"{key}: {value}",
                "chunk_id": chunk_id,
                "source_doc": source_doc,
                "source": "generic_fallback",
                "is_cross_sentence": False,
            }
        )
        attributes.append(
            {
                "entity": key,
                "attribute": relation_name,
                "value": value,
                "confidence": 0.45,
                "evidence_span": pair.get("evidence_span") or f"{key}: {value}",
                "chunk_id": chunk_id,
                "source_doc": source_doc,
                "source": "generic_fallback",
            }
        )

    for item in candidates[:8]:
        if item.get("source") not in {"list_item", "heading"}:
            continue
        name = normalize_entity_name(item.get("text") or "")
        add_entity(name, item.get("evidence_span") or name, 0.42)
        if heading and quality_gate_entity(name) and name != heading:
            relations.append(
                {
                    "subject": heading,
                    "subject_type": infer_entity_type(heading),
                    "relation_raw": "mentions",
                    "relation": "mentions",
                    "object": name,
                    "object_type": infer_entity_type(name),
                    "confidence": 0.43,
                    "evidence_span": item.get("evidence_span") or name,
                    "chunk_id": chunk_id,
                    "source_doc": source_doc,
                    "source": "generic_fallback",
                    "is_cross_sentence": False,
                }
            )

    for span in time_spans[:4]:
        add_entity(span.get("text") or "", span.get("evidence_span") or "", 0.4)
        if heading and span.get("text"):
            relations.append(
                {
                    "subject": heading,
                    "subject_type": infer_entity_type(heading),
                    "relation_raw": "has_time",
                    "relation": "has_time",
                    "object": normalize_entity_name(span.get("text") or ""),
                    "object_type": "time",
                    "confidence": 0.44,
                    "evidence_span": span.get("evidence_span") or "",
                    "chunk_id": chunk_id,
                    "source_doc": source_doc,
                    "source": "generic_fallback",
                    "is_cross_sentence": False,
                }
            )

    for span in numeric_spans[:4]:
        add_entity(span.get("text") or "", span.get("evidence_span") or "", 0.38)
        if heading and span.get("text"):
            relations.append(
                {
                    "subject": heading,
                    "subject_type": infer_entity_type(heading),
                    "relation_raw": "has_quantity",
                    "relation": "has_quantity",
                    "object": normalize_entity_name(span.get("text") or ""),
                    "object_type": "number",
                    "confidence": 0.44,
                    "evidence_span": span.get("evidence_span") or "",
                    "chunk_id": chunk_id,
                    "source_doc": source_doc,
                    "source": "generic_fallback",
                    "is_cross_sentence": False,
                }
            )

    if chunk_style in {"process", "list", "faq"} and heading:
        participants = [
            normalize_entity_name(item.get("text") or "")
            for item in candidates
            if item.get("source") in {"list_item", "kv_value"}
        ]
        events.append(
            {
                "event_name": heading,
                "participants": [item for item in participants if quality_gate_entity(item)][:4],
                "time": normalize_entity_name(time_spans[0].get("text") or "") if time_spans else None,
                "location": None,
                "evidence_span": ((chunk.get("text") or "").strip())[:240],
                "confidence": 0.42,
                "chunk_id": chunk_id,
                "source_doc": source_doc,
                "source": "generic_fallback",
            }
        )

    relations = _dedupe_relations(relations)
    attributes = _dedupe_attributes(attributes)
    grounded_item_count = len(entities) + len(relations) + len(attributes) + len(events)

    return {
        "chunk_id": chunk_id,
        "source_doc": source_doc,
        "entities": entities,
        "relations": relations,
        "attributes": attributes,
        "events": events,
        "abstentions": [],
        "meta": {
            "status": "ok" if grounded_item_count > 0 else "empty",
            "extraction_status": "ok" if grounded_item_count > 0 else "empty",
            "chunk_style": chunk_style,
            "structure_hints": structure_hints,
            "grounded_item_count": grounded_item_count,
            "abstention_count": 0,
            "valid_entity_count": len(entities),
            "valid_relation_count": len(relations),
            "valid_attribute_count": len(attributes),
            "valid_event_count": len(events),
            "strategy": "degraded_generic_weak_graph",
            "source": "generic_fallback",
        },
    }


def _dedupe_relations(relations: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    seen = set()
    unique: List[Dict[str, Any]] = []
    for relation in relations:
        key = (
            relation.get("subject"),
            relation.get("relation"),
            relation.get("object"),
            relation.get("chunk_id"),
        )
        if key in seen:
            continue
        seen.add(key)
        unique.append(relation)
    return unique


def _dedupe_attributes(attributes: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    seen = set()
    unique: List[Dict[str, Any]] = []
    for attribute in attributes:
        key = (
            attribute.get("entity"),
            attribute.get("attribute"),
            attribute.get("value"),
            attribute.get("chunk_id"),
        )
        if key in seen:
            continue
        seen.add(key)
        unique.append(attribute)
    return unique
