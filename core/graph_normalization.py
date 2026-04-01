from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import dataclass
from difflib import SequenceMatcher
from typing import Any, Dict, Iterable, List, Sequence

from .entity_extraction import infer_entity_type, normalize_aliases, normalize_entity_name, quality_gate_entity


@dataclass
class GraphNormalizationConfig:
    min_entity_confidence: float = 0.38
    min_relation_confidence: float = 0.42
    min_event_confidence: float = 0.4
    enable_fuzzy_entity_merge: bool = True
    fuzzy_merge_threshold: float = 0.92
    domain_adapter: str = "none"
    extraction_strategy: str = "generic_llm_primary"
    build_mode: str = "generic_llm_primary"


TYPE_MAPPING = {
    "person": "person",
    "organization": "organization",
    "location": "location",
    "time": "time",
    "date": "time",
    "number": "number",
    "quantity": "number",
    "role": "role",
    "position": "role",
    "document_section": "document_section",
    "concept": "concept",
    "artifact": "artifact",
    "event": "event",
    "policy": "policy",
    "task": "task",
    "metric": "metric",
    "method": "method",
    "dataset": "dataset",
    "product": "product",
    "other": "other",
}

CANONICAL_RELATIONS = {
    "related_to",
    "part_of",
    "belongs_to",
    "located_in",
    "has_time",
    "has_quantity",
    "requires",
    "offers",
    "uses",
    "produces",
    "causes",
    "supports",
    "compares_with",
    "mentions",
    "has_attribute",
    "participates_in",
    "occurs_before",
    "occurs_after",
}

RELATION_HINTS = {
    "part_of": ("part of", "section of", "component of", "subset of", "组成", "部分"),
    "belongs_to": ("belongs to", "member of", "owned by", "归属", "隶属"),
    "located_in": ("located in", "in", "at", "based in", "位于", "地点"),
    "has_time": ("time", "date", "deadline", "schedule", "期间", "时间", "日期"),
    "has_quantity": ("count", "quantity", "number", "amount", "规模", "数量", "总数"),
    "requires": ("require", "need", "must", "dependency", "要求", "需要", "依赖"),
    "offers": ("offer", "provide", "include", "supply", "提供", "包含"),
    "uses": ("use", "adopt", "based on", "invoke", "使用", "采用", "基于"),
    "produces": ("produce", "generate", "output", "create", "生成", "产出", "输出"),
    "causes": ("cause", "lead to", "result in", "trigger", "导致", "引发"),
    "supports": ("support", "enable", "help", "facilitate", "支持", "帮助"),
    "compares_with": ("compare", "versus", "vs", "contrast", "对比", "比较"),
    "mentions": ("mention", "include", "reference", "cite", "提到", "引用"),
    "has_attribute": ("attribute", "property", "field", "value", "属性", "字段"),
    "participates_in": ("participate", "join", "attend", "take part", "参与", "参加"),
    "occurs_before": ("before", "earlier than", "prior to", "precede", "之前", "早于"),
    "occurs_after": ("after", "later than", "following", "succeed", "之后", "晚于"),
}


def normalize_entity_type(value: str | None, fallback_name: str = "") -> str:
    raw = normalize_entity_name(value or "").lower()
    if raw in TYPE_MAPPING:
        return TYPE_MAPPING[raw]
    return TYPE_MAPPING.get(infer_entity_type(fallback_name), "other")


def normalize_relation_name(value: str | None) -> str:
    raw = normalize_entity_name(value or "")
    if not raw:
        return "related_to"
    lowered = raw.lower().replace("-", "_").replace(" ", "_")
    lowered = re.sub(r"_+", "_", lowered)
    if lowered in CANONICAL_RELATIONS:
        return lowered

    raw_lower = raw.lower()
    for canonical, hints in RELATION_HINTS.items():
        if any(hint in raw_lower for hint in hints):
            return canonical

    if any(token in raw_lower for token in ("time", "date", "deadline", "schedule", "时间", "日期")):
        return "has_time"
    if any(token in raw_lower for token in ("count", "quantity", "number", "amount", "数量", "总数", "规模")):
        return "has_quantity"
    if any(token in raw_lower for token in ("before", "earlier", "prior", "之前", "早于")):
        return "occurs_before"
    if any(token in raw_lower for token in ("after", "later", "following", "之后", "晚于")):
        return "occurs_after"
    if any(token in raw_lower for token in ("use", "adopt", "invoke", "使用", "采用", "基于")):
        return "uses"
    if any(token in raw_lower for token in ("support", "enable", "help", "支持", "帮助")):
        return "supports"
    if any(token in raw_lower for token in ("offer", "provide", "include", "提供", "包含")):
        return "offers"
    if any(token in raw_lower for token in ("require", "need", "dependency", "要求", "需要", "依赖")):
        return "requires"
    if any(token in raw_lower for token in ("belong", "member of", "owned by", "归属", "隶属")):
        return "belongs_to"
    if any(token in raw_lower for token in ("part", "component", "section", "组成", "部分")):
        return "part_of"
    return "related_to"


def merge_graph_extractions(
    *,
    session_name: str,
    chunks: Sequence[Dict[str, Any]],
    primary_results: Sequence[Dict[str, Any]],
    support_results: Sequence[Dict[str, Any]] | None = None,
    adapter_results: Sequence[Dict[str, Any]] | None = None,
    config: GraphNormalizationConfig | None = None,
) -> Dict[str, Any]:
    cfg = config or GraphNormalizationConfig()
    chunk_map = {str(chunk.get("chunk_id") or ""): chunk for chunk in chunks if chunk.get("chunk_id")}
    entity_registry: Dict[str, Dict[str, Any]] = {}
    relation_registry: Dict[tuple[str, str, str, str], Dict[str, Any]] = {}
    attribute_registry: Dict[tuple[str, str, str, str], Dict[str, Any]] = {}
    event_registry: Dict[tuple[str, str], Dict[str, Any]] = {}
    chunk_entity_names: Dict[str, set[str]] = defaultdict(set)

    extraction_meta: Dict[str, Any] = {
        "extraction_strategy": cfg.extraction_strategy,
        "build_mode": cfg.build_mode,
        "domain_adapter": cfg.domain_adapter,
        "fallback_triggered": cfg.build_mode == "degraded_generic_weak_fallback",
        "primary_chunks": len(primary_results),
        "support_chunks": len(support_results or []),
        "adapter_chunks": len(adapter_results or []),
        "primary_entities": 0,
        "support_entities": 0,
        "adapter_entities": 0,
        "primary_relations": 0,
        "support_relations": 0,
        "adapter_relations": 0,
        "primary_attributes": 0,
        "support_attributes": 0,
        "adapter_attributes": 0,
        "primary_events": 0,
        "support_events": 0,
        "adapter_events": 0,
        "primary_grounded_items": 0,
        "support_grounded_items": 0,
        "adapter_grounded_items": 0,
        "primary_successful_chunks": 0,
        "support_successful_chunks": 0,
        "adapter_successful_chunks": 0,
        "llm_errors": [],
    }

    for label, results in (
        ("primary", primary_results),
        ("support", support_results or []),
        ("adapter", adapter_results or []),
    ):
        for result in results:
            _ingest_one_result(
                result=result,
                label=label,
                cfg=cfg,
                entity_registry=entity_registry,
                relation_registry=relation_registry,
                attribute_registry=attribute_registry,
                event_registry=event_registry,
                chunk_entity_names=chunk_entity_names,
                extraction_meta=extraction_meta,
            )

    ordered_entity_keys = sorted(entity_registry.keys())
    name_to_id: Dict[str, str] = {}
    entities: List[Dict[str, Any]] = []
    for idx, key in enumerate(ordered_entity_keys, start=1):
        record = entity_registry[key]
        entity_id = f"entity_{idx:04d}"
        name_to_id[key] = entity_id
        entities.append(
            {
                "entity_id": entity_id,
                "name": record["name"],
                "type": record["type"],
                "description": record.get("description"),
                "aliases": sorted(alias for alias in record["aliases"] if alias),
                "chunk_ids": sorted(chunk_id for chunk_id in record["chunk_ids"] if chunk_id in chunk_map),
                "source_docs": sorted(record["source_docs"]),
                "confidence": round(_average(record["confidence_scores"], default=0.0), 4),
                "sources": sorted(record["sources"]),
                "source_counts": dict(record["source_counts"]),
                "evidence_spans": list(dict.fromkeys(record["evidence_spans"]))[:6],
            }
        )

    chunk_entity_map: Dict[str, List[str]] = {}
    for chunk_id, names in chunk_entity_names.items():
        entity_ids = sorted({name_to_id[name] for name in names if name in name_to_id})
        if entity_ids:
            chunk_entity_map[chunk_id] = entity_ids

    entity_to_chunks: Dict[str, List[str]] = {
        entity["entity_id"]: sorted(entity.get("chunk_ids") or [])
        for entity in entities
    }

    relations: List[Dict[str, Any]] = []
    relation_schema_stats: Dict[str, int] = defaultdict(int)
    adjacency: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    relation_index = 1
    for relation in sorted(
        relation_registry.values(),
        key=lambda item: (item["head"], item["relation"], item["tail"], item.get("chunk_id") or ""),
    ):
        head_id = name_to_id.get(relation["head"])
        tail_id = name_to_id.get(relation["tail"])
        if not head_id or not tail_id:
            continue
        relation_record = {
            "relation_id": f"relation_{relation_index:05d}",
            "head": relation["head"],
            "head_id": head_id,
            "relation": relation["relation"],
            "relation_raw": relation.get("relation_raw") or relation["relation"],
            "tail": relation["tail"],
            "tail_id": tail_id,
            "chunk_id": relation.get("chunk_id"),
            "source_doc": relation.get("source_doc"),
            "evidence": (relation.get("evidence_items") or [""])[:1][0],
            "evidence_items": list(dict.fromkeys(relation.get("evidence_items") or []))[:4],
            "confidence": round(max(relation.get("confidence_scores") or [0.0]), 4),
            "confidence_mean": round(_average(relation.get("confidence_scores") or [], default=0.0), 4),
            "sources": sorted(relation.get("sources") or []),
            "source_counts": dict(relation.get("source_counts") or {}),
            "verification_status": "pending",
            "verification_confidence": None,
            "verification_reason": None,
        }
        relation_index += 1
        relations.append(relation_record)
        relation_schema_stats[relation_record["relation"]] += 1
        adjacency[head_id].append(
            {
                "relation": relation_record["relation"],
                "relation_raw": relation_record["relation_raw"],
                "target": tail_id,
                "target_name": relation_record["tail"],
                "chunk_id": relation_record.get("chunk_id"),
                "source_doc": relation_record.get("source_doc"),
                "evidence": relation_record.get("evidence"),
                "confidence": relation_record.get("confidence"),
                "sources": relation_record.get("sources"),
                "verification_status": relation_record.get("verification_status"),
                "verification_confidence": relation_record.get("verification_confidence"),
            }
        )

    attributes: List[Dict[str, Any]] = []
    for attribute in sorted(
        attribute_registry.values(),
        key=lambda item: (item["entity"], item["attribute"], item["value"], item.get("chunk_id") or ""),
    ):
        attributes.append(
            {
                "entity": attribute["entity"],
                "attribute": attribute["attribute"],
                "attribute_raw": attribute.get("attribute_raw"),
                "value": attribute["value"],
                "chunk_id": attribute.get("chunk_id"),
                "source_doc": attribute.get("source_doc"),
                "evidence": (attribute.get("evidence_items") or [""])[:1][0],
                "evidence_items": list(dict.fromkeys(attribute.get("evidence_items") or []))[:4],
                "confidence": round(max(attribute.get("confidence_scores") or [0.0]), 4),
                "sources": sorted(attribute.get("sources") or []),
                "source_counts": dict(attribute.get("source_counts") or {}),
                "verification_status": "pending",
                "verification_confidence": None,
                "verification_reason": None,
            }
        )

    events: List[Dict[str, Any]] = []
    for event in sorted(event_registry.values(), key=lambda item: (item["event_name"], item.get("chunk_id") or "")):
        events.append(
            {
                "event_name": event["event_name"],
                "participants": sorted(event.get("participants") or []),
                "time": event.get("time"),
                "location": event.get("location"),
                "chunk_id": event.get("chunk_id"),
                "source_doc": event.get("source_doc"),
                "evidence": (event.get("evidence_items") or [""])[:1][0],
                "evidence_items": list(dict.fromkeys(event.get("evidence_items") or []))[:4],
                "confidence": round(max(event.get("confidence_scores") or [0.0]), 4),
                "sources": sorted(event.get("sources") or []),
                "source_counts": dict(event.get("source_counts") or {}),
                "verification_status": "pending",
                "verification_confidence": None,
                "verification_reason": None,
            }
        )

    alias_map: Dict[str, List[str]] = defaultdict(list)
    for entity in entities:
        for alias in set(entity.get("aliases") or []) | {entity.get("name") or ""}:
            alias_name = normalize_entity_name(alias)
            if alias_name:
                alias_map[alias_name].append(entity["entity_id"])

    grounded_metrics = _graph_groundedness_metrics(relations, attributes, events, chunk_map)
    extraction_meta["avg_entities_per_chunk"] = round(_safe_div(len(entities), max(1, len(chunks))), 4)
    extraction_meta["avg_relations_per_chunk"] = round(_safe_div(len(relations), max(1, len(chunks))), 4)
    extraction_meta["avg_attributes_per_chunk"] = round(_safe_div(len(attributes), max(1, len(chunks))), 4)
    extraction_meta["avg_events_per_chunk"] = round(_safe_div(len(events), max(1, len(chunks))), 4)
    extraction_meta["entity_source_breakdown"] = _source_breakdown(entities)
    extraction_meta["relation_source_breakdown"] = _source_breakdown(relations)
    extraction_meta["attribute_source_breakdown"] = _source_breakdown(attributes)
    extraction_meta["event_source_breakdown"] = _source_breakdown(events)
    extraction_meta["source_distribution"] = _combined_source_distribution(entities, relations, attributes, events)
    extraction_meta["noisy_entity_examples"] = _collect_noisy_entity_examples(entities)
    extraction_meta.update(grounded_metrics)

    return {
        "session_name": session_name,
        "version": "generic_generalized_graph_v2",
        "build_config": {
            "extractor": cfg.extraction_strategy,
            "build_mode": cfg.build_mode,
            "domain_adapter": cfg.domain_adapter,
            "total_chunks": len(chunks),
        },
        "stats": {
            "total_chunks": len(chunks),
            "total_entities": len(entities),
            "total_relations": len(relations),
            "total_attributes": len(attributes),
            "total_events": len(events),
            "total_communities": 0,
        },
        "entities": entities,
        "relations": relations,
        "attributes": attributes,
        "events": events,
        "chunk_entity_map": chunk_entity_map,
        "entity_to_chunks": entity_to_chunks,
        "adjacency": dict(adjacency),
        "entity_alias_map": dict(alias_map),
        "relation_schema_stats": dict(relation_schema_stats),
        "communities": [],
        "community_membership": {},
        "community_to_chunks": {},
        "chunk_to_communities": {},
        "community_summaries": {},
        "extraction_meta": extraction_meta,
        "verifier_meta": {
            "enabled": False,
            "accepted_relations": len(relations),
            "rejected_relations": 0,
            "accepted_attributes": len(attributes),
            "rejected_attributes": 0,
            "accepted_events": len(events),
            "rejected_events": 0,
        },
    }


def _ingest_one_result(
    *,
    result: Dict[str, Any],
    label: str,
    cfg: GraphNormalizationConfig,
    entity_registry: Dict[str, Dict[str, Any]],
    relation_registry: Dict[tuple[str, str, str, str], Dict[str, Any]],
    attribute_registry: Dict[tuple[str, str, str, str], Dict[str, Any]],
    event_registry: Dict[tuple[str, str], Dict[str, Any]],
    chunk_entity_names: Dict[str, set[str]],
    extraction_meta: Dict[str, Any],
) -> None:
    chunk_id = str(result.get("chunk_id") or "")
    source_doc = result.get("source_doc")
    meta = result.get("meta") or {}
    extraction_meta[f"{label}_grounded_items"] += int(meta.get("grounded_item_count") or 0)
    if meta.get("extraction_status") == "ok":
        extraction_meta[f"{label}_successful_chunks"] += 1
    if meta.get("error"):
        extraction_meta["llm_errors"].append({"chunk_id": chunk_id, "error": meta.get("error")})

    for entity in result.get("entities") or []:
        extraction_meta[f"{label}_entities"] += 1
        confidence = float(entity.get("confidence") or 0.0)
        if confidence < cfg.min_entity_confidence:
            continue
        name = entity.get("canonical_name") or entity.get("name") or entity.get("mention") or ""
        canonical_key = _resolve_entity_key(name, entity_registry, cfg)
        if not canonical_key:
            continue
        _ensure_entity(
            registry=entity_registry,
            key=canonical_key,
            name=name,
            entity_type=entity.get("type"),
            description=entity.get("description"),
            aliases=entity.get("aliases") or [],
            chunk_id=chunk_id,
            source_doc=source_doc,
            confidence=confidence,
            source=entity.get("source") or label,
            evidence_span=entity.get("evidence_span"),
        )
        chunk_entity_names[chunk_id].add(canonical_key)

    for relation in result.get("relations") or []:
        extraction_meta[f"{label}_relations"] += 1
        confidence = float(relation.get("confidence") or 0.0)
        if confidence < cfg.min_relation_confidence:
            continue
        head_name = relation.get("subject") or relation.get("head") or ""
        tail_name = relation.get("object") or relation.get("tail") or ""
        head_key = _resolve_entity_key(head_name, entity_registry, cfg)
        tail_key = _resolve_entity_key(tail_name, entity_registry, cfg)
        if not head_key or not tail_key:
            continue
        _ensure_entity(
            registry=entity_registry,
            key=head_key,
            name=head_name,
            entity_type=relation.get("subject_type") or relation.get("head_type"),
            description=None,
            aliases=[],
            chunk_id=chunk_id,
            source_doc=source_doc or relation.get("source_doc"),
            confidence=confidence,
            source=relation.get("source") or label,
            evidence_span=relation.get("evidence_span") or relation.get("evidence"),
        )
        _ensure_entity(
            registry=entity_registry,
            key=tail_key,
            name=tail_name,
            entity_type=relation.get("object_type") or relation.get("tail_type"),
            description=None,
            aliases=[],
            chunk_id=chunk_id,
            source_doc=source_doc or relation.get("source_doc"),
            confidence=confidence,
            source=relation.get("source") or label,
            evidence_span=relation.get("evidence_span") or relation.get("evidence"),
        )
        chunk_entity_names[chunk_id].add(head_key)
        chunk_entity_names[chunk_id].add(tail_key)
        _register_relation(
            relation_registry,
            head=head_name,
            head_type=relation.get("subject_type") or relation.get("head_type"),
            relation=relation.get("relation"),
            relation_raw=relation.get("relation_raw") or relation.get("relation"),
            tail=tail_name,
            tail_type=relation.get("object_type") or relation.get("tail_type"),
            chunk_id=chunk_id,
            source_doc=source_doc or relation.get("source_doc"),
            evidence=relation.get("evidence_span") or relation.get("evidence"),
            confidence=confidence,
            source=relation.get("source") or label,
            cfg=cfg,
        )

    for attribute in result.get("attributes") or []:
        extraction_meta[f"{label}_attributes"] += 1
        confidence = float(attribute.get("confidence") or 0.0)
        if confidence < cfg.min_relation_confidence:
            continue
        entity_name = attribute.get("entity") or ""
        entity_key = _resolve_entity_key(entity_name, entity_registry, cfg)
        if not entity_key:
            continue
        _ensure_entity(
            registry=entity_registry,
            key=entity_key,
            name=entity_name,
            entity_type=None,
            description=None,
            aliases=[],
            chunk_id=chunk_id,
            source_doc=source_doc or attribute.get("source_doc"),
            confidence=confidence,
            source=attribute.get("source") or label,
            evidence_span=attribute.get("evidence_span") or attribute.get("evidence"),
        )
        chunk_entity_names[chunk_id].add(entity_key)
        value_name = normalize_entity_name(attribute.get("value") or "")
        if quality_gate_entity(value_name):
            value_key = _resolve_entity_key(value_name, entity_registry, cfg)
            if value_key:
                _ensure_entity(
                    registry=entity_registry,
                    key=value_key,
                    name=value_name,
                    entity_type=None,
                    description=None,
                    aliases=[],
                    chunk_id=chunk_id,
                    source_doc=source_doc or attribute.get("source_doc"),
                    confidence=confidence,
                    source=attribute.get("source") or label,
                    evidence_span=attribute.get("evidence_span") or attribute.get("evidence"),
                )
                chunk_entity_names[chunk_id].add(value_key)
        _register_attribute(
            attribute_registry,
            entity=entity_name,
            attribute=attribute.get("attribute") or "has_attribute",
            value=attribute.get("value") or "",
            chunk_id=chunk_id,
            source_doc=source_doc or attribute.get("source_doc"),
            evidence=attribute.get("evidence_span") or attribute.get("evidence"),
            confidence=confidence,
            source=attribute.get("source") or label,
        )

    for event in result.get("events") or []:
        extraction_meta[f"{label}_events"] += 1
        confidence = float(event.get("confidence") or 0.0)
        if confidence < cfg.min_event_confidence:
            continue
        event_name = event.get("event_name") or ""
        event_key = _resolve_entity_key(event_name, entity_registry, cfg)
        if event_key:
            _ensure_entity(
                registry=entity_registry,
                key=event_key,
                name=event_name,
                entity_type="event",
                description=None,
                aliases=[],
                chunk_id=chunk_id,
                source_doc=source_doc or event.get("source_doc"),
                confidence=confidence,
                source=event.get("source") or label,
                evidence_span=event.get("evidence_span") or event.get("evidence"),
            )
            chunk_entity_names[chunk_id].add(event_key)
        for participant in event.get("participants") or []:
            participant_key = _resolve_entity_key(participant, entity_registry, cfg)
            if participant_key:
                _ensure_entity(
                    registry=entity_registry,
                    key=participant_key,
                    name=participant,
                    entity_type=None,
                    description=None,
                    aliases=[],
                    chunk_id=chunk_id,
                    source_doc=source_doc or event.get("source_doc"),
                    confidence=confidence,
                    source=event.get("source") or label,
                    evidence_span=event.get("evidence_span") or event.get("evidence"),
                )
                chunk_entity_names[chunk_id].add(participant_key)
        _register_event(
            event_registry,
            event_name=event_name,
            participants=event.get("participants") or [],
            time=event.get("time"),
            location=event.get("location"),
            chunk_id=chunk_id,
            source_doc=source_doc or event.get("source_doc"),
            evidence=event.get("evidence_span") or event.get("evidence"),
            confidence=confidence,
            source=event.get("source") or label,
        )


def _ensure_entity(
    *,
    registry: Dict[str, Dict[str, Any]],
    key: str,
    name: str,
    entity_type: str | None,
    description: str | None,
    aliases: Sequence[str] | None,
    chunk_id: str | None,
    source_doc: str | None,
    confidence: float,
    source: str,
    evidence_span: str | None,
) -> None:
    normalized_name = normalize_entity_name(name)
    normalized_type = normalize_entity_type(entity_type, normalized_name)
    entry = registry.setdefault(
        key,
        {
            "name": normalized_name,
            "type": normalized_type,
            "description": description,
            "aliases": set(normalize_aliases(normalized_name, normalized_type)),
            "chunk_ids": set(),
            "source_docs": set(),
            "confidence_scores": [],
            "sources": set(),
            "source_counts": defaultdict(int),
            "evidence_spans": [],
        },
    )
    if normalized_type != "other" and entry["type"] in {"other", "concept"}:
        entry["type"] = normalized_type
    if description and not entry.get("description"):
        entry["description"] = description
    if aliases:
        for alias in aliases:
            alias_name = normalize_entity_name(alias)
            if alias_name:
                entry["aliases"].add(alias_name)
    entry["aliases"].update(normalize_aliases(normalized_name, entry["type"]))
    if chunk_id:
        entry["chunk_ids"].add(str(chunk_id))
    if source_doc:
        entry["source_docs"].add(str(source_doc))
    if evidence_span:
        entry["evidence_spans"].append(str(evidence_span)[:240])
    entry["confidence_scores"].append(max(0.0, min(1.0, float(confidence))))
    entry["sources"].add(source)
    entry["source_counts"][source] += 1


def _register_relation(
    registry: Dict[tuple[str, str, str, str], Dict[str, Any]],
    *,
    head: str,
    head_type: str | None,
    relation: str | None,
    relation_raw: str | None,
    tail: str,
    tail_type: str | None,
    chunk_id: str | None,
    source_doc: str | None,
    evidence: str | None,
    confidence: float,
    source: str,
    cfg: GraphNormalizationConfig,
) -> None:
    head_name = normalize_entity_name(head)
    tail_name = normalize_entity_name(tail)
    if not quality_gate_entity(head_name) or not quality_gate_entity(tail_name) or head_name == tail_name:
        return
    relation_name = normalize_relation_name(relation or relation_raw)
    key = (head_name, relation_name, tail_name, str(chunk_id or ""))
    entry = registry.setdefault(
        key,
        {
            "head": head_name,
            "head_type": normalize_entity_type(head_type, head_name),
            "relation": relation_name,
            "relation_raw": relation_raw or relation_name,
            "tail": tail_name,
            "tail_type": normalize_entity_type(tail_type, tail_name),
            "chunk_id": chunk_id,
            "source_doc": source_doc,
            "evidence_items": [],
            "confidence_scores": [],
            "sources": set(),
            "source_counts": defaultdict(int),
        },
    )
    if evidence:
        entry["evidence_items"].append(str(evidence)[:280])
    entry["confidence_scores"].append(max(0.0, min(1.0, float(confidence))))
    entry["sources"].add(source)
    entry["source_counts"][source] += 1


def _register_attribute(
    registry: Dict[tuple[str, str, str, str], Dict[str, Any]],
    *,
    entity: str,
    attribute: str,
    value: str,
    chunk_id: str | None,
    source_doc: str | None,
    evidence: str | None,
    confidence: float,
    source: str,
) -> None:
    entity_name = normalize_entity_name(entity)
    value_name = normalize_entity_name(value)
    if not quality_gate_entity(entity_name) or not value_name:
        return
    attribute_name = normalize_relation_name(attribute or "has_attribute")
    key = (entity_name, attribute_name, value_name, str(chunk_id or ""))
    entry = registry.setdefault(
        key,
        {
            "entity": entity_name,
            "attribute": attribute_name,
            "attribute_raw": attribute,
            "value": value_name,
            "chunk_id": chunk_id,
            "source_doc": source_doc,
            "evidence_items": [],
            "confidence_scores": [],
            "sources": set(),
            "source_counts": defaultdict(int),
        },
    )
    if evidence:
        entry["evidence_items"].append(str(evidence)[:280])
    entry["confidence_scores"].append(max(0.0, min(1.0, float(confidence))))
    entry["sources"].add(source)
    entry["source_counts"][source] += 1


def _register_event(
    registry: Dict[tuple[str, str], Dict[str, Any]],
    *,
    event_name: str,
    participants: Sequence[str],
    time: str | None,
    location: str | None,
    chunk_id: str | None,
    source_doc: str | None,
    evidence: str | None,
    confidence: float,
    source: str,
) -> None:
    normalized_name = normalize_entity_name(event_name)
    if not quality_gate_entity(normalized_name):
        return
    key = (normalized_name, str(chunk_id or ""))
    entry = registry.setdefault(
        key,
        {
            "event_name": normalized_name,
            "participants": set(),
            "time": normalize_entity_name(time or "") or None,
            "location": normalize_entity_name(location or "") or None,
            "chunk_id": chunk_id,
            "source_doc": source_doc,
            "evidence_items": [],
            "confidence_scores": [],
            "sources": set(),
            "source_counts": defaultdict(int),
        },
    )
    for participant in participants:
        participant_name = normalize_entity_name(participant)
        if quality_gate_entity(participant_name):
            entry["participants"].add(participant_name)
    if evidence:
        entry["evidence_items"].append(str(evidence)[:280])
    entry["confidence_scores"].append(max(0.0, min(1.0, float(confidence))))
    entry["sources"].add(source)
    entry["source_counts"][source] += 1


def _resolve_entity_key(
    name: str,
    registry: Dict[str, Dict[str, Any]],
    cfg: GraphNormalizationConfig,
) -> str | None:
    normalized = normalize_entity_name(name)
    if not quality_gate_entity(normalized):
        return None
    if normalized in registry:
        return normalized
    if not cfg.enable_fuzzy_entity_merge:
        return normalized

    normalized_compact = normalized.lower().replace(" ", "")
    normalized_aliases = set(normalize_aliases(normalized, infer_entity_type(normalized)))
    for existing_key, existing in registry.items():
        existing_compact = existing_key.lower().replace(" ", "")
        if normalized_compact == existing_compact:
            return existing_key
        if normalized_compact in existing_compact or existing_compact in normalized_compact:
            shorter = min(len(normalized_compact), len(existing_compact))
            longer = max(len(normalized_compact), len(existing_compact))
            if longer and shorter / longer >= 0.82:
                return existing_key
        ratio = SequenceMatcher(a=normalized_compact, b=existing_compact).ratio()
        if ratio >= cfg.fuzzy_merge_threshold:
            return existing_key
        alias_overlap = len(normalized_aliases & set(existing.get("aliases") or []))
        if alias_overlap >= 2:
            return existing_key
    return normalized


def _average(values: Iterable[float], *, default: float) -> float:
    items = [float(item) for item in values]
    if not items:
        return default
    return sum(items) / len(items)


def _safe_div(numerator: float, denominator: float) -> float:
    return 0.0 if denominator == 0 else numerator / denominator


def _source_breakdown(items: Sequence[Dict[str, Any]]) -> Dict[str, int]:
    counts: Dict[str, int] = {}
    for item in items:
        for source in item.get("sources") or []:
            counts[source] = counts.get(source, 0) + 1
    return counts


def _combined_source_distribution(*item_groups: Sequence[Dict[str, Any]]) -> Dict[str, int]:
    counts: Dict[str, int] = {}
    for group in item_groups:
        for item in group:
            for source in item.get("sources") or []:
                counts[source] = counts.get(source, 0) + 1
    return counts


def _graph_groundedness_metrics(
    relations: Sequence[Dict[str, Any]],
    attributes: Sequence[Dict[str, Any]],
    events: Sequence[Dict[str, Any]],
    chunk_map: Dict[str, Dict[str, Any]],
) -> Dict[str, Any]:
    total = 0
    grounded = 0
    for item in list(relations) + list(attributes) + list(events):
        total += 1
        chunk_text = (chunk_map.get(str(item.get("chunk_id") or "")) or {}).get("text") or ""
        evidence = item.get("evidence") or ((item.get("evidence_items") or [""])[:1][0])
        if evidence and evidence in chunk_text:
            grounded += 1
    return {
        "graph_groundedness_rate": round(_safe_div(grounded, total), 4),
        "grounded_fact_count": grounded,
        "grounded_fact_total": total,
    }


def _collect_noisy_entity_examples(entities: Sequence[Dict[str, Any]]) -> List[str]:
    examples: List[str] = []
    for entity in entities:
        name = entity.get("name") or ""
        if len(name) > 30 or re.search(r"(什么|为何|如何|多少|几个|是否|what|why|how)", name, re.IGNORECASE):
            examples.append(name)
        if len(examples) >= 6:
            break
    return examples
