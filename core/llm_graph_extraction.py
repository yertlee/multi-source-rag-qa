from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Sequence

from .entity_extraction import infer_entity_type, normalize_entity_name, quality_gate_entity
from .openai_utils import extract_json_object, get_openai_client, has_openai_credentials


DEFAULT_EXTRACTION_MODEL = "gpt-4o-mini"
GENERIC_ENTITY_TYPES = [
    "person",
    "organization",
    "location",
    "time",
    "number",
    "role",
    "document_section",
    "concept",
    "artifact",
    "event",
    "policy",
    "task",
    "metric",
    "method",
    "dataset",
    "product",
    "other",
]
GENERIC_RELATION_SET = [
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
]


@dataclass
class LLMGraphExtractionConfig:
    enabled: bool = True
    model_name: str = DEFAULT_EXTRACTION_MODEL
    max_relations: int = 16
    max_events: int = 6
    max_structure_hints: int = 8
    max_kv_pairs: int = 6
    max_time_spans: int = 4
    max_numeric_spans: int = 4


class LLMGraphExtractor:
    def __init__(self, config: LLMGraphExtractionConfig | None = None) -> None:
        self.config = config or LLMGraphExtractionConfig()

    def available(self) -> bool:
        return bool(self.config.enabled and has_openai_credentials())

    def extract_batch(
        self,
        chunks: Sequence[Dict[str, Any]],
        structure_results: Sequence[Dict[str, Any]],
    ) -> List[Dict[str, Any]]:
        results: List[Dict[str, Any]] = []
        for idx, chunk in enumerate(chunks):
            structure_result = structure_results[idx] if idx < len(structure_results) else {}
            results.append(self.extract_from_chunk(chunk, structure_result=structure_result))
        return results

    def extract_from_chunk(
        self,
        chunk: Dict[str, Any],
        *,
        structure_result: Dict[str, Any] | None = None,
    ) -> Dict[str, Any]:
        if not self.available():
            return self._empty_result(chunk, error="llm_extraction_disabled_or_missing_key", status="disabled")

        chunk_text = (chunk.get("text") or "").strip()
        if not chunk_text:
            return self._empty_result(chunk, error="empty_chunk", status="empty")

        structure_result = structure_result or {}
        chunk_style = structure_result.get("chunk_style") or "narrative"

        try:
            raw_payload = self._run_open_extraction(
                chunk_text=chunk_text,
                structure_result=structure_result,
            )
            normalized = self._normalize_extraction_payload(raw_payload, chunk=chunk)
            normalized["meta"].update(
                {
                    "status": normalized["meta"].get("extraction_status"),
                    "model_name": self.config.model_name,
                    "chunk_style": chunk_style,
                    "structure_hint_count": len(structure_result.get("structure_hints") or []),
                    "strategy": "generic_llm_primary",
                    "source": "llm_primary",
                }
            )
            return normalized
        except Exception as exc:  # noqa: BLE001
            return self._empty_result(chunk, error=f"llm_extraction_failed:{exc}", status="failed")

    def _run_open_extraction(
        self,
        *,
        chunk_text: str,
        structure_result: Dict[str, Any],
    ) -> Dict[str, Any]:
        client = get_openai_client()
        response = client.chat.completions.create(
            model=self.config.model_name,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are a strict generalized graph extraction engine. "
                        "Extract only facts directly grounded in the provided chunk. "
                        "Do not rely on outside knowledge, templates, or inferred domain defaults. "
                        "Every extracted item must contain an evidence_span copied from the chunk. "
                        "If support is weak or missing, abstain instead of guessing. "
                        "Return strict JSON only."
                    ),
                },
                {
                    "role": "user",
                    "content": self._build_prompt(chunk_text=chunk_text, structure_result=structure_result),
                },
            ],
            temperature=0.0,
            response_format={"type": "json_object"},
        )
        return extract_json_object(response.choices[0].message.content or "{}")

    def _normalize_extraction_payload(self, payload: Dict[str, Any], *, chunk: Dict[str, Any]) -> Dict[str, Any]:
        chunk_text = (chunk.get("text") or "").strip()
        entities: List[Dict[str, Any]] = []
        relations: List[Dict[str, Any]] = []
        attributes: List[Dict[str, Any]] = []
        events: List[Dict[str, Any]] = []
        abstentions = [str(item).strip() for item in (payload.get("abstentions") or []) if str(item).strip()]

        for entity in payload.get("entities") or []:
            normalized = self._normalize_entity(entity, chunk=chunk, chunk_text=chunk_text)
            if normalized is not None:
                entities.append(normalized)

        for relation in payload.get("relations") or []:
            normalized = self._normalize_relation(relation, chunk=chunk, chunk_text=chunk_text)
            if normalized is not None:
                relations.append(normalized)

        for attribute in payload.get("attributes") or []:
            normalized = self._normalize_attribute(attribute, chunk=chunk, chunk_text=chunk_text)
            if normalized is not None:
                attributes.append(normalized)

        for event in payload.get("events") or []:
            normalized = self._normalize_event(event, chunk=chunk, chunk_text=chunk_text)
            if normalized is not None:
                events.append(normalized)

        grounded_item_count = len(entities) + len(relations) + len(attributes) + len(events)
        extraction_status = "ok"
        if grounded_item_count == 0 and abstentions:
            extraction_status = "abstained"
        elif grounded_item_count == 0:
            extraction_status = "empty"

        return {
            "chunk_id": chunk.get("chunk_id"),
            "source_doc": chunk.get("file_name"),
            "entities": entities,
            "relations": relations,
            "attributes": attributes,
            "events": events,
            "abstentions": abstentions,
            "meta": {
                "extraction_status": extraction_status,
                "grounded_item_count": grounded_item_count,
                "abstention_count": len(abstentions),
                "valid_entity_count": len(entities),
                "valid_relation_count": len(relations),
                "valid_attribute_count": len(attributes),
                "valid_event_count": len(events),
            },
        }

    def _normalize_entity(
        self,
        entity: Dict[str, Any],
        *,
        chunk: Dict[str, Any],
        chunk_text: str,
    ) -> Dict[str, Any] | None:
        canonical_name = normalize_entity_name(entity.get("canonical_name") or entity.get("name") or entity.get("mention") or "")
        mention = normalize_entity_name(entity.get("mention") or canonical_name)
        if not quality_gate_entity(canonical_name):
            return None

        evidence_span = self._ground_entity_span(
            preferred_span=entity.get("evidence_span"),
            chunk_text=chunk_text,
            fallback_terms=[mention, canonical_name],
        )
        if not evidence_span:
            return None

        entity_type = _normalize_output_type(entity.get("type"), canonical_name)
        aliases = []
        seen_aliases = set()
        for alias in entity.get("aliases") or []:
            normalized_alias = normalize_entity_name(alias)
            if not quality_gate_entity(normalized_alias):
                continue
            lowered = normalized_alias.lower()
            if lowered in seen_aliases:
                continue
            seen_aliases.add(lowered)
            aliases.append(normalized_alias)

        return {
            "mention": mention or canonical_name,
            "canonical_name": canonical_name,
            "name": canonical_name,
            "type": entity_type,
            "description": _clean_optional_text(entity.get("description")),
            "aliases": aliases,
            "confidence": _coerce_confidence(entity.get("confidence"), default=0.66),
            "evidence_span": evidence_span,
            "chunk_id": chunk.get("chunk_id"),
            "source_doc": chunk.get("file_name"),
            "source": "llm_primary",
        }

    def _normalize_relation(
        self,
        relation: Dict[str, Any],
        *,
        chunk: Dict[str, Any],
        chunk_text: str,
    ) -> Dict[str, Any] | None:
        subject = normalize_entity_name(relation.get("subject") or relation.get("head") or "")
        obj = normalize_entity_name(relation.get("object") or relation.get("tail") or "")
        if not quality_gate_entity(subject) or not quality_gate_entity(obj) or subject == obj:
            return None

        relation_raw = normalize_entity_name(relation.get("relation_raw") or relation.get("relation") or "")
        relation_name = normalize_entity_name(relation.get("relation") or relation_raw or "related_to")
        if not relation_name:
            return None

        evidence_span = self._ground_pair_span(
            preferred_span=relation.get("evidence_span"),
            chunk_text=chunk_text,
            anchors=[subject, obj, relation_raw or relation_name],
        )
        if not evidence_span:
            return None

        return {
            "subject": subject,
            "subject_type": _normalize_output_type(relation.get("subject_type"), subject),
            "relation_raw": relation_raw or relation_name,
            "relation": relation_name,
            "object": obj,
            "object_type": _normalize_output_type(relation.get("object_type"), obj),
            "confidence": _coerce_confidence(relation.get("confidence"), default=0.62),
            "evidence_span": evidence_span,
            "chunk_id": chunk.get("chunk_id"),
            "source_doc": chunk.get("file_name"),
            "source": "llm_primary",
            "is_cross_sentence": bool(relation.get("is_cross_sentence", False)),
        }

    def _normalize_attribute(
        self,
        attribute: Dict[str, Any],
        *,
        chunk: Dict[str, Any],
        chunk_text: str,
    ) -> Dict[str, Any] | None:
        entity_name = normalize_entity_name(attribute.get("entity") or "")
        value = normalize_entity_name(attribute.get("value") or "")
        attribute_name = normalize_entity_name(attribute.get("attribute") or "has_attribute")
        if not quality_gate_entity(entity_name) or not value or not attribute_name:
            return None

        evidence_span = self._ground_pair_span(
            preferred_span=attribute.get("evidence_span"),
            chunk_text=chunk_text,
            anchors=[entity_name, value, attribute_name],
        )
        if not evidence_span:
            return None

        return {
            "entity": entity_name,
            "attribute": attribute_name,
            "value": value,
            "confidence": _coerce_confidence(attribute.get("confidence"), default=0.6),
            "evidence_span": evidence_span,
            "chunk_id": chunk.get("chunk_id"),
            "source_doc": chunk.get("file_name"),
            "source": "llm_primary",
        }

    def _normalize_event(
        self,
        event: Dict[str, Any],
        *,
        chunk: Dict[str, Any],
        chunk_text: str,
    ) -> Dict[str, Any] | None:
        event_name = normalize_entity_name(event.get("event_name") or "")
        if not quality_gate_entity(event_name):
            return None

        participants = []
        seen_participants = set()
        for item in event.get("participants") or []:
            participant = normalize_entity_name(item)
            if not quality_gate_entity(participant):
                continue
            lowered = participant.lower()
            if lowered in seen_participants:
                continue
            seen_participants.add(lowered)
            participants.append(participant)

        time_value = normalize_entity_name(event.get("time") or "") or None
        location_value = normalize_entity_name(event.get("location") or "") or None
        anchors: List[str] = [event_name]
        anchors.extend(participants[:2])
        if time_value:
            anchors.append(time_value)
        if location_value:
            anchors.append(location_value)
        evidence_span = self._ground_pair_span(
            preferred_span=event.get("evidence_span"),
            chunk_text=chunk_text,
            anchors=anchors,
        )
        if not evidence_span:
            return None

        return {
            "event_name": event_name,
            "participants": participants,
            "time": time_value,
            "location": location_value,
            "evidence_span": evidence_span,
            "confidence": _coerce_confidence(event.get("confidence"), default=0.58),
            "chunk_id": chunk.get("chunk_id"),
            "source_doc": chunk.get("file_name"),
            "source": "llm_primary",
        }

    def _build_prompt(self, *, chunk_text: str, structure_result: Dict[str, Any]) -> str:
        heading = normalize_entity_name(structure_result.get("heading") or "") or "none"
        chunk_style = structure_result.get("chunk_style") or "narrative"
        structure_hints = list(structure_result.get("structure_hints") or [])[: self.config.max_structure_hints]
        kv_pairs = list(structure_result.get("kv_pairs") or [])[: self.config.max_kv_pairs]
        time_spans = list(structure_result.get("time_spans") or [])[: self.config.max_time_spans]
        numeric_spans = list(structure_result.get("numeric_spans") or [])[: self.config.max_numeric_spans]

        structure_block = "\n".join(f"- {item}" for item in structure_hints) or "- none"
        kv_block = "\n".join(
            f"- {pair.get('key')}: {pair.get('value')}" for pair in kv_pairs if pair.get("key") and pair.get("value")
        ) or "- none"
        time_block = "\n".join(f"- {item.get('text')}" for item in time_spans if item.get("text")) or "- none"
        numeric_block = "\n".join(f"- {item.get('text')}" for item in numeric_spans if item.get("text")) or "- none"

        return (
            "Chunk style:\n"
            f"{chunk_style}\n\n"
            "Optional structure hints:\n"
            f"{structure_block}\n\n"
            "Heading:\n"
            f"{heading}\n\n"
            "Observed key/value pairs:\n"
            f"{kv_block}\n\n"
            "Observed temporal spans:\n"
            f"{time_block}\n\n"
            "Observed numeric spans:\n"
            f"{numeric_block}\n\n"
            "Chunk text:\n"
            f"{chunk_text}\n\n"
            "Extract a generalized graph grounded only in this chunk.\n"
            f"Allowed entity types: {', '.join(GENERIC_ENTITY_TYPES)}.\n"
            f"Preferred canonical relations after normalization: {', '.join(GENERIC_RELATION_SET)}.\n"
            "Important grounding rules:\n"
            "1. Every entity, relation, attribute, and event must include evidence_span copied exactly from the chunk.\n"
            "2. If the chunk hints at something but does not state it clearly, put that idea into abstentions.\n"
            "3. Do not copy structure hints unless they are actually supported by the chunk text.\n"
            "4. Keep relation_raw as the chunk wording when it is more specific than the canonical relation.\n"
            "5. For tables, forms, and FAQ sections, prefer stable entity/attribute/event facts over summary prose.\n\n"
            "Return strict JSON with this schema:\n"
            "{\n"
            '  "entities": [{"mention":"","canonical_name":"","type":"","description":"","aliases":[],"confidence":0.0,"evidence_span":""}],\n'
            '  "relations": [{"subject":"","subject_type":"","relation_raw":"","relation":"","object":"","object_type":"","confidence":0.0,"evidence_span":"","is_cross_sentence":false}],\n'
            '  "attributes": [{"entity":"","attribute":"","value":"","confidence":0.0,"evidence_span":""}],\n'
            '  "events": [{"event_name":"","participants":[],"time":"","location":"","confidence":0.0,"evidence_span":""}],\n'
            '  "abstentions": []\n'
            "}\n"
        )

    def _ground_entity_span(
        self,
        *,
        preferred_span: Any,
        chunk_text: str,
        fallback_terms: Sequence[str],
    ) -> str | None:
        return _ground_exact_span(chunk_text, [preferred_span, *fallback_terms])

    def _ground_pair_span(
        self,
        *,
        preferred_span: Any,
        chunk_text: str,
        anchors: Sequence[str],
    ) -> str | None:
        span = _ground_exact_span(chunk_text, [preferred_span])
        if span:
            return span

        grounded_anchors = [normalize_entity_name(anchor) for anchor in anchors if normalize_entity_name(anchor)]
        if not grounded_anchors:
            return None
        for segment in _iter_chunk_segments(chunk_text):
            if all(anchor in segment for anchor in grounded_anchors[:2]):
                return segment[:240]
        for segment in _iter_chunk_segments(chunk_text):
            if grounded_anchors[0] in segment and any(anchor in segment for anchor in grounded_anchors[1:]):
                return segment[:240]
        return None

    def _empty_result(self, chunk: Dict[str, Any], *, error: str, status: str) -> Dict[str, Any]:
        return {
            "chunk_id": chunk.get("chunk_id"),
            "source_doc": chunk.get("file_name"),
            "entities": [],
            "relations": [],
            "attributes": [],
            "events": [],
            "abstentions": [],
            "meta": {
                "status": status,
                "error": error,
                "strategy": "generic_llm_primary",
                "source": "llm_primary",
                "extraction_status": status,
                "grounded_item_count": 0,
                "abstention_count": 0,
                "valid_entity_count": 0,
                "valid_relation_count": 0,
                "valid_attribute_count": 0,
                "valid_event_count": 0,
            },
        }


def _normalize_output_type(value: Any, fallback_name: str) -> str:
    raw = normalize_entity_name(str(value or "")).lower()
    if raw in GENERIC_ENTITY_TYPES:
        return raw
    return infer_entity_type(fallback_name)


def _coerce_confidence(value: Any, *, default: float) -> float:
    try:
        number = float(value)
    except Exception:
        return default
    return max(0.0, min(1.0, number))


def _ground_exact_span(chunk_text: str, candidates: Iterable[Any]) -> str | None:
    for candidate in candidates:
        raw_span = str(candidate or "").strip()
        if raw_span and raw_span in chunk_text:
            return raw_span[:240]
        span = normalize_entity_name(raw_span)
        if span and span in chunk_text:
            return span[:240]
    return None


def _iter_chunk_segments(chunk_text: str) -> Iterable[str]:
    for segment in re.split(r"(?:\n+|(?<=[。！？!?;；]))", chunk_text):
        cleaned = segment.strip()
        if cleaned:
            yield cleaned


def _clean_optional_text(value: Any) -> str | None:
    text = normalize_entity_name(str(value or ""))
    return text or None
