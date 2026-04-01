from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Any, Dict, List, Sequence

from .entity_extraction import normalize_entity_name
from .openai_utils import extract_json_object, get_openai_client, has_openai_credentials


@dataclass
class GraphVerifierConfig:
    enabled: bool = True
    support_threshold: float = 0.6
    partial_threshold: float = 0.42
    llm_enabled: bool = False
    llm_model_name: str = "gpt-4o-mini"
    max_llm_checks: int = 12


class GraphVerifier:
    def __init__(self, config: GraphVerifierConfig | None = None) -> None:
        self.config = config or GraphVerifierConfig()

    def verify(self, payload: Dict[str, Any], *, chunks: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
        result = copy.deepcopy(payload)
        if not self.config.enabled:
            result["verifier_meta"] = {
                "enabled": False,
                "accepted_relations": len(result.get("relations") or []),
                "rejected_relations": 0,
                "accepted_attributes": len(result.get("attributes") or []),
                "rejected_attributes": 0,
                "accepted_events": len(result.get("events") or []),
                "rejected_events": 0,
                "llm_checks": 0,
            }
            return result

        chunk_map = {str(chunk.get("chunk_id") or ""): chunk for chunk in chunks if chunk.get("chunk_id")}
        entity_lookup = {
            entity.get("entity_id"): entity for entity in result.get("entities") or [] if entity.get("entity_id")
        }

        verified_relations, rejected_relations, llm_checks = self._verify_relations(
            result.get("relations") or [],
            chunk_map=chunk_map,
            entity_lookup=entity_lookup,
        )
        verified_attributes, rejected_attributes, llm_checks = self._verify_attributes(
            result.get("attributes") or [],
            chunk_map=chunk_map,
            llm_checks=llm_checks,
        )
        verified_events, rejected_events, llm_checks = self._verify_events(
            result.get("events") or [],
            chunk_map=chunk_map,
            llm_checks=llm_checks,
        )

        result["relations"] = verified_relations
        result["rejected_relations"] = rejected_relations
        result["attributes"] = verified_attributes
        result["rejected_attributes"] = rejected_attributes
        result["events"] = verified_events
        result["rejected_events"] = rejected_events
        result["adjacency"] = self._rebuild_adjacency(verified_relations)
        result["relation_schema_stats"] = self._rebuild_relation_stats(verified_relations)
        result.setdefault("stats", {})
        result["stats"]["total_relations"] = len(verified_relations)
        result["stats"]["total_attributes"] = len(verified_attributes)
        result["stats"]["total_events"] = len(verified_events)
        result["verifier_meta"] = {
            "enabled": True,
            "accepted_relations": len(verified_relations),
            "rejected_relations": len(rejected_relations),
            "accepted_attributes": len(verified_attributes),
            "rejected_attributes": len(rejected_attributes),
            "accepted_events": len(verified_events),
            "rejected_events": len(rejected_events),
            "llm_checks": llm_checks,
        }
        return result

    def _verify_relations(
        self,
        relations: Sequence[Dict[str, Any]],
        *,
        chunk_map: Dict[str, Dict[str, Any]],
        entity_lookup: Dict[str, Dict[str, Any]],
    ) -> tuple[List[Dict[str, Any]], List[Dict[str, Any]], int]:
        accepted: List[Dict[str, Any]] = []
        rejected: List[Dict[str, Any]] = []
        llm_checks = 0

        for relation in relations:
            verdict = self._verdict_for_relation(relation, chunk_map=chunk_map, entity_lookup=entity_lookup)
            if verdict["verification_status"] == "PARTIALLY_SUPPORTED" and self._can_llm_verify(llm_checks):
                llm_verdict = self._llm_verify(
                    chunk=chunk_map.get(str(relation.get("chunk_id") or "")),
                    fact_type="relation",
                    payload_text=(
                        f"{relation.get('head')} --{relation.get('relation_raw') or relation.get('relation')}--> {relation.get('tail')}\n"
                        f"Evidence: {relation.get('evidence') or ''}"
                    ),
                )
                if llm_verdict is not None:
                    llm_checks += 1
                    verdict = llm_verdict

            enriched = dict(relation)
            enriched.update(verdict)
            if verdict["verification_status"] == "SUPPORTED":
                accepted.append(enriched)
            else:
                rejected.append(enriched)

        return accepted, rejected, llm_checks

    def _verify_attributes(
        self,
        attributes: Sequence[Dict[str, Any]],
        *,
        chunk_map: Dict[str, Dict[str, Any]],
        llm_checks: int,
    ) -> tuple[List[Dict[str, Any]], List[Dict[str, Any]], int]:
        accepted: List[Dict[str, Any]] = []
        rejected: List[Dict[str, Any]] = []

        for attribute in attributes:
            verdict = self._verdict_for_attribute(attribute, chunk_map=chunk_map)
            if verdict["verification_status"] == "PARTIALLY_SUPPORTED" and self._can_llm_verify(llm_checks):
                llm_verdict = self._llm_verify(
                    chunk=chunk_map.get(str(attribute.get("chunk_id") or "")),
                    fact_type="attribute",
                    payload_text=(
                        f"{attribute.get('entity')} --{attribute.get('attribute')}--> {attribute.get('value')}\n"
                        f"Evidence: {attribute.get('evidence') or ''}"
                    ),
                )
                if llm_verdict is not None:
                    llm_checks += 1
                    verdict = llm_verdict

            enriched = dict(attribute)
            enriched.update(verdict)
            if verdict["verification_status"] == "SUPPORTED":
                accepted.append(enriched)
            else:
                rejected.append(enriched)

        return accepted, rejected, llm_checks

    def _verify_events(
        self,
        events: Sequence[Dict[str, Any]],
        *,
        chunk_map: Dict[str, Dict[str, Any]],
        llm_checks: int,
    ) -> tuple[List[Dict[str, Any]], List[Dict[str, Any]], int]:
        accepted: List[Dict[str, Any]] = []
        rejected: List[Dict[str, Any]] = []

        for event in events:
            verdict = self._verdict_for_event(event, chunk_map=chunk_map)
            if verdict["verification_status"] == "PARTIALLY_SUPPORTED" and self._can_llm_verify(llm_checks):
                llm_verdict = self._llm_verify(
                    chunk=chunk_map.get(str(event.get("chunk_id") or "")),
                    fact_type="event",
                    payload_text=(
                        f"event={event.get('event_name')} participants={event.get('participants')} "
                        f"time={event.get('time')} location={event.get('location')}\n"
                        f"Evidence: {event.get('evidence') or ''}"
                    ),
                )
                if llm_verdict is not None:
                    llm_checks += 1
                    verdict = llm_verdict

            enriched = dict(event)
            enriched.update(verdict)
            if verdict["verification_status"] == "SUPPORTED":
                accepted.append(enriched)
            else:
                rejected.append(enriched)

        return accepted, rejected, llm_checks

    def _verdict_for_relation(
        self,
        relation: Dict[str, Any],
        *,
        chunk_map: Dict[str, Dict[str, Any]],
        entity_lookup: Dict[str, Dict[str, Any]],
    ) -> Dict[str, Any]:
        chunk = chunk_map.get(str(relation.get("chunk_id") or ""))
        chunk_text = (chunk or {}).get("text") or ""
        evidence = relation.get("evidence") or ""
        head = normalize_entity_name(relation.get("head") or "")
        tail = normalize_entity_name(relation.get("tail") or "")
        confidence = float(relation.get("confidence") or relation.get("confidence_mean") or 0.0)

        score = 0.0
        reasons: List[str] = []
        if chunk_text:
            score += 0.14
            reasons.append("chunk_present")
        else:
            score -= 0.3
            reasons.append("missing_chunk")

        head_support = self._text_supports(head, chunk_text, entity_lookup.get(relation.get("head_id")))
        tail_support = self._text_supports(tail, chunk_text, entity_lookup.get(relation.get("tail_id")))
        if head_support:
            score += 0.2
            reasons.append("head_supported")
        if tail_support:
            score += 0.2
            reasons.append("tail_supported")
        if not head_support or not tail_support:
            score -= 0.08
            reasons.append("entity_gap")

        if evidence:
            if evidence in chunk_text:
                score += 0.18
                reasons.append("evidence_exact")
            else:
                overlap = self._lexical_overlap(evidence, chunk_text)
                score += 0.12 * overlap
                reasons.append("evidence_partial")
        else:
            score -= 0.06
            reasons.append("missing_evidence")

        if confidence >= 0.8:
            score += 0.16
            reasons.append("high_confidence")
        elif confidence >= 0.6:
            score += 0.1
            reasons.append("mid_confidence")
        elif confidence >= 0.45:
            score += 0.04
            reasons.append("low_confidence")
        else:
            score -= 0.04
            reasons.append("very_low_confidence")

        return self._finalize_verdict(score, reasons)

    def _verdict_for_attribute(
        self,
        attribute: Dict[str, Any],
        *,
        chunk_map: Dict[str, Dict[str, Any]],
    ) -> Dict[str, Any]:
        chunk = chunk_map.get(str(attribute.get("chunk_id") or ""))
        chunk_text = (chunk or {}).get("text") or ""
        evidence = attribute.get("evidence") or ""
        entity = normalize_entity_name(attribute.get("entity") or "")
        value = normalize_entity_name(attribute.get("value") or "")
        confidence = float(attribute.get("confidence") or 0.0)

        score = 0.0
        reasons: List[str] = []
        if entity and entity in chunk_text:
            score += 0.24
            reasons.append("entity_supported")
        if value and value in chunk_text:
            score += 0.24
            reasons.append("value_supported")
        if evidence:
            if evidence in chunk_text:
                score += 0.2
                reasons.append("evidence_exact")
            else:
                score += 0.12 * self._lexical_overlap(evidence, chunk_text)
                reasons.append("evidence_partial")
        score += min(0.16, confidence * 0.2)
        if not chunk_text:
            score -= 0.3
            reasons.append("missing_chunk")
        return self._finalize_verdict(score, reasons)

    def _verdict_for_event(
        self,
        event: Dict[str, Any],
        *,
        chunk_map: Dict[str, Dict[str, Any]],
    ) -> Dict[str, Any]:
        chunk = chunk_map.get(str(event.get("chunk_id") or ""))
        chunk_text = (chunk or {}).get("text") or ""
        evidence = event.get("evidence") or ""
        event_name = normalize_entity_name(event.get("event_name") or "")
        confidence = float(event.get("confidence") or 0.0)

        score = 0.0
        reasons: List[str] = []
        if event_name and event_name in chunk_text:
            score += 0.22
            reasons.append("event_supported")
        if event.get("time") and normalize_entity_name(event.get("time") or "") in chunk_text:
            score += 0.12
            reasons.append("time_supported")
        if event.get("location") and normalize_entity_name(event.get("location") or "") in chunk_text:
            score += 0.12
            reasons.append("location_supported")
        if evidence:
            if evidence in chunk_text:
                score += 0.18
                reasons.append("evidence_exact")
            else:
                score += 0.1 * self._lexical_overlap(evidence, chunk_text)
                reasons.append("evidence_partial")
        score += min(0.16, confidence * 0.2)
        if not chunk_text:
            score -= 0.3
            reasons.append("missing_chunk")
        return self._finalize_verdict(score, reasons)

    def _finalize_verdict(self, score: float, reasons: List[str]) -> Dict[str, Any]:
        if score >= self.config.support_threshold:
            status = "SUPPORTED"
        elif score >= self.config.partial_threshold:
            status = "PARTIALLY_SUPPORTED"
        else:
            status = "UNSUPPORTED"
        return {
            "verification_status": status,
            "verification_confidence": round(max(0.0, min(1.0, score)), 4),
            "verification_reason": ",".join(reasons),
        }

    def _llm_verify(self, *, chunk: Dict[str, Any] | None, fact_type: str, payload_text: str) -> Dict[str, Any] | None:
        if not chunk:
            return None
        try:
            client = get_openai_client()
            response = client.chat.completions.create(
                model=self.config.llm_model_name,
                messages=[
                    {
                        "role": "system",
                        "content": (
                            "You are a strict grounded fact verifier. "
                            "Judge only whether the provided fact is directly supported by the chunk. "
                            "Return strict JSON only."
                        ),
                    },
                    {
                        "role": "user",
                        "content": (
                            f"Fact type: {fact_type}\n"
                            f"Chunk:\n{chunk.get('text')}\n\n"
                            f"Fact:\n{payload_text}\n\n"
                            'Return {"status":"SUPPORTED|PARTIALLY_SUPPORTED|UNSUPPORTED","confidence":0.0,"reason":""}.'
                        ),
                    },
                ],
                temperature=0.0,
                response_format={"type": "json_object"},
            )
            payload = extract_json_object(response.choices[0].message.content or "{}")
            status = str(payload.get("status") or "UNSUPPORTED").upper()
            if status not in {"SUPPORTED", "PARTIALLY_SUPPORTED", "UNSUPPORTED"}:
                status = "UNSUPPORTED"
            return {
                "verification_status": status,
                "verification_confidence": max(0.0, min(1.0, float(payload.get("confidence") or 0.0))),
                "verification_reason": str(payload.get("reason") or "llm_verifier"),
            }
        except Exception as exc:  # noqa: BLE001
            return {
                "verification_status": "UNSUPPORTED",
                "verification_confidence": 0.0,
                "verification_reason": f"llm_verify_failed:{exc}",
            }

    def _text_supports(self, name: str, text: str, entity: Dict[str, Any] | None) -> bool:
        if not name or not text:
            return False
        if name in text:
            return True
        for alias in set((entity or {}).get("aliases") or []):
            alias_name = normalize_entity_name(alias)
            if alias_name and alias_name in text:
                return True
        return False

    def _lexical_overlap(self, source: str, target: str) -> float:
        source_chars = {char for char in normalize_entity_name(source) if char}
        target_chars = {char for char in normalize_entity_name(target) if char}
        if not source_chars or not target_chars:
            return 0.0
        return len(source_chars & target_chars) / max(1, len(source_chars))

    def _can_llm_verify(self, llm_checks: int) -> bool:
        return self.config.llm_enabled and has_openai_credentials() and llm_checks < self.config.max_llm_checks

    def _rebuild_adjacency(self, relations: Sequence[Dict[str, Any]]) -> Dict[str, List[Dict[str, Any]]]:
        adjacency: Dict[str, List[Dict[str, Any]]] = {}
        for relation in relations:
            head_id = relation.get("head_id")
            tail_id = relation.get("tail_id")
            if not head_id or not tail_id:
                continue
            adjacency.setdefault(head_id, []).append(
                {
                    "relation": relation.get("relation"),
                    "relation_raw": relation.get("relation_raw"),
                    "target": tail_id,
                    "target_name": relation.get("tail"),
                    "chunk_id": relation.get("chunk_id"),
                    "source_doc": relation.get("source_doc"),
                    "evidence": relation.get("evidence"),
                    "confidence": relation.get("confidence"),
                    "sources": relation.get("sources"),
                    "verification_status": relation.get("verification_status"),
                    "verification_confidence": relation.get("verification_confidence"),
                }
            )
        return adjacency

    def _rebuild_relation_stats(self, relations: Sequence[Dict[str, Any]]) -> Dict[str, int]:
        stats: Dict[str, int] = {}
        for relation in relations:
            relation_name = str(relation.get("relation") or "")
            stats[relation_name] = stats.get(relation_name, 0) + 1
        return stats
