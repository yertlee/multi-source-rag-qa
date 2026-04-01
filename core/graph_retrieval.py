from __future__ import annotations

import re
from collections import deque
from dataclasses import dataclass
from typing import Any, Dict, List, Sequence

from .candidate_proposal import extract_query_concepts_generic
from .entity_extraction import infer_entity_type, normalize_entity_name
from .graph_store import GraphStore


ENTITY_TYPE_WEIGHT = {
    "person": 0.9,
    "organization": 0.96,
    "location": 0.92,
    "time": 0.58,
    "number": 0.52,
    "role": 0.9,
    "document_section": 0.68,
    "concept": 0.72,
    "artifact": 0.86,
    "event": 0.9,
    "policy": 0.82,
    "task": 0.82,
    "metric": 0.72,
    "method": 0.84,
    "dataset": 0.8,
    "product": 0.86,
    "other": 0.62,
}


@dataclass
class GraphRetrievalConfig:
    max_hops: int = 1
    max_seed_entities: int = 8
    max_expanded_entities: int = 18
    max_chunk_hits: int = 12
    max_community_hits: int = 4
    min_entity_match_score: float = 0.62
    hop_decay: float = 0.78
    seed_chunk_entity_boost: float = 0.72
    enable_community_retrieval: bool = True
    trace_enabled: bool = True


class GraphRetriever:
    def __init__(self, graph_store: GraphStore, *, config: GraphRetrievalConfig | None = None) -> None:
        self.graph_store = graph_store
        self.config = config or GraphRetrievalConfig()

    def retrieve(
        self,
        query: str,
        *,
        seed_chunk_ids: Sequence[str] | None = None,
        seed_chunk_scores: Dict[str, float] | None = None,
    ) -> Dict[str, Any]:
        query = (query or "").strip()
        if not query:
            return self._empty_result()

        seed_chunk_ids = list(seed_chunk_ids or [])
        seed_chunk_scores = dict(seed_chunk_scores or {})
        query_entities = extract_query_concepts_generic(query, max_concepts=self.config.max_seed_entities)
        linked_entities = self._link_query_entities(query_entities, query)
        seed_entities = self._seed_entities_from_chunks(
            query,
            seed_chunk_ids=seed_chunk_ids,
            seed_chunk_scores=seed_chunk_scores,
        )

        combined_seed_map: Dict[str, Dict[str, Any]] = {}
        for item in linked_entities + seed_entities:
            entity_id = item["entity_id"]
            current = combined_seed_map.get(entity_id)
            if current is None or float(item["score"]) > float(current["score"]):
                combined_seed_map[entity_id] = item

        seeds = sorted(combined_seed_map.values(), key=lambda item: item["score"], reverse=True)[: self.config.max_seed_entities]
        expanded_entities, expansion_trace = self._expand_entities(query, seeds)
        chunk_hits, relevant_relations = self._collect_chunk_hits(query, expanded_entities)

        community_hits: List[Dict[str, Any]] = []
        community_chunk_hits: List[Dict[str, Any]] = []
        community_trace: List[str] = []
        if self.config.enable_community_retrieval:
            community_hits = self._match_communities(
                query,
                expanded_entities=expanded_entities,
                seed_chunk_ids=seed_chunk_ids,
            )
            community_chunk_hits = self._collect_community_chunk_hits(community_hits, expanded_entities)
            community_trace = [
                f"community:{item['community_id']} score={item['score']:.3f} entity_overlap={item['entity_overlap']} chunk_overlap={item['chunk_overlap']}"
                for item in community_hits
            ]

        return {
            "query_entities": query_entities,
            "matched_entities": seeds,
            "expanded_entities": expanded_entities,
            "relations": relevant_relations,
            "chunk_hits": chunk_hits[: self.config.max_chunk_hits],
            "community_hits": community_hits[: self.config.max_community_hits],
            "community_chunk_hits": community_chunk_hits,
            "trace": (expansion_trace + community_trace) if self.config.trace_enabled else [],
        }

    def _empty_result(self) -> Dict[str, Any]:
        return {
            "query_entities": [],
            "matched_entities": [],
            "expanded_entities": [],
            "relations": [],
            "chunk_hits": [],
            "community_hits": [],
            "community_chunk_hits": [],
            "trace": [],
        }

    def _link_query_entities(
        self,
        query_entities: Sequence[Dict[str, Any]],
        query: str,
    ) -> List[Dict[str, Any]]:
        matched: Dict[str, Dict[str, Any]] = {}
        allow_values = self._query_needs_value_entities(query)
        for entity in query_entities:
            candidate_name = entity.get("name") or ""
            for match in self.graph_store.match_entities(
                candidate_name,
                min_score=self.config.min_entity_match_score,
                max_matches=5,
                allow_values=allow_values,
            ):
                payload = {
                    "entity_id": match["entity_id"],
                    "name": match["name"],
                    "type": match["type"],
                    "score": float(match["score"]) * (0.9 + 0.1 * float(entity.get("confidence") or 0.5)),
                    "source": f"query_{entity.get('source') or 'concept'}",
                    "hop": 0,
                    "entity_sources": match.get("sources") or [],
                }
                current = matched.get(match["entity_id"])
                if current is None or payload["score"] > current["score"]:
                    matched[match["entity_id"]] = payload

        if not matched:
            for match in self.graph_store.search_entities_by_query(
                query,
                min_score=0.74,
                max_matches=5,
                allow_values=allow_values,
            ):
                matched[match["entity_id"]] = {
                    "entity_id": match["entity_id"],
                    "name": match["name"],
                    "type": match["type"],
                    "score": float(match["score"]) * 0.84,
                    "source": "query_fallback",
                    "hop": 0,
                    "entity_sources": match.get("sources") or [],
                }
        return sorted(matched.values(), key=lambda item: item["score"], reverse=True)

    def _seed_entities_from_chunks(
        self,
        query: str,
        *,
        seed_chunk_ids: Sequence[str],
        seed_chunk_scores: Dict[str, float],
    ) -> List[Dict[str, Any]]:
        query_norm = normalize_entity_name(query)
        allow_values = self._query_needs_value_entities(query)
        entities: Dict[str, Dict[str, Any]] = {}
        for chunk_id in seed_chunk_ids:
            base_score = float(seed_chunk_scores.get(chunk_id, 0.0))
            for entity in self.graph_store.get_chunk_entities(chunk_id):
                entity_type = entity.get("type") or "concept"
                if not allow_values and entity_type in {"number", "time"}:
                    continue
                entity_id = entity["entity_id"]
                name = entity.get("name") or ""
                overlap = self._name_query_overlap(name, query_norm)
                entity_score = self.config.seed_chunk_entity_boost * max(0.2, base_score) * (0.5 + 0.5 * overlap)
                payload = {
                    "entity_id": entity_id,
                    "name": name,
                    "type": entity_type,
                    "score": entity_score,
                    "source": "vector_seed",
                    "hop": 0,
                    "entity_sources": entity.get("sources") or [],
                }
                current = entities.get(entity_id)
                if current is None or payload["score"] > current["score"]:
                    entities[entity_id] = payload
        return sorted(entities.values(), key=lambda item: item["score"], reverse=True)[: self.config.max_seed_entities]

    def _expand_entities(
        self,
        query: str,
        seeds: Sequence[Dict[str, Any]],
    ) -> tuple[List[Dict[str, Any]], List[str]]:
        query_norm = normalize_entity_name(query)
        visited: Dict[str, Dict[str, Any]] = {}
        trace: List[str] = []
        queue: deque[tuple[str, int, float]] = deque()

        for seed in seeds:
            visited[seed["entity_id"]] = dict(seed)
            queue.append((seed["entity_id"], 0, float(seed["score"])))
            trace.append(f"seed:{seed['name']} score={seed['score']:.3f} source={seed['source']}")

        while queue:
            entity_id, hop, score = queue.popleft()
            if hop >= self.config.max_hops:
                continue
            current_entity = self.graph_store.get_entity(entity_id)
            for neighbor in self.graph_store.get_neighbors(entity_id, direction="both"):
                target_id = neighbor.get("target")
                if not target_id:
                    continue
                target_entity = self.graph_store.get_entity(target_id)
                if not target_entity:
                    continue

                relation = neighbor.get("relation") or "related_to"
                relation_raw = neighbor.get("relation_raw") or relation
                relation_boost = 1.0 + 0.28 * self._relation_query_match(relation, relation_raw, query_norm)
                target_type = target_entity.get("type") or "concept"
                target_score = score * self.config.hop_decay * relation_boost * ENTITY_TYPE_WEIGHT.get(target_type, 0.7)

                current = visited.get(target_id)
                if current is not None and target_score <= float(current["score"]):
                    continue

                payload = {
                    "entity_id": target_id,
                    "name": target_entity.get("name"),
                    "type": target_type,
                    "score": float(target_score),
                    "source": "graph_expand",
                    "hop": hop + 1,
                    "from_entity_id": entity_id,
                    "from_entity_name": current_entity.get("name") if current_entity else entity_id,
                    "via_relation": relation,
                    "via_relation_raw": relation_raw,
                    "entity_sources": target_entity.get("sources") or [],
                }
                visited[target_id] = payload
                queue.append((target_id, hop + 1, float(target_score)))
                trace.append(
                    f"expand:{payload['from_entity_name']} --{relation}--> {target_entity.get('name')} hop={hop + 1} score={target_score:.3f}"
                )

        expanded = sorted(visited.values(), key=lambda item: (item["hop"], -float(item["score"])))[: self.config.max_expanded_entities]
        return expanded, trace

    def _collect_chunk_hits(
        self,
        query: str,
        expanded_entities: Sequence[Dict[str, Any]],
    ) -> tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
        query_norm = normalize_entity_name(query)
        chunk_scores: Dict[str, Dict[str, Any]] = {}
        relevant_relation_scores: Dict[str, Dict[str, Any]] = {}
        expanded_map = {item["entity_id"]: item for item in expanded_entities}

        for entity in expanded_entities:
            entity_id = entity["entity_id"]
            entity_type = entity.get("type") or "concept"
            hop = int(entity.get("hop", 0))
            hop_factor = 1.0 if hop == 0 else self.config.hop_decay ** hop
            base_contribution = float(entity["score"]) * ENTITY_TYPE_WEIGHT.get(entity_type, 0.7) * hop_factor

            for chunk_id in self.graph_store.get_entity_chunks(entity_id):
                slot = chunk_scores.setdefault(
                    chunk_id,
                    {
                        "chunk_id": chunk_id,
                        "score": 0.0,
                        "matched_entities": [],
                        "matched_entity_ids": set(),
                        "best_hop": hop,
                        "relation_match_score": 0.0,
                    },
                )
                slot["score"] += base_contribution
                slot["best_hop"] = min(slot["best_hop"], hop)
                if entity_id not in slot["matched_entity_ids"]:
                    slot["matched_entities"].append(
                        {
                            "entity_id": entity_id,
                            "name": entity.get("name"),
                            "type": entity_type,
                            "score": entity.get("score"),
                            "hop": hop,
                            "sources": entity.get("entity_sources") or [],
                        }
                    )
                    slot["matched_entity_ids"].add(entity_id)

            for relation in self.graph_store.get_relations_for_entity_ids([entity_id], max_relations=48):
                if relation.get("head_id") not in expanded_map and relation.get("tail_id") not in expanded_map:
                    continue
                relation_match = self._relation_query_match(
                    relation.get("relation") or "",
                    relation.get("relation_raw") or relation.get("relation") or "",
                    query_norm,
                )
                relation_key = (
                    f"{relation.get('head_id')}::{relation.get('relation')}::"
                    f"{relation.get('tail_id')}::{relation.get('chunk_id')}"
                )
                current_relation = relevant_relation_scores.setdefault(
                    relation_key,
                    {
                        "head": relation.get("head"),
                        "relation": relation.get("relation"),
                        "relation_raw": relation.get("relation_raw"),
                        "tail": relation.get("tail"),
                        "chunk_id": relation.get("chunk_id"),
                        "source_doc": relation.get("source_doc"),
                        "evidence": relation.get("evidence"),
                        "score": 0.0,
                        "confidence": relation.get("confidence"),
                        "sources": relation.get("sources") or [],
                        "verification_status": relation.get("verification_status"),
                        "verification_confidence": relation.get("verification_confidence"),
                    },
                )
                current_relation["score"] = max(current_relation["score"], float(entity["score"]) * (0.5 + relation_match))
                if relation.get("chunk_id") in chunk_scores:
                    chunk_scores[relation["chunk_id"]]["relation_match_score"] += relation_match

        chunk_hits: List[Dict[str, Any]] = []
        for chunk_id, info in chunk_scores.items():
            matched_entity_count = len(info["matched_entities"])
            multi_entity_bonus = 0.12 * max(0, matched_entity_count - 1)
            hop_penalty = 1.0 if info["best_hop"] == 0 else self.config.hop_decay ** info["best_hop"]
            relation_bonus = 0.16 * float(info["relation_match_score"])
            final_score = float(info["score"]) * hop_penalty + multi_entity_bonus + relation_bonus
            chunk_hits.append(
                {
                    "chunk_id": chunk_id,
                    "score": final_score,
                    "matched_entities": sorted(
                        info["matched_entities"],
                        key=lambda item: (item["hop"], -float(item.get("score") or 0.0)),
                    ),
                    "best_hop": info["best_hop"],
                    "multi_entity_bonus": multi_entity_bonus,
                    "relation_bonus": relation_bonus,
                }
            )
        chunk_hits.sort(key=lambda item: item["score"], reverse=True)

        relevant_relations = sorted(relevant_relation_scores.values(), key=lambda item: float(item["score"]), reverse=True)[:24]
        return chunk_hits, relevant_relations

    def _match_communities(
        self,
        query: str,
        *,
        expanded_entities: Sequence[Dict[str, Any]],
        seed_chunk_ids: Sequence[str],
    ) -> List[Dict[str, Any]]:
        expanded_ids = [entity["entity_id"] for entity in expanded_entities[: self.config.max_expanded_entities]]
        return self.graph_store.match_communities(
            query,
            entity_ids=expanded_ids,
            seed_chunk_ids=seed_chunk_ids,
            max_matches=self.config.max_community_hits,
        )

    def _collect_community_chunk_hits(
        self,
        community_hits: Sequence[Dict[str, Any]],
        expanded_entities: Sequence[Dict[str, Any]],
    ) -> List[Dict[str, Any]]:
        expanded_ids = {entity["entity_id"] for entity in expanded_entities}
        chunk_scores: Dict[str, Dict[str, Any]] = {}
        for community in community_hits:
            community_id = community.get("community_id")
            source_community = self.graph_store.get_community(community_id)
            if not source_community:
                continue
            member_ids = set(source_community.get("entity_ids") or [])
            support_count = len(expanded_ids & member_ids)
            representative_chunk_ids = {
                item.get("chunk_id")
                for item in source_community.get("representative_chunks") or []
                if item.get("chunk_id")
            }
            for chunk_id in source_community.get("chunk_ids") or []:
                boost = 1.0 if chunk_id in representative_chunk_ids else 0.82
                score = float(community.get("score") or 0.0) * boost * (1.0 + 0.08 * support_count)
                entry = chunk_scores.setdefault(
                    chunk_id,
                    {
                        "chunk_id": chunk_id,
                        "score": 0.0,
                        "matched_communities": [],
                        "community_support_count": 0,
                    },
                )
                entry["score"] += score
                entry["community_support_count"] = max(entry["community_support_count"], support_count)
                entry["matched_communities"].append(
                    {
                        "community_id": community_id,
                        "score": community.get("score"),
                        "summary": community.get("summary"),
                        "key_facts": community.get("key_facts") or [],
                    }
                )
        return sorted(chunk_scores.values(), key=lambda item: item["score"], reverse=True)

    def _name_query_overlap(self, name: str, query_norm: str) -> float:
        name_norm = normalize_entity_name(name)
        if not name_norm or not query_norm:
            return 0.0
        if name_norm in query_norm or query_norm in name_norm:
            shorter = min(len(name_norm), len(query_norm))
            longer = max(len(name_norm), len(query_norm))
            return shorter / max(1, longer)
        overlap = len(set(name_norm.lower()) & set(query_norm.lower()))
        return overlap / max(1, len(set(name_norm.lower())))

    def _relation_query_match(self, relation: str, relation_raw: str, query_norm: str) -> float:
        relation_terms = self.graph_store.relation_terms(relation, relation_raw)
        if not relation_terms:
            return 0.0
        query_tokens = set(re.findall(r"[a-z0-9_]+|[\u4e00-\u9fff]{1,4}", query_norm.lower()))
        if not query_tokens:
            return 0.0
        relation_token_set = set(relation_terms)
        return len(query_tokens & relation_token_set) / max(1, len(relation_token_set))

    def _query_needs_value_entities(self, query: str) -> bool:
        lowered = query.lower()
        if any(token in lowered for token in ("how many", "count", "number", "date", "time", "when")):
            return True
        return any(token in query for token in ("多少", "几", "数量", "人数", "日期", "时间", "何时"))
