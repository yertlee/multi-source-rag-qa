from __future__ import annotations

import json
import re
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence

from .entity_extraction import infer_entity_type, is_number_like, is_time_like, normalize_entity_name
from .generic_graph_pipeline import build_candidate_results, build_generic_weak_extractions
from .graph_normalization import GraphNormalizationConfig, merge_graph_extractions


TOKEN_PATTERN = re.compile(r"[a-z0-9_]+|[\u4e00-\u9fff]{1,4}", re.IGNORECASE)


class GraphStore:
    def __init__(self, payload: Dict[str, Any]) -> None:
        self.payload = payload
        self.session_name = payload.get("session_name") or ""
        self.entities: List[Dict[str, Any]] = list(payload.get("entities") or [])
        self.relations: List[Dict[str, Any]] = list(payload.get("relations") or [])
        self.attributes: List[Dict[str, Any]] = list(payload.get("attributes") or [])
        self.events: List[Dict[str, Any]] = list(payload.get("events") or [])
        self.rejected_relations: List[Dict[str, Any]] = list(payload.get("rejected_relations") or [])
        self.rejected_attributes: List[Dict[str, Any]] = list(payload.get("rejected_attributes") or [])
        self.rejected_events: List[Dict[str, Any]] = list(payload.get("rejected_events") or [])
        self.chunk_entity_map: Dict[str, List[str]] = dict(payload.get("chunk_entity_map") or {})
        self.entity_to_chunks: Dict[str, List[str]] = dict(payload.get("entity_to_chunks") or {})
        self.adjacency: Dict[str, List[Dict[str, Any]]] = dict(payload.get("adjacency") or {})
        self.entity_alias_map: Dict[str, List[str]] = dict(payload.get("entity_alias_map") or {})
        self.relation_schema_stats: Dict[str, int] = dict(payload.get("relation_schema_stats") or {})
        self.communities: List[Dict[str, Any]] = list(payload.get("communities") or [])
        self.community_membership: Dict[str, List[str]] = dict(payload.get("community_membership") or {})
        self.community_to_chunks: Dict[str, List[str]] = dict(payload.get("community_to_chunks") or {})
        self.chunk_to_communities: Dict[str, List[str]] = dict(payload.get("chunk_to_communities") or {})
        self.community_summaries: Dict[str, Dict[str, Any]] = dict(payload.get("community_summaries") or {})
        self.extraction_meta: Dict[str, Any] = dict(payload.get("extraction_meta") or {})
        self.verifier_meta: Dict[str, Any] = dict(payload.get("verifier_meta") or {})
        self.build_config: Dict[str, Any] = dict(payload.get("build_config") or {})

        self.entities_by_id: Dict[str, Dict[str, Any]] = {
            entity["entity_id"]: entity for entity in self.entities if entity.get("entity_id")
        }
        self.entities_by_name: Dict[str, Dict[str, Any]] = {
            normalize_entity_name(entity.get("name") or ""): entity
            for entity in self.entities
            if entity.get("name")
        }
        self.relations_by_id: Dict[str, Dict[str, Any]] = {
            relation["relation_id"]: relation for relation in self.relations if relation.get("relation_id")
        }
        self.communities_by_id: Dict[str, Dict[str, Any]] = {
            community["community_id"]: community for community in self.communities if community.get("community_id")
        }

        self.alias_to_entity_ids: Dict[str, List[str]] = {}
        for alias, entity_ids in (self.entity_alias_map or {}).items():
            normalized_alias = normalize_entity_name(alias)
            if normalized_alias:
                self.alias_to_entity_ids[normalized_alias] = list(entity_ids)
        for entity in self.entities:
            entity_id = entity.get("entity_id")
            if not entity_id:
                continue
            aliases = set(entity.get("aliases") or []) | {entity.get("name") or ""}
            for alias in aliases:
                key = normalize_entity_name(alias)
                if not key:
                    continue
                self.alias_to_entity_ids.setdefault(key, [])
                if entity_id not in self.alias_to_entity_ids[key]:
                    self.alias_to_entity_ids[key].append(entity_id)

        self.reverse_adjacency: Dict[str, List[Dict[str, Any]]] = {}
        for source_id, neighbors in self.adjacency.items():
            for edge in neighbors:
                target_id = edge.get("target")
                if not target_id:
                    continue
                self.reverse_adjacency.setdefault(target_id, []).append(
                    {
                        "relation": edge.get("relation"),
                        "relation_raw": edge.get("relation_raw"),
                        "target": source_id,
                        "target_name": self.entities_by_id.get(source_id, {}).get("name"),
                        "chunk_id": edge.get("chunk_id"),
                        "source_doc": edge.get("source_doc"),
                        "evidence": edge.get("evidence"),
                        "confidence": edge.get("confidence"),
                        "sources": edge.get("sources") or [],
                        "verification_status": edge.get("verification_status"),
                        "verification_confidence": edge.get("verification_confidence"),
                        "direction": "incoming",
                    }
                )

    @classmethod
    def build(cls, *, session_name: str, chunks: Sequence[Dict[str, Any]]) -> "GraphStore":
        candidate_results = build_candidate_results(chunks)
        weak_results = build_generic_weak_extractions(chunks, candidate_results)
        payload = merge_graph_extractions(
            session_name=session_name,
            chunks=chunks,
            primary_results=weak_results,
            support_results=[],
            adapter_results=[],
            config=GraphNormalizationConfig(
                domain_adapter="none",
                extraction_strategy="degraded_generic_weak_graph",
                build_mode="degraded_generic_weak_fallback",
            ),
        )
        payload["build_config"] = {
            "extractor": "degraded_generic_weak_graph",
            "requested_extractor": "generic_weak_graph",
            "build_mode": "degraded_generic_weak_fallback",
            "domain_adapter": "none",
            "total_chunks": len(chunks),
        }
        payload["extraction_meta"]["extraction_strategy"] = "degraded_generic_weak_graph"
        payload["extraction_meta"]["fallback_triggered"] = True
        return cls(payload)

    @classmethod
    def load(cls, path: str | Path) -> "GraphStore":
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(payload)

    def save(self, path: str | Path) -> None:
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(self.payload, ensure_ascii=False, indent=2), encoding="utf-8")

    def stats(self) -> Dict[str, Any]:
        return dict(self.payload.get("stats") or {})

    def get_entity(self, entity_id: str) -> Dict[str, Any] | None:
        return self.entities_by_id.get(entity_id)

    def get_entity_by_name(self, name: str) -> Dict[str, Any] | None:
        return self.entities_by_name.get(normalize_entity_name(name))

    def get_chunk_entities(self, chunk_id: str) -> List[Dict[str, Any]]:
        return [
            self.entities_by_id[entity_id]
            for entity_id in self.chunk_entity_map.get(chunk_id) or []
            if entity_id in self.entities_by_id
        ]

    def get_entity_chunks(self, entity_id: str) -> List[str]:
        return list(self.entity_to_chunks.get(entity_id) or [])

    def get_neighbors(self, entity_id: str, *, direction: str = "both") -> List[Dict[str, Any]]:
        neighbors: List[Dict[str, Any]] = []
        if direction in {"both", "outgoing"}:
            for edge in self.adjacency.get(entity_id) or []:
                item = dict(edge)
                item["direction"] = "outgoing"
                neighbors.append(item)
        if direction in {"both", "incoming"}:
            neighbors.extend(self.reverse_adjacency.get(entity_id) or [])
        return neighbors

    def relation_terms(self, relation_name: str | None, relation_raw: str | None = None) -> List[str]:
        text = " ".join(item for item in [relation_name or "", relation_raw or ""] if item)
        normalized = normalize_entity_name(text).lower().replace("-", "_").replace(" ", "_")
        return [token for token in TOKEN_PATTERN.findall(normalized) if token]

    def match_entities(
        self,
        candidate: str,
        *,
        min_score: float = 0.62,
        max_matches: int = 5,
        allow_values: bool = False,
    ) -> List[Dict[str, Any]]:
        query = normalize_entity_name(candidate)
        if not query:
            return []
        query_type = infer_entity_type(query)
        if not allow_values and query_type in {"number", "time"}:
            return []

        scored: Dict[str, float] = {}
        for entity_id in self.alias_to_entity_ids.get(query, []):
            entity = self.entities_by_id.get(entity_id)
            if not entity or (not allow_values and entity.get("type") in {"number", "time"}):
                continue
            scored[entity_id] = max(scored.get(entity_id, 0.0), 1.0)

        for alias, entity_ids in self.alias_to_entity_ids.items():
            score = self._match_score(query, alias)
            if score < min_score:
                continue
            for entity_id in entity_ids:
                entity = self.entities_by_id.get(entity_id)
                if not entity or (not allow_values and entity.get("type") in {"number", "time"}):
                    continue
                scored[entity_id] = max(scored.get(entity_id, 0.0), score)

        ranked = sorted(scored.items(), key=lambda item: item[1], reverse=True)[:max_matches]
        return [
            {
                "entity_id": entity_id,
                "name": self.entities_by_id[entity_id].get("name"),
                "type": self.entities_by_id[entity_id].get("type"),
                "score": float(score),
                "sources": self.entities_by_id[entity_id].get("sources") or [],
            }
            for entity_id, score in ranked
            if entity_id in self.entities_by_id
        ]

    def search_entities_by_query(
        self,
        query: str,
        *,
        min_score: float = 0.7,
        max_matches: int = 8,
        allow_values: bool = False,
    ) -> List[Dict[str, Any]]:
        query_norm = normalize_entity_name(query)
        if not query_norm:
            return []

        scored: Dict[str, float] = {}
        for entity in self.entities:
            if not allow_values and entity.get("type") in {"number", "time"}:
                continue
            name = normalize_entity_name(entity.get("name") or "")
            if not name:
                continue
            score = self._match_score(query_norm, name)
            if score >= min_score:
                scored[entity["entity_id"]] = max(scored.get(entity["entity_id"], 0.0), score)

        ranked = sorted(scored.items(), key=lambda item: item[1], reverse=True)[:max_matches]
        return [
            {
                "entity_id": entity_id,
                "name": self.entities_by_id[entity_id].get("name"),
                "type": self.entities_by_id[entity_id].get("type"),
                "score": score,
                "sources": self.entities_by_id[entity_id].get("sources") or [],
            }
            for entity_id, score in ranked
            if entity_id in self.entities_by_id
        ]

    def get_relations_for_entity_ids(
        self,
        entity_ids: Iterable[str],
        *,
        max_relations: int = 24,
    ) -> List[Dict[str, Any]]:
        entity_id_set = set(entity_ids)
        relations = [
            relation
            for relation in self.relations
            if relation.get("head_id") in entity_id_set or relation.get("tail_id") in entity_id_set
        ]
        relations.sort(
            key=lambda item: (
                -(float(item.get("confidence") or 0.0)),
                item.get("head") or "",
                item.get("relation") or "",
                item.get("tail") or "",
            )
        )
        return relations[:max_relations]

    def get_community(self, community_id: str) -> Dict[str, Any] | None:
        return self.communities_by_id.get(community_id)

    def get_entity_communities(self, entity_id: str) -> List[Dict[str, Any]]:
        return [
            self.communities_by_id[community_id]
            for community_id in self.community_membership.get(entity_id) or []
            if community_id in self.communities_by_id
        ]

    def get_chunk_communities(self, chunk_id: str) -> List[Dict[str, Any]]:
        return [
            self.communities_by_id[community_id]
            for community_id in self.chunk_to_communities.get(chunk_id) or []
            if community_id in self.communities_by_id
        ]

    def get_community_chunks(self, community_id: str) -> List[str]:
        return list(self.community_to_chunks.get(community_id) or [])

    def get_community_relations(self, community_id: str, *, max_relations: int = 12) -> List[Dict[str, Any]]:
        community = self.communities_by_id.get(community_id) or {}
        relation_ids = set(community.get("relation_ids") or [])
        if relation_ids:
            relations = [self.relations_by_id[relation_id] for relation_id in relation_ids if relation_id in self.relations_by_id]
        else:
            member_ids = set(community.get("entity_ids") or [])
            relations = [
                relation
                for relation in self.relations
                if relation.get("head_id") in member_ids and relation.get("tail_id") in member_ids
            ]
        return relations[:max_relations]

    def match_communities(
        self,
        query: str,
        *,
        entity_ids: Sequence[str] | None = None,
        seed_chunk_ids: Sequence[str] | None = None,
        max_matches: int = 6,
    ) -> List[Dict[str, Any]]:
        query_norm = normalize_entity_name(query)
        entity_ids = list(entity_ids or [])
        seed_chunk_ids = list(seed_chunk_ids or [])
        if not query_norm and not entity_ids and not seed_chunk_ids:
            return []

        scored: List[Dict[str, Any]] = []
        for community in self.communities:
            community_id = community.get("community_id")
            if not community_id:
                continue
            entity_overlap = len(set(entity_ids) & set(community.get("entity_ids") or []))
            chunk_overlap = len(set(seed_chunk_ids) & set(community.get("chunk_ids") or []))
            lexical_text = " ".join(
                [
                    community.get("summary") or "",
                    community.get("community_summary") or "",
                    " ".join(community.get("key_facts") or []),
                    " ".join(community.get("keywords") or []),
                    " ".join(community.get("entity_names") or []),
                    " ".join(community.get("representative_relations") or []),
                ]
            )
            lexical_score = self._match_score(query_norm, normalize_entity_name(lexical_text)) if query_norm else 0.0

            relation_match = 0.0
            for relation in community.get("representative_relation_details") or community.get("representative_relations") or []:
                if isinstance(relation, dict):
                    terms = self.relation_terms(relation.get("relation"), relation.get("relation_raw"))
                else:
                    terms = self.relation_terms(str(relation))
                relation_match = max(relation_match, self._term_overlap_score(query_norm, terms))

            score = 0.42 * lexical_score + 0.28 * min(entity_overlap, 3) + 0.18 * min(chunk_overlap, 3) + 0.12 * relation_match
            if score <= 0:
                continue
            scored.append(
                {
                    "community_id": community_id,
                    "score": float(score),
                    "summary": community.get("summary") or community.get("community_summary") or "",
                    "key_facts": community.get("key_facts") or [],
                    "entity_names": community.get("entity_names") or [],
                    "chunk_ids": community.get("chunk_ids") or [],
                    "entity_overlap": entity_overlap,
                    "chunk_overlap": chunk_overlap,
                    "representative_relations": community.get("representative_relation_details") or community.get("representative_relations") or [],
                }
            )

        scored.sort(key=lambda item: item["score"], reverse=True)
        return scored[:max_matches]

    def _match_score(self, query: str, candidate: str) -> float:
        if not query or not candidate:
            return 0.0
        if query == candidate:
            return 1.0
        if query in candidate or candidate in query:
            shorter = min(len(query), len(candidate))
            longer = max(len(query), len(candidate))
            return 0.78 + 0.22 * (shorter / max(1, longer))

        overlap = len(set(query) & set(candidate))
        overlap_score = overlap / max(1, min(len(query), len(candidate)))
        ratio = SequenceMatcher(a=query, b=candidate).ratio()
        return max(ratio, overlap_score * 0.92)

    def _term_overlap_score(self, query: str, terms: Sequence[str]) -> float:
        if not query or not terms:
            return 0.0
        query_tokens = set(TOKEN_PATTERN.findall(query.lower()))
        if not query_tokens:
            return 0.0
        best = 0.0
        for term in terms:
            term_tokens = set(TOKEN_PATTERN.findall((term or "").lower()))
            if not term_tokens:
                continue
            best = max(best, len(query_tokens & term_tokens) / max(1, len(term_tokens)))
        return best
