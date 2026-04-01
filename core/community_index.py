from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Sequence, Set

try:
    import networkx as nx
except Exception:  # noqa: BLE001
    nx = None


@dataclass
class CommunityIndexConfig:
    enabled: bool = True
    min_community_size: int = 2
    max_representative_entities: int = 6
    max_representative_relations: int = 8
    max_representative_chunks: int = 4


class CommunityIndexBuilder:
    def __init__(self, config: CommunityIndexConfig | None = None) -> None:
        self.config = config or CommunityIndexConfig()

    def build(self, payload: Dict[str, Any], *, chunks: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
        if not self.config.enabled:
            payload = dict(payload)
            payload.setdefault("communities", [])
            payload.setdefault("community_membership", {})
            payload.setdefault("community_to_chunks", {})
            payload.setdefault("chunk_to_communities", {})
            payload.setdefault("community_summaries", {})
            payload.setdefault("stats", {})
            payload["stats"]["total_communities"] = 0
            return payload

        chunk_map = {str(chunk.get("chunk_id") or ""): chunk for chunk in chunks if chunk.get("chunk_id")}
        entity_lookup = {
            entity.get("entity_id"): entity for entity in payload.get("entities") or [] if entity.get("entity_id")
        }
        relations = [
            relation
            for relation in (payload.get("relations") or [])
            if relation.get("verification_status") in {None, "SUPPORTED"}
        ]

        communities = self._detect_communities(entity_lookup=entity_lookup, relations=relations)
        enriched: List[Dict[str, Any]] = []
        community_membership: Dict[str, List[str]] = {}
        community_to_chunks: Dict[str, List[str]] = {}
        chunk_to_communities: Dict[str, List[str]] = {}
        community_summaries: Dict[str, Dict[str, Any]] = {}

        for idx, member_ids in enumerate(communities, start=1):
            community_id = f"community_{idx:03d}"
            community = self._build_one_community(
                community_id=community_id,
                member_ids=member_ids,
                entity_lookup=entity_lookup,
                relations=relations,
                chunk_map=chunk_map,
            )
            enriched.append(community)
            community_to_chunks[community_id] = community["chunk_ids"]
            community_summaries[community_id] = {
                "community_label": community.get("community_label") or "",
                "community_summary": community.get("community_summary") or "",
                "summary": community.get("summary") or "",
                "key_facts": community.get("key_facts") or [],
                "uncertainties": community.get("uncertainties") or [],
                "keywords": community.get("keywords") or [],
            }
            for entity_id in community["entity_ids"]:
                community_membership.setdefault(entity_id, []).append(community_id)
            for chunk_id in community["chunk_ids"]:
                chunk_to_communities.setdefault(chunk_id, []).append(community_id)

        payload = dict(payload)
        payload["communities"] = enriched
        payload["community_membership"] = community_membership
        payload["community_to_chunks"] = community_to_chunks
        payload["chunk_to_communities"] = chunk_to_communities
        payload["community_summaries"] = community_summaries
        payload.setdefault("stats", {})
        payload["stats"]["total_communities"] = len(enriched)
        return payload

    def _detect_communities(
        self,
        *,
        entity_lookup: Dict[str, Dict[str, Any]],
        relations: Sequence[Dict[str, Any]],
    ) -> List[Set[str]]:
        if not entity_lookup:
            return []

        if nx is None:
            return self._fallback_components(entity_lookup=entity_lookup, relations=relations)

        graph = nx.Graph()
        for entity_id in entity_lookup:
            graph.add_node(entity_id)
        for relation in relations:
            head_id = relation.get("head_id")
            tail_id = relation.get("tail_id")
            if not head_id or not tail_id:
                continue
            weight = float(relation.get("verification_confidence") or relation.get("confidence") or 0.6)
            if graph.has_edge(head_id, tail_id):
                graph[head_id][tail_id]["weight"] += weight
            else:
                graph.add_edge(head_id, tail_id, weight=weight)

        if graph.number_of_edges() == 0:
            return [{entity_id} for entity_id in entity_lookup]

        try:
            candidate_sets = list(nx.algorithms.community.greedy_modularity_communities(graph, weight="weight"))
        except Exception:  # noqa: BLE001
            candidate_sets = list(nx.connected_components(graph))

        covered = set().union(*candidate_sets) if candidate_sets else set()
        for entity_id in entity_lookup:
            if entity_id not in covered:
                candidate_sets.append({entity_id})

        ordered = sorted((set(item) for item in candidate_sets), key=lambda item: (-len(item), sorted(item)))
        return ordered

    def _fallback_components(
        self,
        *,
        entity_lookup: Dict[str, Dict[str, Any]],
        relations: Sequence[Dict[str, Any]],
    ) -> List[Set[str]]:
        adjacency: Dict[str, Set[str]] = {entity_id: set() for entity_id in entity_lookup}
        for relation in relations:
            head_id = relation.get("head_id")
            tail_id = relation.get("tail_id")
            if not head_id or not tail_id:
                continue
            adjacency.setdefault(head_id, set()).add(tail_id)
            adjacency.setdefault(tail_id, set()).add(head_id)

        seen: Set[str] = set()
        components: List[Set[str]] = []
        for entity_id in entity_lookup:
            if entity_id in seen:
                continue
            stack = [entity_id]
            component: Set[str] = set()
            while stack:
                current = stack.pop()
                if current in seen:
                    continue
                seen.add(current)
                component.add(current)
                stack.extend(adjacency.get(current) or [])
            components.append(component)
        return components

    def _build_one_community(
        self,
        *,
        community_id: str,
        member_ids: Set[str],
        entity_lookup: Dict[str, Dict[str, Any]],
        relations: Sequence[Dict[str, Any]],
        chunk_map: Dict[str, Dict[str, Any]],
    ) -> Dict[str, Any]:
        members = [entity_lookup[entity_id] for entity_id in member_ids if entity_id in entity_lookup]
        member_names = [member.get("name") for member in members if member.get("name")]

        community_relations = [
            relation
            for relation in relations
            if relation.get("head_id") in member_ids and relation.get("tail_id") in member_ids
        ]
        community_relations.sort(
            key=lambda relation: (
                -float(relation.get("verification_confidence") or relation.get("confidence") or 0.0),
                relation.get("relation") or "",
            )
        )

        chunk_ids = set()
        for member in members:
            chunk_ids.update(member.get("chunk_ids") or [])
        for relation in community_relations:
            if relation.get("chunk_id"):
                chunk_ids.add(str(relation["chunk_id"]))

        representative_entities = self._rank_entities(members, community_relations)[: self.config.max_representative_entities]
        representative_relations = community_relations[: self.config.max_representative_relations]
        representative_chunks = self._rank_chunks(
            chunk_ids=chunk_ids,
            member_names=member_names,
            relations=representative_relations,
            chunk_map=chunk_map,
        )[: self.config.max_representative_chunks]

        representative_relation_details = [
            {
                "head": relation.get("head"),
                "relation": relation.get("relation"),
                "relation_raw": relation.get("relation_raw"),
                "tail": relation.get("tail"),
                "chunk_id": relation.get("chunk_id"),
                "verification_status": relation.get("verification_status"),
            }
            for relation in representative_relations
        ]
        representative_relation_text = [
            f"{relation.get('head')} --{relation.get('relation')}--> {relation.get('tail')}"
            for relation in representative_relations[:4]
        ]
        key_facts = list(representative_relation_text)

        uncertainties: List[str] = []
        if any(float(relation.get("verification_confidence") or relation.get("confidence") or 0.0) < 0.65 for relation in representative_relations[:4]):
            uncertainties.append("Some retained facts rely on limited in-chunk evidence and should be checked against source text.")
        if len(representative_chunks) <= 1:
            uncertainties.append("Evidence is concentrated in very few chunks, so cross-chunk grounding is limited.")

        community_label = self._build_label(representative_entities, representative_relations)
        community_summary = self._build_summary(
            members=representative_entities,
            relations=representative_relations,
            chunks=representative_chunks,
        )
        keywords = self._build_keywords(
            members=representative_entities,
            relations=representative_relations,
            key_facts=key_facts,
        )

        return {
            "community_id": community_id,
            "community_label": community_label,
            "community_summary": community_summary,
            "summary": community_summary,
            "entity_ids": sorted(member_ids),
            "entity_names": member_names,
            "relation_ids": [relation.get("relation_id") for relation in representative_relations if relation.get("relation_id")],
            "chunk_ids": sorted(chunk_ids),
            "size": len(member_ids),
            "relation_count": len(community_relations),
            "key_facts": key_facts,
            "uncertainties": uncertainties[:3],
            "keywords": keywords,
            "representative_entities": [
                {
                    "entity_id": entity.get("entity_id"),
                    "name": entity.get("name"),
                    "type": entity.get("type"),
                    "confidence": entity.get("confidence"),
                }
                for entity in representative_entities
            ],
            "representative_relations": representative_relation_text,
            "representative_relation_details": representative_relation_details,
            "representative_chunks": representative_chunks,
            "source_docs": sorted({chunk.get("file_name") for chunk in representative_chunks if chunk.get("file_name")}),
        }

    def _rank_entities(
        self,
        members: Sequence[Dict[str, Any]],
        relations: Sequence[Dict[str, Any]],
    ) -> List[Dict[str, Any]]:
        degree: Dict[str, float] = {}
        for relation in relations:
            head_id = relation.get("head_id")
            tail_id = relation.get("tail_id")
            weight = float(relation.get("verification_confidence") or relation.get("confidence") or 0.6)
            if head_id:
                degree[head_id] = degree.get(head_id, 0.0) + weight
            if tail_id:
                degree[tail_id] = degree.get(tail_id, 0.0) + weight
        return sorted(
            members,
            key=lambda entity: (
                -degree.get(entity.get("entity_id"), 0.0),
                -(len(entity.get("chunk_ids") or [])),
                -(float(entity.get("confidence") or 0.0)),
                entity.get("name") or "",
            ),
        )

    def _rank_chunks(
        self,
        *,
        chunk_ids: Iterable[str],
        member_names: Sequence[str],
        relations: Sequence[Dict[str, Any]],
        chunk_map: Dict[str, Dict[str, Any]],
    ) -> List[Dict[str, Any]]:
        relation_by_chunk: Dict[str, int] = {}
        for relation in relations:
            chunk_id = str(relation.get("chunk_id") or "")
            if chunk_id:
                relation_by_chunk[chunk_id] = relation_by_chunk.get(chunk_id, 0) + 1

        ranked: List[tuple[float, Dict[str, Any]]] = []
        for chunk_id in chunk_ids:
            chunk = chunk_map.get(chunk_id)
            if not chunk:
                continue
            text = (chunk.get("text") or "")
            entity_hits = sum(1 for name in member_names if name and name in text)
            relation_hits = relation_by_chunk.get(chunk_id, 0)
            score = 1.2 * entity_hits + 1.8 * relation_hits + min(len(text), 400) / 1000
            ranked.append(
                (
                    score,
                    {
                        "chunk_id": chunk_id,
                        "file_name": chunk.get("file_name"),
                        "text_preview": (chunk.get("text_preview") or text)[:180],
                        "score": round(score, 4),
                    },
                )
            )
        ranked.sort(key=lambda item: item[0], reverse=True)
        return [item[1] for item in ranked]

    def _build_label(
        self,
        members: Sequence[Dict[str, Any]],
        relations: Sequence[Dict[str, Any]],
    ) -> str:
        member_names = [member.get("name") for member in members[:3] if member.get("name")]
        relation_names = [relation.get("relation") for relation in relations[:2] if relation.get("relation")]
        if member_names and relation_names:
            return f"{', '.join(member_names)} around {', '.join(relation_names)}"
        if member_names:
            return ", ".join(member_names)
        return "Generic evidence cluster"

    def _build_summary(
        self,
        *,
        members: Sequence[Dict[str, Any]],
        relations: Sequence[Dict[str, Any]],
        chunks: Sequence[Dict[str, Any]],
    ) -> str:
        member_names = [member.get("name") for member in members[:4] if member.get("name")]
        relation_texts = [f"{relation.get('head')}->{relation.get('relation')}->{relation.get('tail')}" for relation in relations[:3]]
        chunk_files = [chunk.get("file_name") for chunk in chunks[:2] if chunk.get("file_name")]

        parts: List[str] = []
        if member_names:
            parts.append("This community centers on " + ", ".join(member_names) + ".")
        if relation_texts:
            parts.append(" Verified links include " + "; ".join(relation_texts) + ".")
        if chunk_files:
            parts.append(" Main evidence comes from " + ", ".join(chunk_files) + ".")
        return "".join(parts)[:320]

    def _build_keywords(
        self,
        *,
        members: Sequence[Dict[str, Any]],
        relations: Sequence[Dict[str, Any]],
        key_facts: Sequence[str],
    ) -> List[str]:
        terms: List[str] = []
        for member in members[:6]:
            if member.get("name"):
                terms.append(str(member["name"]))
        for relation in relations[:6]:
            if relation.get("relation"):
                terms.append(str(relation["relation"]))
        terms.extend(key_facts[:4])
        seen = set()
        ordered: List[str] = []
        for item in terms:
            if item and item not in seen:
                seen.add(item)
                ordered.append(item)
        return ordered[:12]
