from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Any, Dict, Iterable, List, Protocol, Sequence

import faiss

from .graph_retrieval import GraphRetrievalConfig, GraphRetriever
from .graph_store import GraphStore
from .vector_retrieval import DEFAULT_MODEL_NAME, semantic_search


@dataclass
class RetrievalResult:
    chunk_id: str
    text: str
    source_file: str | None
    segment_id: Any | None
    metadata: Dict[str, Any]
    score: float
    retrieval_source: str

    def to_legacy_dict(self) -> Dict[str, Any]:
        chunk: Dict[str, Any] = {
            "chunk_id": self.chunk_id,
            "text": self.text,
            "file_name": self.source_file,
            "source_segment_index": self.segment_id,
        }
        for key, value in self.metadata.items():
            chunk.setdefault(key, value)
        return {
            "score": float(self.score),
            "combined_score": float(self.score),
            "keyword_hits": int(self.metadata.get("keyword_hits", 0) or 0),
            "chunk": chunk,
            "retrieval_source": self.retrieval_source,
        }


class Retriever(Protocol):
    def retrieve(self, query: str, top_k: int, **kwargs: Any) -> List[RetrievalResult]:
        ...


def sparse_tokenize(text: str) -> List[str]:
    normalized = "".join(ch for ch in (text or "").strip().lower() if not ch.isspace())
    if not normalized:
        return []
    tokens: List[str] = []
    for n in (2, 3):
        if len(normalized) >= n:
            for idx in range(len(normalized) - n + 1):
                tokens.append(normalized[idx : idx + n])
    return tokens or [normalized]


class DenseRetriever:
    def __init__(
        self,
        *,
        index: faiss.Index,
        model_name: str = DEFAULT_MODEL_NAME,
        chunk_ids: List[str],
        all_chunks: List[Dict[str, Any]],
        retrieval_source: str = "dense",
    ) -> None:
        self.index = index
        self.model_name = model_name or DEFAULT_MODEL_NAME
        self.chunk_ids = chunk_ids
        self.all_chunks = all_chunks
        self.retrieval_source = retrieval_source

    def retrieve(self, query: str, top_k: int, **kwargs: Any) -> List[RetrievalResult]:
        if not (query or "").strip():
            return []
        raw_results = semantic_search(
            query=query,
            index=self.index,
            model_name=self.model_name,
            chunk_ids=self.chunk_ids,
            all_chunks=self.all_chunks,
            top_k=top_k,
            group_by_parent=bool(kwargs.get("group_by_parent", False)),
            parent_window=int(kwargs.get("parent_window", 1)),
            max_parent_chars=int(kwargs.get("max_parent_chars", 1800)),
        )
        results: List[RetrievalResult] = []
        for item in raw_results:
            chunk = (item or {}).get("chunk") or {}
            chunk_id = str(chunk.get("chunk_id") or "")
            if not chunk_id:
                continue
            metadata = dict(chunk)
            for key in ("chunk_id", "text", "file_name", "source_segment_index"):
                metadata.pop(key, None)
            results.append(
                RetrievalResult(
                    chunk_id=chunk_id,
                    text=(chunk.get("text") or "").strip(),
                    source_file=chunk.get("file_name"),
                    segment_id=chunk.get("source_segment_index"),
                    metadata=metadata,
                    score=float(item.get("combined_score") or item.get("score") or 0.0),
                    retrieval_source=self.retrieval_source,
                )
            )
        return results


class SparseRetriever:
    def __init__(self, chunks: Iterable[Dict[str, Any]]) -> None:
        self._docs: List[Dict[str, Any]] = []
        self._doc_tokens: List[List[str]] = []
        self._df: Dict[str, int] = {}
        self._avgdl = 0.0
        self._build_index(chunks)

    def _build_index(self, chunks: Iterable[Dict[str, Any]]) -> None:
        total_len = 0
        for chunk in chunks:
            text = (chunk.get("text") or "").strip()
            tokens = sparse_tokenize(text)
            if not tokens:
                continue
            self._docs.append(chunk)
            self._doc_tokens.append(tokens)
            total_len += len(tokens)
            for token in set(tokens):
                self._df[token] = self._df.get(token, 0) + 1
        if self._docs:
            self._avgdl = total_len / len(self._docs)

    def _score_doc(self, query_tokens: Sequence[str], doc_tokens: Sequence[str]) -> float:
        if not query_tokens or not doc_tokens or not self._docs:
            return 0.0
        k1 = 1.5
        b = 0.75
        frequencies: Dict[str, int] = {}
        for token in doc_tokens:
            frequencies[token] = frequencies.get(token, 0) + 1

        score = 0.0
        total_docs = len(self._docs)
        doc_len = len(doc_tokens)
        for token in query_tokens:
            df = self._df.get(token, 0)
            if df == 0:
                continue
            idf = math.log((total_docs - df + 0.5) / (df + 0.5) + 1.0)
            freq = frequencies.get(token, 0)
            if freq == 0:
                continue
            denom = freq + k1 * (1 - b + b * doc_len / (self._avgdl or 1.0))
            score += idf * (freq * (k1 + 1) / denom)
        return score

    def retrieve(self, query: str, top_k: int, **_: Any) -> List[RetrievalResult]:
        if not (query or "").strip() or not self._docs:
            return []
        query_tokens = sparse_tokenize(query)
        scored: List[tuple[float, int]] = []
        for doc_idx, doc_tokens in enumerate(self._doc_tokens):
            score = self._score_doc(query_tokens, doc_tokens)
            if score > 0:
                scored.append((score, doc_idx))
        scored.sort(key=lambda item: item[0], reverse=True)

        results: List[RetrievalResult] = []
        for score, doc_idx in scored[: max(1, top_k)]:
            chunk = self._docs[doc_idx]
            metadata = dict(chunk)
            for key in ("chunk_id", "text", "file_name", "source_segment_index"):
                metadata.pop(key, None)
            results.append(
                RetrievalResult(
                    chunk_id=str(chunk.get("chunk_id") or ""),
                    text=(chunk.get("text") or "").strip(),
                    source_file=chunk.get("file_name"),
                    segment_id=chunk.get("source_segment_index"),
                    metadata=metadata,
                    score=float(score),
                    retrieval_source="sparse",
                )
            )
        return results


class HybridRetriever:
    def __init__(self, dense_retriever: DenseRetriever, sparse_retriever: SparseRetriever, *, rrf_k: int = 60) -> None:
        self.dense_retriever = dense_retriever
        self.sparse_retriever = sparse_retriever
        self.rrf_k = max(1, int(rrf_k))

    def retrieve(self, query: str, top_k: int, **kwargs: Any) -> List[RetrievalResult]:
        if not (query or "").strip():
            return []
        dense_results = self.dense_retriever.retrieve(
            query=query,
            top_k=int(kwargs.get("dense_top_k", top_k)),
            group_by_parent=bool(kwargs.get("group_by_parent", False)),
        )
        sparse_results = self.sparse_retriever.retrieve(query, top_k=int(kwargs.get("sparse_top_k", top_k)))

        fusion: Dict[str, Dict[str, Any]] = {}
        for rank, result in enumerate(dense_results, start=1):
            info = fusion.setdefault(
                result.chunk_id,
                {
                    "base": result,
                    "fusion_score": 0.0,
                    "dense_rank": None,
                    "sparse_rank": None,
                    "dense_score": None,
                    "sparse_score": None,
                },
            )
            info["dense_rank"] = rank
            info["dense_score"] = float(result.score)
            info["fusion_score"] += 1.0 / (self.rrf_k + rank)

        for rank, result in enumerate(sparse_results, start=1):
            info = fusion.setdefault(
                result.chunk_id,
                {
                    "base": result,
                    "fusion_score": 0.0,
                    "dense_rank": None,
                    "sparse_rank": None,
                    "dense_score": None,
                    "sparse_score": None,
                },
            )
            if info.get("dense_rank") is None:
                info["base"] = result
            info["sparse_rank"] = rank
            info["sparse_score"] = float(result.score)
            info["fusion_score"] += 1.0 / (self.rrf_k + rank)

        merged: List[RetrievalResult] = []
        for info in fusion.values():
            base = info["base"]
            metadata = dict(base.metadata)
            metadata.update(
                {
                    "dense_rank": info.get("dense_rank"),
                    "sparse_rank": info.get("sparse_rank"),
                    "dense_score": info.get("dense_score"),
                    "sparse_score": info.get("sparse_score"),
                    "fusion_score": float(info["fusion_score"]),
                }
            )
            merged.append(
                RetrievalResult(
                    chunk_id=base.chunk_id,
                    text=base.text,
                    source_file=base.source_file,
                    segment_id=base.segment_id,
                    metadata=metadata,
                    score=float(info["fusion_score"]),
                    retrieval_source="hybrid",
                )
            )
        merged.sort(key=lambda item: item.score, reverse=True)
        return merged[: max(1, top_k)]


class HybridReranker:
    def rerank(self, query: str, candidates: List[RetrievalResult]) -> List[RetrievalResult]:
        if not (query or "").strip() or not candidates:
            return candidates
        query_tokens = set(sparse_tokenize(query))
        reranked: List[RetrievalResult] = []
        for candidate in candidates:
            candidate_tokens = set(sparse_tokenize(candidate.text))
            overlap = len(query_tokens & candidate_tokens)
            base_fusion_score = float(candidate.metadata.get("fusion_score", candidate.score))
            rerank_score = float(overlap) + 0.01 * base_fusion_score
            metadata = dict(candidate.metadata)
            metadata.update({"rerank_score": rerank_score, "rerank_base": "token_overlap"})
            reranked.append(
                RetrievalResult(
                    chunk_id=candidate.chunk_id,
                    text=candidate.text,
                    source_file=candidate.source_file,
                    segment_id=candidate.segment_id,
                    metadata=metadata,
                    score=rerank_score,
                    retrieval_source="hybrid_rerank",
                )
            )
        reranked.sort(key=lambda item: item.score, reverse=True)
        return reranked


class HybridRerankRetriever:
    def __init__(self, hybrid_retriever: HybridRetriever, reranker: HybridReranker | None = None) -> None:
        self.hybrid_retriever = hybrid_retriever
        self.reranker = reranker or HybridReranker()

    def retrieve(self, query: str, top_k: int, **kwargs: Any) -> List[RetrievalResult]:
        base_candidates = self.hybrid_retriever.retrieve(query, top_k=top_k, **kwargs)
        reranked = self.reranker.rerank(query, base_candidates)
        return reranked[: max(1, top_k)]


class GraphEnhancedRetriever:
    def __init__(
        self,
        *,
        base_retriever: Retriever,
        graph_store: GraphStore,
        all_chunks: Sequence[Dict[str, Any]],
        graph_retriever: GraphRetriever | None = None,
        mode_name: str = "graph_enhanced",
        community_enabled: bool = False,
    ) -> None:
        self.base_retriever = base_retriever
        self.graph_store = graph_store
        self.graph_retriever = graph_retriever or GraphRetriever(
            graph_store,
            config=GraphRetrievalConfig(enable_community_retrieval=community_enabled),
        )
        self.mode_name = mode_name
        self.community_enabled = community_enabled
        self.chunk_map = {str(chunk.get("chunk_id") or ""): chunk for chunk in all_chunks if chunk.get("chunk_id")}
        self.last_graph_result: Dict[str, Any] = {}

    def retrieve(self, query: str, top_k: int, **kwargs: Any) -> List[RetrievalResult]:
        if not (query or "").strip():
            self.last_graph_result = {}
            return []

        base_top_k = int(kwargs.get("base_top_k", max(top_k, kwargs.get("vector_top_k", top_k))))
        graph_top_k = int(kwargs.get("graph_top_k", max(top_k, kwargs.get("graph_candidate_k", top_k * 2))))
        community_top_k = int(kwargs.get("community_top_k", max(2, top_k)))
        vector_weight = float(kwargs.get("vector_weight", 0.82))
        graph_weight = float(kwargs.get("graph_weight", 0.18))
        community_weight = float(kwargs.get("community_weight", 0.14 if self.community_enabled else 0.0))

        graph_retriever = self.graph_retriever
        if any(
            key in kwargs
            for key in (
                "graph_max_hops",
                "graph_seed_entities",
                "graph_chunk_hits",
                "graph_community_enabled",
                "graph_community_hits",
            )
        ):
            graph_retriever = GraphRetriever(
                self.graph_store,
                config=replace(
                    self.graph_retriever.config,
                    max_hops=int(kwargs.get("graph_max_hops", self.graph_retriever.config.max_hops)),
                    max_seed_entities=int(kwargs.get("graph_seed_entities", self.graph_retriever.config.max_seed_entities)),
                    max_chunk_hits=int(kwargs.get("graph_chunk_hits", self.graph_retriever.config.max_chunk_hits)),
                    enable_community_retrieval=bool(
                        kwargs.get("graph_community_enabled", self.graph_retriever.config.enable_community_retrieval)
                    ),
                    max_community_hits=int(
                        kwargs.get("graph_community_hits", self.graph_retriever.config.max_community_hits)
                    ),
                ),
            )

        base_results = self.base_retriever.retrieve(query, top_k=base_top_k, **kwargs)
        vector_norm = _normalize_score_map({result.chunk_id: float(result.score) for result in base_results})

        graph_result = graph_retriever.retrieve(
            query,
            seed_chunk_ids=[result.chunk_id for result in base_results],
            seed_chunk_scores=vector_norm,
        )
        self.last_graph_result = graph_result

        graph_hits = graph_result.get("chunk_hits") or []
        graph_norm = _normalize_score_map({item["chunk_id"]: float(item["score"]) for item in graph_hits[:graph_top_k]})
        graph_hit_map = {item["chunk_id"]: item for item in graph_hits}

        community_hits = graph_result.get("community_chunk_hits") or []
        community_norm = _normalize_score_map(
            {item["chunk_id"]: float(item["score"]) for item in community_hits[:community_top_k]}
        )
        community_hit_map = {item["chunk_id"]: item for item in community_hits}

        candidates: Dict[str, Dict[str, Any]] = {}
        for result in base_results:
            candidates[result.chunk_id] = {
                "base_result": result,
                "vector_norm": vector_norm.get(result.chunk_id, 0.0),
                "graph_norm": graph_norm.get(result.chunk_id, 0.0),
                "community_norm": community_norm.get(result.chunk_id, 0.0),
                "graph_hit": graph_hit_map.get(result.chunk_id),
                "community_hit": community_hit_map.get(result.chunk_id),
            }

        for chunk_id, score in graph_norm.items():
            info = candidates.setdefault(
                chunk_id,
                {
                    "base_result": None,
                    "vector_norm": 0.0,
                    "graph_norm": 0.0,
                    "community_norm": 0.0,
                    "graph_hit": None,
                    "community_hit": None,
                },
            )
            info["graph_norm"] = score
            info["graph_hit"] = graph_hit_map.get(chunk_id)

        for chunk_id, score in community_norm.items():
            info = candidates.setdefault(
                chunk_id,
                {
                    "base_result": None,
                    "vector_norm": 0.0,
                    "graph_norm": 0.0,
                    "community_norm": 0.0,
                    "graph_hit": None,
                    "community_hit": None,
                },
            )
            info["community_norm"] = score
            info["community_hit"] = community_hit_map.get(chunk_id)

        merged_results: List[RetrievalResult] = []
        for chunk_id, info in candidates.items():
            base_result = info["base_result"]
            chunk = self.chunk_map.get(chunk_id)
            if base_result is None and chunk is None:
                continue
            if base_result is None and chunk is not None:
                metadata = dict(chunk)
                for key in ("chunk_id", "text", "file_name", "source_segment_index"):
                    metadata.pop(key, None)
                base_result = RetrievalResult(
                    chunk_id=chunk_id,
                    text=(chunk.get("text") or "").strip(),
                    source_file=chunk.get("file_name"),
                    segment_id=chunk.get("source_segment_index"),
                    metadata=metadata,
                    score=0.0,
                    retrieval_source="graph",
                )

            graph_hit = info.get("graph_hit") or {}
            community_hit = info.get("community_hit") or {}
            matched_entities = graph_hit.get("matched_entities") or []
            matched_communities = community_hit.get("matched_communities") or []
            entity_bonus = 0.08 * min(3, len(matched_entities))
            relation_bonus = min(0.2, 0.08 * float(graph_hit.get("relation_bonus", 0.0)))
            overlap_bonus = 0.08 if info["vector_norm"] > 0 and (info["graph_norm"] > 0 or info["community_norm"] > 0) else 0.0
            community_bonus = 0.07 * min(3, len(matched_communities)) + 0.03 * min(
                3, int(community_hit.get("community_support_count") or 0)
            )
            hop = int(graph_hit.get("best_hop", 0))
            hop_penalty = 1.0 if hop == 0 else 0.9 if hop == 1 else 0.8
            graph_component = graph_weight * float(info["graph_norm"]) * hop_penalty
            community_component = community_weight * float(info["community_norm"])
            graph_only_penalty = 0.0
            if info["vector_norm"] <= 0:
                graph_component *= 0.7
                community_component *= 0.6
                graph_only_penalty = 0.05
            final_score = (
                vector_weight * float(info["vector_norm"])
                + graph_component
                + community_component
                + entity_bonus
                + relation_bonus
                + overlap_bonus
                + community_bonus
                - graph_only_penalty
            )

            metadata = dict(base_result.metadata)
            metadata.update(
                {
                    "vector_score": float(base_result.score),
                    "vector_norm_score": float(info["vector_norm"]),
                    "graph_norm_score": float(info["graph_norm"]),
                    "community_norm_score": float(info["community_norm"]),
                    "graph_chunk_score": float(graph_hit.get("score", 0.0)),
                    "community_chunk_score": float(community_hit.get("score", 0.0)),
                    "graph_matched_entities": matched_entities,
                    "graph_best_hop": graph_hit.get("best_hop"),
                    "graph_relation_bonus": relation_bonus,
                    "community_hits": matched_communities,
                    "community_support_count": int(community_hit.get("community_support_count") or 0),
                    "fusion_entity_bonus": entity_bonus,
                    "fusion_overlap_bonus": overlap_bonus,
                    "fusion_community_bonus": community_bonus,
                    "fusion_graph_only_penalty": graph_only_penalty,
                    "fusion_strategy": "vector_norm + graph_norm + community_norm + entity_bonus + relation_bonus + overlap_bonus + community_bonus",
                }
            )
            merged_results.append(
                RetrievalResult(
                    chunk_id=base_result.chunk_id,
                    text=base_result.text,
                    source_file=base_result.source_file,
                    segment_id=base_result.segment_id,
                    metadata=metadata,
                    score=final_score,
                    retrieval_source=self.mode_name,
                )
            )

        merged_results.sort(key=lambda item: item.score, reverse=True)
        return merged_results[: max(1, top_k)]

    def get_last_graph_context(self, results: Sequence[RetrievalResult] | None = None) -> Dict[str, Any]:
        if not self.last_graph_result:
            return {}
        result = dict(self.last_graph_result)
        if results is None:
            selected_chunk_ids = {item["chunk_id"] for item in result.get("chunk_hits") or []}
        else:
            selected_chunk_ids = {item.chunk_id for item in results}

        selected_community_ids = set()
        for item in result.get("community_hits") or []:
            if set(item.get("chunk_ids") or []) & selected_chunk_ids:
                selected_community_ids.add(item.get("community_id"))
        if results:
            for retrieval_result in results:
                for community in retrieval_result.metadata.get("community_hits") or []:
                    if community.get("community_id"):
                        selected_community_ids.add(community["community_id"])

        result["supporting_chunks"] = [
            {
                "chunk_id": chunk_id,
                "file_name": self.chunk_map.get(chunk_id, {}).get("file_name"),
                "text_preview": (
                    self.chunk_map.get(chunk_id, {}).get("text_preview")
                    or self.chunk_map.get(chunk_id, {}).get("text")
                    or ""
                )[:160],
            }
            for chunk_id in list(selected_chunk_ids)[:12]
            if chunk_id in self.chunk_map
        ]
        result["relations"] = [
            relation for relation in (result.get("relations") or []) if relation.get("chunk_id") in selected_chunk_ids
        ][:12]
        result["communities"] = [
            self.graph_store.get_community(community_id)
            for community_id in list(selected_community_ids)[:6]
            if community_id and self.graph_store.get_community(community_id)
        ]
        result["community_summaries"] = {
            community_id: self.graph_store.community_summaries.get(community_id, {})
            for community_id in selected_community_ids
            if community_id in self.graph_store.community_summaries
        }
        return result


def create_standard_retrievers(
    *,
    index: faiss.Index,
    model_name: str,
    chunk_ids: List[str],
    all_chunks: List[Dict[str, Any]],
) -> Dict[str, Retriever]:
    dense = DenseRetriever(
        index=index,
        model_name=model_name,
        chunk_ids=chunk_ids,
        all_chunks=all_chunks,
        retrieval_source="vector_only",
    )
    sparse = SparseRetriever(all_chunks)
    hybrid = HybridRetriever(dense, sparse)
    hybrid_rerank = HybridRerankRetriever(hybrid)
    return {
        "vector_only": dense,
        "pure_vector": dense,
        "dense": dense,
        "sparse": sparse,
        "hybrid": hybrid,
        "hybrid_rerank": hybrid_rerank,
    }


def build_retriever(
    mode: str,
    *,
    index: faiss.Index,
    model_name: str,
    chunk_ids: List[str],
    all_chunks: List[Dict[str, Any]],
    graph_store: GraphStore | None = None,
) -> Retriever:
    standard = create_standard_retrievers(
        index=index,
        model_name=model_name,
        chunk_ids=chunk_ids,
        all_chunks=all_chunks,
    )
    if mode in standard:
        return standard[mode]
    if mode == "graph_enhanced":
        if graph_store is None:
            raise ValueError("graph_store is required when mode='graph_enhanced'")
        return GraphEnhancedRetriever(
            base_retriever=standard["vector_only"],
            graph_store=graph_store,
            all_chunks=all_chunks,
            mode_name="graph_enhanced",
            community_enabled=False,
        )
    if mode in {"graph_enhanced_llm_community", "light_graph_rag"}:
        if graph_store is None:
            raise ValueError("graph_store is required when mode='graph_enhanced_llm_community'")
        return GraphEnhancedRetriever(
            base_retriever=standard["vector_only"],
            graph_store=graph_store,
            all_chunks=all_chunks,
            mode_name="graph_enhanced_llm_community",
            community_enabled=True,
        )
    raise ValueError(f"Unsupported retrieval mode: {mode}")


def _normalize_score_map(scores: Dict[str, float]) -> Dict[str, float]:
    if not scores:
        return {}
    values = list(scores.values())
    min_score = min(values)
    max_score = max(values)
    if math.isclose(min_score, max_score):
        return {key: 1.0 if value > 0 else 0.0 for key, value in scores.items()}
    span = max_score - min_score
    return {key: (value - min_score) / span for key, value in scores.items()}
