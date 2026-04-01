from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any, Dict, List, Sequence

from .chunk_processing import chunk_segments, save_chunks_json
from .community_index import CommunityIndexBuilder, CommunityIndexConfig
from .document_processing import parse_documents, save_parsed_metadata_json
from .generic_graph_pipeline import build_candidate_results, build_generic_weak_extractions
from .graph_normalization import GraphNormalizationConfig, merge_graph_extractions
from .graph_store import GraphStore
from .graph_verifier import GraphVerifier, GraphVerifierConfig
from .llm_graph_extraction import DEFAULT_EXTRACTION_MODEL, LLMGraphExtractionConfig, LLMGraphExtractor
from .vector_retrieval import DEFAULT_MODEL_NAME, build_faiss_index, save_faiss_index, save_index_metadata


LLM_SUCCESS_CHUNK_RATIO_THRESHOLD = 0.5


def sanitize_session_name(name: str) -> str:
    safe = "".join(ch if (ch.isalnum() or ch in {"_", "-"}) else "_" for ch in (name or "").strip())
    return safe or "default_session"


def get_vectorstore_key(session_name: str) -> str:
    digest = hashlib.md5(session_name.encode("utf-8")).hexdigest()[:12]
    return f"vs_{digest}"


def build_session_knowledge_base(
    *,
    session_name: str,
    uploaded_docs: List[Dict[str, Any]],
    chunk_size: int,
    chunk_overlap: int,
    embedding_model: str = DEFAULT_MODEL_NAME,
    build_graph: bool = True,
    graph_extraction_strategy: str = "generic_llm_primary",
    domain_adapter: str = "none",
    enable_legacy_rule_backbone: bool = False,
    enable_graph_llm_extraction: bool = True,
    graph_extraction_model: str = DEFAULT_EXTRACTION_MODEL,
    enable_graph_verifier: bool = True,
    enable_graph_verifier_llm: bool = False,
    enable_community_index: bool = True,
) -> Dict[str, Any]:
    if not uploaded_docs:
        raise ValueError("No uploaded documents were provided for indexing.")

    safe_session_name = sanitize_session_name(session_name)
    metadata_dir = Path("data") / "metadata" / safe_session_name
    graph_dir = Path("data") / "graphs" / safe_session_name

    file_metas, segments = parse_documents(uploaded_docs)
    metadata_path = metadata_dir / "parsed_docs.json"
    save_parsed_metadata_json(
        output_path=metadata_path,
        session_name=session_name,
        file_metadatas=file_metas,
        segments=segments,
    )

    chunk_result = chunk_segments(
        segments=segments,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    chunks = chunk_result["chunks"]
    effective_chunk_size = chunk_result["chunk_size"]
    effective_overlap = chunk_result["chunk_overlap"]

    chunks_path = metadata_dir / "chunks.json"
    save_chunks_json(
        output_path=chunks_path,
        session_name=session_name,
        chunk_size=effective_chunk_size,
        chunk_overlap=effective_overlap,
        chunks=chunks,
    )

    vector_key = get_vectorstore_key(session_name)
    index_dir = Path("data") / "vectorstores" / vector_key
    index_dir.mkdir(parents=True, exist_ok=True)

    index, chunk_ids, _ = build_faiss_index(chunks, model_name=embedding_model)
    index_path = index_dir / "index.faiss"
    meta_path = index_dir / "index_meta.json"
    save_faiss_index(index, index_path)
    save_index_metadata(
        output_path=meta_path,
        session_name=session_name,
        model_name=embedding_model,
        chunks=chunks,
        chunk_ids=chunk_ids,
    )

    graph_index_info: Dict[str, Any] | None = None
    if build_graph:
        graph_path = graph_dir / "graph_index.json"
        graph_store, graph_build_info = _build_graph_store(
            session_name=session_name,
            chunks=chunks,
            graph_extraction_strategy=graph_extraction_strategy,
            domain_adapter=domain_adapter,
            enable_legacy_rule_backbone=enable_legacy_rule_backbone,
            enable_graph_llm_extraction=enable_graph_llm_extraction,
            graph_extraction_model=graph_extraction_model,
            enable_graph_verifier=enable_graph_verifier,
            enable_graph_verifier_llm=enable_graph_verifier_llm,
            enable_community_index=enable_community_index,
        )
        graph_store.save(graph_path)
        stats = graph_store.stats()
        graph_index_info = {
            "graph_path": str(graph_path),
            "version": graph_store.payload.get("version"),
            "total_entities": stats.get("total_entities", 0),
            "total_relations": stats.get("total_relations", 0),
            "total_communities": stats.get("total_communities", 0),
            **graph_build_info,
        }

    return {
        "parse_result": {
            "files": file_metas,
            "segments": segments,
            "metadata_path": str(metadata_path),
            "total_segments": len(segments),
        },
        "chunk_result": {
            "chunks": chunks,
            "chunks_path": str(chunks_path),
            "chunk_size": effective_chunk_size,
            "chunk_overlap": effective_overlap,
            "total_chunks": len(chunks),
        },
        "vector_index_info": {
            "index_path": str(index_path),
            "meta_path": str(meta_path),
            "embedding_model": embedding_model,
            "total_chunks": len(chunks),
            "vectorstore_key": vector_key,
        },
        "graph_index_info": graph_index_info,
    }


def _build_graph_store(
    *,
    session_name: str,
    chunks: List[Dict[str, Any]],
    graph_extraction_strategy: str,
    domain_adapter: str,
    enable_legacy_rule_backbone: bool,
    enable_graph_llm_extraction: bool,
    graph_extraction_model: str,
    enable_graph_verifier: bool,
    enable_graph_verifier_llm: bool,
    enable_community_index: bool,
) -> tuple[GraphStore, Dict[str, Any]]:
    structure_results = build_candidate_results(chunks)
    weak_results = build_generic_weak_extractions(chunks, structure_results)

    graph_warnings: List[str] = []
    if domain_adapter != "none":
        graph_warnings.append(f"domain_adapter_ignored_in_generic_pipeline:{domain_adapter}")
    if enable_legacy_rule_backbone:
        graph_warnings.append("legacy_rule_backbone_deprecated_and_ignored")

    llm_requested = enable_graph_llm_extraction and graph_extraction_strategy == "generic_llm_primary"
    llm_extractor = LLMGraphExtractor(
        LLMGraphExtractionConfig(
            enabled=llm_requested,
            model_name=graph_extraction_model,
        )
    )
    llm_results: List[Dict[str, Any]] = []
    try:
        if llm_requested and llm_extractor.available():
            llm_results = llm_extractor.extract_batch(chunks, structure_results)
    except Exception as exc:  # noqa: BLE001
        graph_warnings.append(f"llm_extraction_runtime_failure:{exc}")
        llm_results = []

    llm_summary = _summarize_llm_results(
        chunks=chunks,
        llm_results=llm_results,
        llm_requested=llm_requested,
        llm_available=llm_extractor.available(),
    )
    fallback_reasons = list(llm_summary["fallback_reasons"])
    if graph_extraction_strategy == "generic_weak_graph":
        fallback_reasons = ["debug_generic_weak_graph_requested"]

    use_degraded_fallback = graph_extraction_strategy == "generic_weak_graph" or bool(fallback_reasons)
    if use_degraded_fallback:
        primary_results = weak_results
        build_mode = "degraded_generic_weak_fallback"
        effective_strategy = "degraded_generic_weak_graph"
    else:
        primary_results = llm_results
        build_mode = "generic_llm_primary"
        effective_strategy = "generic_llm_primary"

    try:
        normalized_payload = merge_graph_extractions(
            session_name=session_name,
            chunks=chunks,
            primary_results=primary_results,
            support_results=[],
            adapter_results=[],
            config=GraphNormalizationConfig(
                domain_adapter="none",
                extraction_strategy=effective_strategy,
                build_mode=build_mode,
            ),
        )
        normalized_payload["build_config"] = {
            "extractor": effective_strategy,
            "requested_extractor": graph_extraction_strategy,
            "build_mode": build_mode,
            "domain_adapter": "none",
            "requested_domain_adapter": domain_adapter,
            "domain_adapter_applied": False,
            "enable_legacy_rule_backbone": False,
            "legacy_rule_backbone_deprecated": True,
            "total_chunks": len(chunks),
        }
        normalized_payload.setdefault("extraction_meta", {})
        normalized_payload["extraction_meta"].update(
            {
                "llm_success_chunk_ratio": llm_summary["llm_success_chunk_ratio"],
                "llm_eligible_chunk_count": llm_summary["eligible_chunks"],
                "llm_successful_chunk_count": llm_summary["successful_chunks"],
                "llm_valid_entity_count": llm_summary["valid_entity_count"],
                "llm_valid_relation_count": llm_summary["valid_relation_count"],
                "llm_valid_attribute_count": llm_summary["valid_attribute_count"],
                "llm_valid_event_count": llm_summary["valid_event_count"],
                "llm_grounded_item_count": llm_summary["grounded_item_count"],
                "fallback_triggered": use_degraded_fallback,
                "fallback_reasons": fallback_reasons,
            }
        )

        verified_payload = GraphVerifier(
            GraphVerifierConfig(
                enabled=enable_graph_verifier,
                llm_enabled=enable_graph_verifier_llm,
            )
        ).verify(normalized_payload, chunks=chunks)

        final_payload = CommunityIndexBuilder(
            CommunityIndexConfig(enabled=enable_community_index)
        ).build(verified_payload, chunks=chunks)
        graph_store = GraphStore(final_payload)
        return graph_store, {
            "build_mode": build_mode,
            "graph_warning": _compose_warning(graph_warnings),
            "graph_extraction_strategy": graph_extraction_strategy,
            "effective_graph_extraction_strategy": effective_strategy,
            "domain_adapter": "none",
            "requested_domain_adapter": domain_adapter,
            "domain_adapter_applied": False,
            "enable_legacy_rule_backbone": False,
            "enable_graph_llm_extraction": llm_requested and not use_degraded_fallback,
            "enable_graph_verifier": enable_graph_verifier,
            "enable_graph_verifier_llm": enable_graph_verifier_llm,
            "enable_community_index": enable_community_index,
            "fallback_triggered": use_degraded_fallback,
            "fallback_reasons": fallback_reasons,
            "llm_success_chunk_ratio": llm_summary["llm_success_chunk_ratio"],
            "llm_successful_chunk_count": llm_summary["successful_chunks"],
            "llm_eligible_chunk_count": llm_summary["eligible_chunks"],
            "extraction_meta": graph_store.extraction_meta,
            "verifier_meta": graph_store.verifier_meta,
        }
    except Exception as exc:  # noqa: BLE001
        graph_warnings.append(f"graph_pipeline_fallback:{exc}")
        fallback_store = _build_generic_fallback_graph_store(
            session_name=session_name,
            chunks=chunks,
            weak_results=weak_results,
            enable_graph_verifier=enable_graph_verifier,
            enable_graph_verifier_llm=enable_graph_verifier_llm,
            enable_community_index=enable_community_index,
            llm_summary=llm_summary,
            fallback_reasons=fallback_reasons or ["graph_pipeline_exception"],
        )
        return fallback_store, {
            "build_mode": "degraded_generic_weak_fallback",
            "graph_warning": _compose_warning(graph_warnings),
            "graph_extraction_strategy": graph_extraction_strategy,
            "effective_graph_extraction_strategy": "degraded_generic_weak_graph",
            "domain_adapter": "none",
            "requested_domain_adapter": domain_adapter,
            "domain_adapter_applied": False,
            "enable_legacy_rule_backbone": False,
            "enable_graph_llm_extraction": False,
            "enable_graph_verifier": enable_graph_verifier,
            "enable_graph_verifier_llm": enable_graph_verifier_llm,
            "enable_community_index": enable_community_index,
            "fallback_triggered": True,
            "fallback_reasons": fallback_reasons or ["graph_pipeline_exception"],
            "llm_success_chunk_ratio": llm_summary["llm_success_chunk_ratio"],
            "llm_successful_chunk_count": llm_summary["successful_chunks"],
            "llm_eligible_chunk_count": llm_summary["eligible_chunks"],
            "extraction_meta": fallback_store.extraction_meta,
            "verifier_meta": fallback_store.verifier_meta,
        }


def _build_generic_fallback_graph_store(
    *,
    session_name: str,
    chunks: List[Dict[str, Any]],
    weak_results: Sequence[Dict[str, Any]],
    enable_graph_verifier: bool,
    enable_graph_verifier_llm: bool,
    enable_community_index: bool,
    llm_summary: Dict[str, Any],
    fallback_reasons: Sequence[str],
) -> GraphStore:
    fallback_payload = merge_graph_extractions(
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
    fallback_payload["build_config"] = {
        "extractor": "degraded_generic_weak_graph",
        "requested_extractor": "generic_weak_graph",
        "build_mode": "degraded_generic_weak_fallback",
        "domain_adapter": "none",
        "requested_domain_adapter": "none",
        "domain_adapter_applied": False,
        "enable_legacy_rule_backbone": False,
        "legacy_rule_backbone_deprecated": True,
        "total_chunks": len(chunks),
    }
    fallback_payload.setdefault("extraction_meta", {})
    fallback_payload["extraction_meta"].update(
        {
            "llm_success_chunk_ratio": llm_summary["llm_success_chunk_ratio"],
            "llm_eligible_chunk_count": llm_summary["eligible_chunks"],
            "llm_successful_chunk_count": llm_summary["successful_chunks"],
            "llm_valid_entity_count": llm_summary["valid_entity_count"],
            "llm_valid_relation_count": llm_summary["valid_relation_count"],
            "llm_valid_attribute_count": llm_summary["valid_attribute_count"],
            "llm_valid_event_count": llm_summary["valid_event_count"],
            "llm_grounded_item_count": llm_summary["grounded_item_count"],
            "fallback_triggered": True,
            "fallback_reasons": list(fallback_reasons),
        }
    )
    verified_payload = GraphVerifier(
        GraphVerifierConfig(
            enabled=enable_graph_verifier,
            llm_enabled=enable_graph_verifier_llm,
        )
    ).verify(fallback_payload, chunks=chunks)
    final_payload = CommunityIndexBuilder(
        CommunityIndexConfig(enabled=enable_community_index)
    ).build(verified_payload, chunks=chunks)
    return GraphStore(final_payload)


def _summarize_llm_results(
    *,
    chunks: Sequence[Dict[str, Any]],
    llm_results: Sequence[Dict[str, Any]],
    llm_requested: bool,
    llm_available: bool,
) -> Dict[str, Any]:
    eligible_chunks = sum(1 for chunk in chunks if (chunk.get("text") or "").strip())
    successful_chunks = 0
    grounded_item_count = 0
    valid_entity_count = 0
    valid_relation_count = 0
    valid_attribute_count = 0
    valid_event_count = 0

    for result in llm_results:
        meta = result.get("meta") or {}
        if meta.get("extraction_status") == "ok":
            successful_chunks += 1
        grounded_item_count += int(meta.get("grounded_item_count") or 0)
        valid_entity_count += int(meta.get("valid_entity_count") or 0)
        valid_relation_count += int(meta.get("valid_relation_count") or 0)
        valid_attribute_count += int(meta.get("valid_attribute_count") or 0)
        valid_event_count += int(meta.get("valid_event_count") or 0)

    relation_like_count = valid_relation_count + valid_attribute_count + valid_event_count
    llm_success_chunk_ratio = 0.0 if eligible_chunks == 0 else successful_chunks / eligible_chunks
    min_grounded_items = max(4, eligible_chunks // 2)
    min_valid_entities = max(2, min(6, (eligible_chunks + 2) // 3))
    min_relation_like = 1 if eligible_chunks <= 2 else 2

    fallback_reasons: List[str] = []
    if not llm_requested:
        fallback_reasons.append("llm_extraction_disabled")
    elif not llm_available:
        fallback_reasons.append("llm_extractor_unavailable")
    elif not llm_results:
        fallback_reasons.append("llm_extraction_empty")
    else:
        if llm_success_chunk_ratio < LLM_SUCCESS_CHUNK_RATIO_THRESHOLD:
            fallback_reasons.append(
                f"llm_success_chunk_ratio_below_threshold:{llm_success_chunk_ratio:.3f}<{LLM_SUCCESS_CHUNK_RATIO_THRESHOLD:.2f}"
            )
        if grounded_item_count < min_grounded_items:
            fallback_reasons.append(f"llm_grounded_item_count_too_low:{grounded_item_count}<{min_grounded_items}")
        if valid_entity_count < min_valid_entities:
            fallback_reasons.append(f"llm_valid_entity_count_too_low:{valid_entity_count}<{min_valid_entities}")
        if relation_like_count < min_relation_like:
            fallback_reasons.append(f"llm_relation_like_count_too_low:{relation_like_count}<{min_relation_like}")

    return {
        "eligible_chunks": eligible_chunks,
        "successful_chunks": successful_chunks,
        "llm_success_chunk_ratio": round(llm_success_chunk_ratio, 4),
        "grounded_item_count": grounded_item_count,
        "valid_entity_count": valid_entity_count,
        "valid_relation_count": valid_relation_count,
        "valid_attribute_count": valid_attribute_count,
        "valid_event_count": valid_event_count,
        "fallback_reasons": fallback_reasons,
    }


def _compose_warning(warnings: Sequence[str]) -> str | None:
    ordered = [warning for warning in warnings if warning]
    if not ordered:
        return None
    return "; ".join(dict.fromkeys(ordered))
