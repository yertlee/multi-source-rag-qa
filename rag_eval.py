from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from statistics import mean
from typing import Any, Dict, List, Optional, Sequence

import faiss

from core.graph_store import GraphStore
from core.llm_answering import generate_rag_answer
from core.retrievers import DenseRetriever, GraphEnhancedRetriever, build_retriever
from core.session_persistence import load_chunks_from_file, load_sessions
from core.vector_retrieval import DEFAULT_MODEL_NAME, load_faiss_index, load_index_metadata


REFUSAL_TEXT = "当前文档中没有足够依据回答该问题"


@dataclass
class EvalAssets:
    session_name: str
    index_path: Path
    meta_path: Path
    chunks_path: Path
    model_name: str
    chunk_ids: List[str]
    all_chunks: List[Dict[str, Any]]
    index: faiss.Index
    graph_store: GraphStore | None


def _load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _save_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def _safe_div(numerator: float, denominator: float) -> float:
    return 0.0 if denominator == 0 else numerator / denominator


def _normalize_text(text: str) -> str:
    return " ".join((text or "").split()).strip().lower()


def _resolve_assets_from_session(session_name: str) -> EvalAssets:
    sessions, _, error = load_sessions()
    if sessions is None or session_name not in sessions:
        raise RuntimeError(error or f"Session '{session_name}' was not found.")

    session = sessions[session_name]
    vector_info = session.get("vector_index_info") or {}
    chunk_result = session.get("chunk_result") or {}
    graph_info = session.get("graph_index_info") or {}

    index_path = Path(vector_info.get("index_path") or "")
    meta_path = Path(vector_info.get("meta_path") or "")
    chunks_path = Path(chunk_result.get("chunks_path") or "")
    if not index_path.exists():
        raise FileNotFoundError(f"Missing FAISS index: {index_path}")
    if not meta_path.exists():
        raise FileNotFoundError(f"Missing index metadata: {meta_path}")
    if not chunks_path.exists():
        raise FileNotFoundError(f"Missing chunks file: {chunks_path}")

    meta = load_index_metadata(meta_path)
    chunk_ids = meta.get("chunk_ids") or []
    model_name = meta.get("embedding_model") or DEFAULT_MODEL_NAME
    all_chunks = load_chunks_from_file(chunks_path)
    if not all_chunks:
        raise RuntimeError("chunks.json is empty.")

    graph_store = None
    graph_path = graph_info.get("graph_path")
    if graph_path and Path(graph_path).exists():
        graph_store = GraphStore.load(graph_path)

    return EvalAssets(
        session_name=session_name,
        index_path=index_path,
        meta_path=meta_path,
        chunks_path=chunks_path,
        model_name=model_name,
        chunk_ids=chunk_ids,
        all_chunks=all_chunks,
        index=load_faiss_index(index_path),
        graph_store=graph_store,
    )


def _parent_key_for_chunk(chunk: Dict[str, Any]) -> str:
    return f"{chunk.get('file_name') or ''}:{chunk.get('source_segment_index')}"


def _candidate_parent_key(item: Dict[str, Any]) -> Optional[str]:
    if item.get("parent_key"):
        return str(item["parent_key"])
    chunk = item.get("chunk") or {}
    if chunk:
        return _parent_key_for_chunk(chunk)
    return None


def _run_search(
    mode: str,
    question: str,
    assets: EvalAssets,
    top_k: int,
    *,
    graph_hops: int,
    graph_top_k: int,
    community_top_k: int,
    vector_weight: float,
    community_weight: float,
) -> tuple[List[Dict[str, Any]], Dict[str, Any]]:
    normalized_mode = "vector_only" if mode == "pure_vector" else mode
    if normalized_mode == "rerank_parent":
        dense = DenseRetriever(
            index=assets.index,
            model_name=assets.model_name,
            chunk_ids=assets.chunk_ids,
            all_chunks=assets.all_chunks,
            retrieval_source="rerank_parent",
        )
        results = dense.retrieve(question, top_k=top_k, group_by_parent=True)
        return [item.to_legacy_dict() for item in results], {}

    retriever = build_retriever(
        normalized_mode,
        index=assets.index,
        model_name=assets.model_name,
        chunk_ids=assets.chunk_ids,
        all_chunks=assets.all_chunks,
        graph_store=assets.graph_store,
    )
    results = retriever.retrieve(
        question,
        top_k=top_k,
        base_top_k=max(top_k, 6),
        graph_top_k=graph_top_k,
        community_top_k=community_top_k,
        graph_max_hops=graph_hops,
        graph_community_enabled=normalized_mode in {"graph_enhanced_llm_community", "light_graph_rag"},
        graph_community_hits=max(community_top_k, 4),
        vector_weight=vector_weight,
        graph_weight=max(0.0, 1.0 - vector_weight),
        community_weight=community_weight,
    )
    graph_context = retriever.get_last_graph_context(results) if isinstance(retriever, GraphEnhancedRetriever) else {}
    return [item.to_legacy_dict() for item in results], graph_context


def _item_matches_gold(item: Dict[str, Any], gold: Dict[str, Any]) -> bool:
    chunk = item.get("chunk") or {}
    candidate_parent_key = _candidate_parent_key(item)

    gold_chunk_id = gold.get("chunk_id")
    if gold_chunk_id:
        if chunk.get("chunk_id") == gold_chunk_id:
            return True
        if gold_chunk_id in set(chunk.get("child_chunk_ids") or []):
            return True

    gold_parent_key = gold.get("parent_key")
    if gold_parent_key and candidate_parent_key == str(gold_parent_key):
        return True

    gold_file = gold.get("file_name")
    gold_seg = gold.get("source_segment_index")
    if gold_file is not None and gold_seg is not None:
        if candidate_parent_key == f"{gold_file}:{gold_seg}":
            return True

    gold_chunk_index = gold.get("chunk_index")
    if gold_chunk_index is not None and chunk.get("chunk_index") == gold_chunk_index:
        if gold_file is None or chunk.get("file_name") == gold_file:
            return True

    if gold_file is not None and gold_seg is None and gold_chunk_index is None and gold_chunk_id is None:
        if chunk.get("file_name") == gold_file:
            return True

    return False


def _matched_gold_indices(results: Sequence[Dict[str, Any]], golds: Sequence[Dict[str, Any]], k: int) -> List[int]:
    matched: List[int] = []
    for gold_idx, gold in enumerate(golds):
        if any(_item_matches_gold(item, gold) for item in results[:k]):
            matched.append(gold_idx)
    return matched


def _first_relevant_rank(results: Sequence[Dict[str, Any]], golds: Sequence[Dict[str, Any]]) -> Optional[int]:
    for rank, item in enumerate(results, start=1):
        if any(_item_matches_gold(item, gold) for gold in golds):
            return rank
    return None


def _keyword_recall(answer: str, expected_keywords: Sequence[str]) -> float:
    if not expected_keywords:
        return 0.0
    answer_norm = _normalize_text(answer)
    hits = sum(1 for keyword in expected_keywords if _normalize_text(keyword) in answer_norm)
    return _safe_div(hits, len(expected_keywords))


def _tokenize(text: str) -> List[str]:
    normalized = _normalize_text(text)
    if not normalized:
        return []
    return re.findall(r"[\u4e00-\u9fff]|[a-z0-9_.:-]+", normalized)


def _f1_score(pred: str, ref: str) -> float:
    pred_tokens = _tokenize(pred)
    ref_tokens = _tokenize(ref)
    if not pred_tokens or not ref_tokens:
        return 0.0

    counts: Dict[str, int] = {}
    for token in pred_tokens:
        counts[token] = counts.get(token, 0) + 1

    overlap = 0
    for token in ref_tokens:
        if counts.get(token, 0) > 0:
            overlap += 1
            counts[token] -= 1
    if overlap == 0:
        return 0.0

    precision = overlap / len(pred_tokens)
    recall = overlap / len(ref_tokens)
    return 2 * precision * recall / (precision + recall)


def _lcs(a: Sequence[str], b: Sequence[str]) -> int:
    if not a or not b:
        return 0
    rows, cols = len(a), len(b)
    dp = [[0] * (cols + 1) for _ in range(rows + 1)]
    for i in range(1, rows + 1):
        for j in range(1, cols + 1):
            if a[i - 1] == b[j - 1]:
                dp[i][j] = dp[i - 1][j - 1] + 1
            else:
                dp[i][j] = max(dp[i - 1][j], dp[i][j - 1])
    return dp[rows][cols]


def _rouge_l(pred: str, ref: str) -> float:
    pred_tokens = _tokenize(pred)
    ref_tokens = _tokenize(ref)
    if not pred_tokens or not ref_tokens:
        return 0.0
    lcs_len = _lcs(pred_tokens, ref_tokens)
    if lcs_len == 0:
        return 0.0
    precision = lcs_len / len(pred_tokens)
    recall = lcs_len / len(ref_tokens)
    return 2 * precision * recall / (precision + recall)


def _retrieved_text_blob(results: Sequence[Dict[str, Any]], k: int) -> str:
    return "\n".join(str((item.get("chunk") or {}).get("text") or "") for item in results[:k])


def _entity_coverage(case: Dict[str, Any], results: Sequence[Dict[str, Any]], k: int) -> float:
    focus_entities = case.get("graph_focus_entities") or []
    if not focus_entities:
        return 0.0
    text_blob = _normalize_text(_retrieved_text_blob(results, k))
    hits = sum(1 for entity in focus_entities if _normalize_text(entity) in text_blob)
    return _safe_div(hits, len(focus_entities))


def _relation_coverage(case: Dict[str, Any], results: Sequence[Dict[str, Any]], graph_context: Dict[str, Any], k: int) -> float:
    focus_relations = case.get("graph_focus_relations") or []
    if not focus_relations:
        return 0.0

    text_blob = _normalize_text(_retrieved_text_blob(results, k))
    relation_blob = " ".join(
        f"{relation.get('relation')} {relation.get('head')} {relation.get('tail')}"
        for relation in (graph_context.get("relations") or [])
    ).lower()
    hits = 0
    for relation in focus_relations:
        relation_norm = _normalize_text(relation)
        if relation_norm in text_blob or relation_norm in relation_blob:
            hits += 1
    return _safe_div(hits, len(focus_relations))


def _community_coverage(case: Dict[str, Any], graph_context: Dict[str, Any]) -> float:
    communities = graph_context.get("communities") or []
    if not communities:
        return 0.0
    focus_terms = list(case.get("graph_focus_entities") or []) + list(case.get("graph_focus_relations") or [])
    if not focus_terms:
        return 0.0

    blob = []
    for community in communities:
        blob.append(community.get("summary") or "")
        blob.append(community.get("community_summary") or "")
        blob.append(community.get("community_label") or "")
        blob.extend(community.get("entity_names") or [])
        blob.extend(community.get("key_facts") or [])
        blob.extend(community.get("keywords") or [])
    community_text = _normalize_text(" ".join(blob))
    hits = sum(1 for term in focus_terms if _normalize_text(term) in community_text)
    return _safe_div(hits, len(focus_terms))


def _cross_chunk_score(case: Dict[str, Any], results: Sequence[Dict[str, Any]], k: int) -> float:
    golds = case.get("gold_targets") or []
    if len(golds) <= 1 and case.get("question_type") not in {"multi_hop", "cross_chunk"}:
        return 0.0
    matched = _matched_gold_indices(results, golds, k)
    return _safe_div(len(set(matched)), max(1, len(golds)))


def _graph_trace_size(graph_context: Dict[str, Any]) -> int:
    return (
        len(graph_context.get("matched_entities") or [])
        + len(graph_context.get("relations") or [])
        + len(graph_context.get("communities") or [])
    )


def _verified_relation_rate(graph_context: Dict[str, Any]) -> float:
    relations = graph_context.get("relations") or []
    if not relations:
        return 0.0
    accepted = sum(
        1
        for relation in relations
        if str(relation.get("verification_status") or "").upper() == "SUPPORTED"
    )
    return _safe_div(accepted, len(relations))


def _llm_relation_rate(graph_context: Dict[str, Any]) -> float:
    relations = graph_context.get("relations") or []
    if not relations:
        return 0.0
    llm_count = sum(
        1
        for relation in relations
        if any(str(source).startswith("llm") for source in (relation.get("sources") or []))
    )
    return _safe_div(llm_count, len(relations))


def _graph_build_metadata(graph_store: GraphStore | None) -> Dict[str, Any]:
    if graph_store is None:
        return {
            "graph_available": False,
            "build_config": {},
            "extraction_meta": {},
            "verifier_meta": {},
            "stats": {},
        }
    return {
        "graph_available": True,
        "build_config": graph_store.build_config,
        "extraction_meta": graph_store.extraction_meta,
        "verifier_meta": graph_store.verifier_meta,
        "stats": graph_store.stats(),
    }


def _evaluate_one_case(
    case: Dict[str, Any],
    *,
    assets: EvalAssets,
    mode: str,
    top_ks: Sequence[int],
    with_answer: bool,
    answer_model: Optional[str],
    graph_hops: int,
    graph_top_k: int,
    community_top_k: int,
    vector_weight: float,
    community_weight: float,
) -> Dict[str, Any]:
    question = (case.get("question") or "").strip()
    if not question:
        raise ValueError(f"Case is missing question: {case}")

    results, graph_context = _run_search(
        mode,
        question,
        assets,
        top_k=max(top_ks),
        graph_hops=graph_hops,
        graph_top_k=graph_top_k,
        community_top_k=community_top_k,
        vector_weight=vector_weight,
        community_weight=community_weight,
    )
    golds = case.get("gold_targets") or []

    case_result: Dict[str, Any] = {
        "id": case.get("id") or question[:40],
        "question": question,
        "mode": mode,
        "question_type": case.get("question_type") or ("cross_chunk" if len(golds) > 1 else "single_hop"),
        "gold_targets": golds,
        "graph_context": {
            "matched_entities": graph_context.get("matched_entities") or [],
            "relations": graph_context.get("relations") or [],
            "communities": graph_context.get("communities") or [],
            "trace": graph_context.get("trace") or [],
        },
        "retrieval": {
            "first_relevant_rank": _first_relevant_rank(results, golds) if golds else None,
            "top_results": [],
        },
    }

    for k in top_ks:
        matched_indices = _matched_gold_indices(results, golds, k) if golds else []
        case_result["retrieval"][f"hit@{k}"] = 1 if matched_indices else 0
        case_result["retrieval"][f"recall@{k}"] = _safe_div(len(set(matched_indices)), len(golds)) if golds else 0.0
        case_result["retrieval"][f"precision@{k}"] = _safe_div(len(set(matched_indices)), k)

    for rank, item in enumerate(results, start=1):
        chunk = item.get("chunk") or {}
        case_result["retrieval"]["top_results"].append(
            {
                "rank": rank,
                "score": item.get("score"),
                "combined_score": item.get("combined_score"),
                "parent_key": item.get("parent_key") or _candidate_parent_key(item),
                "file_name": chunk.get("file_name"),
                "source_segment_index": chunk.get("source_segment_index"),
                "chunk_index": chunk.get("chunk_index"),
                "text_preview": chunk.get("text_preview") or (chunk.get("text") or "")[:160],
            }
        )

    rank = case_result["retrieval"]["first_relevant_rank"]
    case_result["retrieval"]["mrr"] = 0.0 if rank is None else 1.0 / rank
    case_result["retrieval"]["entity_coverage@3"] = _entity_coverage(case, results, 3)
    case_result["retrieval"]["relation_coverage@3"] = _relation_coverage(case, results, graph_context, 3)
    case_result["retrieval"]["community_coverage"] = _community_coverage(case, graph_context)
    case_result["retrieval"]["cross_chunk_score@5"] = _cross_chunk_score(case, results, 5)
    case_result["retrieval"]["graph_trace_size"] = _graph_trace_size(graph_context)
    case_result["retrieval"]["verified_relation_rate"] = _verified_relation_rate(graph_context)
    case_result["retrieval"]["llm_relation_rate"] = _llm_relation_rate(graph_context)
    case_result["retrieval"]["community_count"] = len(graph_context.get("communities") or [])

    if with_answer:
        try:
            answer_text, used_citations = generate_rag_answer(
                question,
                results,
                model_name=answer_model,
                graph_context=graph_context,
                retrieval_mode=mode,
            )
        except Exception as exc:  # noqa: BLE001
            answer_text, used_citations = f"[ANSWER_ERROR] {exc}", []

        expected_keywords = case.get("expected_answer_keywords") or []
        reference_answer = (case.get("reference_answer") or "").strip()
        expect_refusal = bool(case.get("expect_refusal"))
        gold_files = {gold.get("file_name") for gold in golds if gold.get("file_name")}
        cited_files = {citation.get("file_name") for citation in used_citations if citation.get("file_name")}

        case_result["answer"] = {
            "answer_text": answer_text,
            "used_citations": used_citations,
            "expect_refusal": expect_refusal,
            "refusal_hit": 1 if expect_refusal and REFUSAL_TEXT in answer_text else 0,
            "keyword_recall": _keyword_recall(answer_text, expected_keywords),
            "has_reference": bool(reference_answer),
            "f1": _f1_score(answer_text, reference_answer) if reference_answer else 0.0,
            "rouge_l": _rouge_l(answer_text, reference_answer) if reference_answer else 0.0,
            "citation_file_hit": 1 if (gold_files and gold_files & cited_files) else 0,
        }

    return case_result


def _aggregate(case_results: Sequence[Dict[str, Any]], top_ks: Sequence[int], with_answer: bool) -> Dict[str, Any]:
    summary: Dict[str, Any] = {"num_cases": len(case_results)}
    for k in top_ks:
        summary[f"hit@{k}"] = mean([case["retrieval"][f"hit@{k}"] for case in case_results]) if case_results else 0.0
        summary[f"recall@{k}"] = mean([case["retrieval"][f"recall@{k}"] for case in case_results]) if case_results else 0.0
        summary[f"precision@{k}"] = mean([case["retrieval"][f"precision@{k}"] for case in case_results]) if case_results else 0.0
    summary["mrr"] = mean([case["retrieval"]["mrr"] for case in case_results]) if case_results else 0.0
    summary["entity_coverage@3"] = mean([case["retrieval"]["entity_coverage@3"] for case in case_results]) if case_results else 0.0
    summary["relation_coverage@3"] = mean([case["retrieval"]["relation_coverage@3"] for case in case_results]) if case_results else 0.0
    summary["community_coverage"] = mean([case["retrieval"]["community_coverage"] for case in case_results]) if case_results else 0.0
    summary["cross_chunk_score@5"] = mean([case["retrieval"]["cross_chunk_score@5"] for case in case_results]) if case_results else 0.0
    summary["avg_graph_trace_size"] = mean([case["retrieval"]["graph_trace_size"] for case in case_results]) if case_results else 0.0
    summary["verified_relation_rate"] = mean([case["retrieval"]["verified_relation_rate"] for case in case_results]) if case_results else 0.0
    summary["llm_relation_rate"] = mean([case["retrieval"]["llm_relation_rate"] for case in case_results]) if case_results else 0.0
    summary["avg_community_count"] = mean([case["retrieval"]["community_count"] for case in case_results]) if case_results else 0.0

    if with_answer:
        answer_cases = [case for case in case_results if "answer" in case]
        summary["avg_keyword_recall"] = mean([case["answer"]["keyword_recall"] for case in answer_cases]) if answer_cases else 0.0
        ref_cases = [case for case in answer_cases if case["answer"].get("has_reference")]
        summary["avg_f1"] = mean([case["answer"]["f1"] for case in ref_cases]) if ref_cases else 0.0
        summary["avg_rouge_l"] = mean([case["answer"]["rouge_l"] for case in ref_cases]) if ref_cases else 0.0
        refusal_cases = [case for case in answer_cases if case["answer"]["expect_refusal"]]
        summary["refusal_accuracy"] = mean([case["answer"]["refusal_hit"] for case in refusal_cases]) if refusal_cases else 0.0
        summary["citation_file_hit_rate"] = mean([case["answer"]["citation_file_hit"] for case in answer_cases]) if answer_cases else 0.0
    return summary


def _markdown_report(
    *,
    session_name: str,
    cases_path: Path,
    compare_results: Dict[str, Dict[str, Any]],
    graph_build_info: Dict[str, Any],
) -> str:
    build_config = graph_build_info.get("build_config") or {}
    extraction_meta = graph_build_info.get("extraction_meta") or {}
    verifier_meta = graph_build_info.get("verifier_meta") or {}
    stats = graph_build_info.get("stats") or {}
    lines: List[str] = [
        f"# RAG Evaluation Report - {session_name}",
        "",
        f"- Cases file: `{cases_path}`",
        f"- Graph available: `{graph_build_info.get('graph_available', False)}`",
        f"- Extraction strategy: `{build_config.get('extractor') or extraction_meta.get('extraction_strategy') or 'unknown'}`",
        f"- Domain adapter: `{build_config.get('domain_adapter') or extraction_meta.get('domain_adapter') or 'none'}`",
        f"- Legacy rule backbone: `{build_config.get('enable_legacy_rule_backbone', False)}`",
        f"- Total graph entities / relations / communities: `{stats.get('total_entities', 0)} / {stats.get('total_relations', 0)} / {stats.get('total_communities', 0)}`",
        f"- Avg entities / relations / attributes / events per chunk: "
        f"`{extraction_meta.get('avg_entities_per_chunk', 0):.3f} / {extraction_meta.get('avg_relations_per_chunk', 0):.3f} / "
        f"{extraction_meta.get('avg_attributes_per_chunk', 0):.3f} / {extraction_meta.get('avg_events_per_chunk', 0):.3f}`",
        f"- LLM success chunk ratio / fallback triggered / groundedness: "
        f"`{extraction_meta.get('llm_success_chunk_ratio', 0):.3f} / {extraction_meta.get('fallback_triggered', False)} / {extraction_meta.get('graph_groundedness_rate', 0):.3f}`",
        f"- Verifier kept / rejected relations: `{verifier_meta.get('accepted_relations', 0)} / {verifier_meta.get('rejected_relations', 0)}`",
        f"- Verifier kept / rejected attributes: `{verifier_meta.get('accepted_attributes', 0)} / {verifier_meta.get('rejected_attributes', 0)}`",
        f"- Verifier kept / rejected events: `{verifier_meta.get('accepted_events', 0)} / {verifier_meta.get('rejected_events', 0)}`",
        "",
        "## Genericity Note",
        "",
        "This project now uses a generic LLM-led graph extraction path by default.",
        "The current recruitment-style evaluation set should be treated as regression coverage rather than the sole optimization target.",
        "Recommended next evaluation families: policy / regulation docs, research papers, product manuals, project reports, FAQ/support docs, and contract/specification documents.",
        "",
        "## Extraction Metadata",
        "",
        f"- Source distribution: `{json.dumps(extraction_meta.get('source_distribution') or {}, ensure_ascii=False)}`",
        f"- Entity source breakdown: `{json.dumps(extraction_meta.get('entity_source_breakdown') or {}, ensure_ascii=False)}`",
        f"- Relation source breakdown: `{json.dumps(extraction_meta.get('relation_source_breakdown') or {}, ensure_ascii=False)}`",
        f"- Noisy entity examples: `{json.dumps(extraction_meta.get('noisy_entity_examples') or [], ensure_ascii=False)}`",
        "",
        "## Aggregate Summary",
        "",
        "| Mode | Cases | Hit@1 | Hit@3 | Recall@3 | MRR | EntityCov@3 | RelationCov@3 | CommunityCov | CrossChunk@5 | VerifiedRel | LLMRel | Avg Communities | Avg Trace | Avg Keyword Recall | Avg F1 | Avg ROUGE-L | Citation File Hit |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]

    for mode, payload in compare_results.items():
        summary = payload["summary"]
        lines.append(
            "| {mode} | {num_cases} | {hit1:.3f} | {hit3:.3f} | {recall3:.3f} | {mrr:.3f} | {entity_cov:.3f} | {relation_cov:.3f} | {community_cov:.3f} | {cross_chunk:.3f} | {verified_rel:.3f} | {llm_rel:.3f} | {community_count:.3f} | {trace:.3f} | {kw:.3f} | {f1:.3f} | {rouge:.3f} | {cite:.3f} |".format(
                mode=mode,
                num_cases=summary.get("num_cases", 0),
                hit1=summary.get("hit@1", 0.0),
                hit3=summary.get("hit@3", 0.0),
                recall3=summary.get("recall@3", 0.0),
                mrr=summary.get("mrr", 0.0),
                entity_cov=summary.get("entity_coverage@3", 0.0),
                relation_cov=summary.get("relation_coverage@3", 0.0),
                community_cov=summary.get("community_coverage", 0.0),
                cross_chunk=summary.get("cross_chunk_score@5", 0.0),
                verified_rel=summary.get("verified_relation_rate", 0.0),
                llm_rel=summary.get("llm_relation_rate", 0.0),
                community_count=summary.get("avg_community_count", 0.0),
                trace=summary.get("avg_graph_trace_size", 0.0),
                kw=summary.get("avg_keyword_recall", 0.0),
                f1=summary.get("avg_f1", 0.0),
                rouge=summary.get("avg_rouge_l", 0.0),
                cite=summary.get("citation_file_hit_rate", 0.0),
            )
        )

    for mode, payload in compare_results.items():
        lines.extend(["", f"## Hard Cases - {mode}", ""])
        hard_cases = sorted(
            payload["cases"],
            key=lambda item: (
                item["retrieval"].get("hit@3", 0),
                item["retrieval"].get("community_coverage", 0.0),
                item["retrieval"].get("cross_chunk_score@5", 0.0),
                item["retrieval"].get("mrr", 0.0),
            ),
        )[:5]
        for case in hard_cases:
            lines.append(f"### {case['id']}")
            lines.append(f"- Question: {case['question']}")
            lines.append(f"- Type: {case.get('question_type')}")
            lines.append(f"- First relevant rank: {case['retrieval'].get('first_relevant_rank')}")
            lines.append(
                f"- EntityCov@3: {case['retrieval'].get('entity_coverage@3', 0.0):.3f}, "
                f"RelationCov@3: {case['retrieval'].get('relation_coverage@3', 0.0):.3f}, "
                f"CommunityCov: {case['retrieval'].get('community_coverage', 0.0):.3f}, "
                f"CrossChunk@5: {case['retrieval'].get('cross_chunk_score@5', 0.0):.3f}"
            )
            top_results = case["retrieval"].get("top_results") or []
            if top_results:
                top = top_results[0]
                lines.append(
                    f"- Top1: {top.get('file_name')} / seg={top.get('source_segment_index')} / chunk={top.get('chunk_index')} / preview={top.get('text_preview')}"
                )
            matched_entities = case.get("graph_context", {}).get("matched_entities") or []
            if matched_entities:
                lines.append("- Matched entities: " + ", ".join(entity.get("name") for entity in matched_entities[:6] if entity.get("name")))
            communities = case.get("graph_context", {}).get("communities") or []
            if communities:
                lines.append("- Community summaries:")
                for community in communities[:2]:
                    lines.append(
                        f"  - {community.get('community_id')}: "
                        f"{community.get('community_label') or community.get('summary')}"
                    )
                    lines.append(
                        f"    summary: {community.get('community_summary') or community.get('summary')}"
                    )
            if "answer" in case:
                lines.append(f"- Answer: {case['answer'].get('answer_text')}")
            lines.append("")

    return "\n".join(lines)


def evaluate(
    *,
    session_name: str,
    cases_path: Path,
    modes: Sequence[str],
    top_ks: Sequence[int],
    with_answer: bool,
    answer_model: Optional[str],
    output_dir: Path,
    graph_hops: int,
    graph_top_k: int,
    community_top_k: int,
    vector_weight: float,
    community_weight: float,
) -> Dict[str, Dict[str, Any]]:
    assets = _resolve_assets_from_session(session_name)
    graph_build_info = _graph_build_metadata(assets.graph_store)
    cases = _load_json(cases_path)
    if not isinstance(cases, list) or not cases:
        raise ValueError("Cases file must be a non-empty JSON array.")

    compare_results: Dict[str, Dict[str, Any]] = {}
    for mode in modes:
        case_results = [
            _evaluate_one_case(
                case,
                assets=assets,
                mode=mode,
                top_ks=top_ks,
                with_answer=with_answer,
                answer_model=answer_model,
                graph_hops=graph_hops,
                graph_top_k=graph_top_k,
                community_top_k=community_top_k,
                vector_weight=vector_weight,
                community_weight=community_weight,
            )
            for case in cases
        ]
        compare_results[mode] = {
            "summary": _aggregate(case_results, top_ks=top_ks, with_answer=with_answer),
            "cases": case_results,
        }

    output_dir.mkdir(parents=True, exist_ok=True)
    report_json = {
        "session_name": session_name,
        "cases_path": str(cases_path),
        "modes": list(modes),
        "graph_hops": graph_hops,
        "graph_top_k": graph_top_k,
        "community_top_k": community_top_k,
        "vector_weight": vector_weight,
        "community_weight": community_weight,
        "graph_build_info": graph_build_info,
        "results": compare_results,
    }
    _save_json(output_dir / "eval_report.json", report_json)
    (output_dir / "eval_report.md").write_text(
        _markdown_report(
            session_name=session_name,
            cases_path=cases_path,
            compare_results=compare_results,
            graph_build_info=graph_build_info,
        ),
        encoding="utf-8",
    )
    return compare_results


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate vector RAG vs graph/community enhanced RAG.")
    parser.add_argument("--session", required=True, help="Session name from data/sessions/sessions.json")
    parser.add_argument("--cases", required=True, help="Path to evaluation JSON file")
    parser.add_argument(
        "--modes",
        nargs="+",
        default=["vector_only", "graph_enhanced", "graph_enhanced_llm_community"],
        choices=[
            "vector_only",
            "graph_enhanced",
            "graph_enhanced_llm_community",
            "light_graph_rag",
            "pure_vector",
            "rerank_parent",
            "sparse",
            "hybrid",
            "hybrid_rerank",
        ],
        help="Retrieval modes to compare",
    )
    parser.add_argument("--top-k", type=int, default=5, help="Maximum retrieval depth")
    parser.add_argument("--with-answer", action="store_true", help="Also call the LLM and score answers")
    parser.add_argument("--answer-model", default=None, help="Override LLM model name for answer scoring")
    parser.add_argument("--output-dir", default="eval_outputs_graph", help="Output directory for reports")
    parser.add_argument("--graph-hops", type=int, default=1, choices=[1, 2], help="Graph expansion hops")
    parser.add_argument("--graph-top-k", type=int, default=8, help="Maximum graph chunk candidates")
    parser.add_argument("--community-top-k", type=int, default=4, help="Maximum community-derived chunk candidates")
    parser.add_argument("--vector-weight", type=float, default=0.78, help="Vector score weight in fusion")
    parser.add_argument("--community-weight", type=float, default=0.14, help="Community score weight in fusion")
    return parser.parse_args()


def main() -> None:
    if len(sys.argv) == 1:
        sessions, current_name, error = load_sessions()
        if sessions is None or not current_name:
            print(f"[ERROR] Unable to resolve current session: {error or 'no session found'}")
            return

        cases_path = Path("eval_cases_graph.json")
        if not cases_path.exists():
            cases_path = Path("eval_cases_high_quality.json")
        output_dir = Path("eval_outputs_graph")
        results = evaluate(
            session_name=current_name,
            cases_path=cases_path,
            modes=["vector_only", "graph_enhanced", "graph_enhanced_llm_community"],
            top_ks=[1, 3, 5],
            with_answer=False,
            answer_model=None,
            output_dir=output_dir,
            graph_hops=1,
            graph_top_k=8,
            community_top_k=4,
            vector_weight=0.78,
            community_weight=0.14,
        )
    else:
        args = parse_args()
        top_ks = sorted(set([1, 3, 5, max(1, int(args.top_k))]))
        results = evaluate(
            session_name=args.session,
            cases_path=Path(args.cases),
            modes=args.modes,
            top_ks=top_ks,
            with_answer=bool(args.with_answer),
            answer_model=args.answer_model,
            output_dir=Path(args.output_dir),
            graph_hops=int(args.graph_hops),
            graph_top_k=int(args.graph_top_k),
            community_top_k=int(args.community_top_k),
            vector_weight=float(args.vector_weight),
            community_weight=float(args.community_weight),
        )
        output_dir = Path(args.output_dir)

    print("=== RAG EVAL SUMMARY ===")
    for mode, payload in results.items():
        summary = payload["summary"]
        print(
            f"[{mode}] cases={summary['num_cases']} hit@1={summary.get('hit@1', 0):.3f} "
            f"hit@3={summary.get('hit@3', 0):.3f} recall@3={summary.get('recall@3', 0):.3f} "
            f"mrr={summary.get('mrr', 0):.3f} entity_cov@3={summary.get('entity_coverage@3', 0):.3f} "
            f"relation_cov@3={summary.get('relation_coverage@3', 0):.3f} community_cov={summary.get('community_coverage', 0):.3f} "
            f"cross_chunk@5={summary.get('cross_chunk_score@5', 0):.3f} verified_rel={summary.get('verified_relation_rate', 0):.3f}"
        )
        if "avg_keyword_recall" in summary:
            print(
                f"          answer_kw_recall={summary.get('avg_keyword_recall', 0):.3f} "
                f"avg_f1={summary.get('avg_f1', 0):.3f} citation_file_hit={summary.get('citation_file_hit_rate', 0):.3f}"
            )
    print("report_dir:", output_dir.resolve())


if __name__ == "__main__":
    main()
