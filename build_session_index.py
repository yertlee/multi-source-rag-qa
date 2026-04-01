from __future__ import annotations

import argparse

from core.indexing_pipeline import build_session_knowledge_base
from core.session_persistence import load_sessions, save_sessions
from core.vector_retrieval import DEFAULT_MODEL_NAME


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build vector and generic graph indexes for an existing session.")
    parser.add_argument("--session", required=True, help="Session name stored in data/sessions/sessions.json")
    parser.add_argument("--chunk-size", type=int, default=None, help="Optional chunk size override")
    parser.add_argument("--chunk-overlap", type=int, default=None, help="Optional chunk overlap override")
    parser.add_argument("--embedding-model", default=DEFAULT_MODEL_NAME, help="SentenceTransformer model name")
    parser.add_argument("--skip-graph", action="store_true", help="Build vector index only")
    parser.add_argument(
        "--graph-extraction-strategy",
        default="generic_llm_primary",
        choices=["generic_llm_primary", "generic_weak_graph"],
        help="Default mainline is generic_llm_primary. generic_weak_graph is degraded fallback/debug only.",
    )
    parser.add_argument(
        "--domain-adapter",
        default="none",
        choices=["none", "recruitment"],
        help="Experimental only. Adapters are not merged into the default generalized graph pipeline.",
    )
    parser.add_argument(
        "--enable-legacy-rule-backbone",
        action="store_true",
        help="Deprecated debug flag. The generalized graph pipeline ignores legacy rule backbones.",
    )
    parser.add_argument("--disable-graph-llm-extraction", action="store_true", help="Disable LLM graph extraction")
    parser.add_argument("--graph-extraction-model", default="gpt-4o-mini", help="LLM model for graph extraction")
    parser.add_argument("--disable-graph-verifier", action="store_true", help="Disable graph verifier")
    parser.add_argument("--enable-graph-verifier-llm", action="store_true", help="Use LLM on borderline verifier cases")
    parser.add_argument("--disable-community-index", action="store_true", help="Disable community detection and summaries")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    sessions, current_session_name, error = load_sessions()
    if sessions is None:
        raise RuntimeError(error or "Unable to load sessions.json")
    if args.session not in sessions:
        raise KeyError(f"Session '{args.session}' was not found.")

    session = sessions[args.session]
    uploaded_docs = session.get("uploaded_docs") or []
    if not uploaded_docs:
        raise ValueError(f"Session '{args.session}' does not have uploaded documents.")

    result = build_session_knowledge_base(
        session_name=args.session,
        uploaded_docs=uploaded_docs,
        chunk_size=int(args.chunk_size or session.get("chunk_size") or 500),
        chunk_overlap=int(args.chunk_overlap or session.get("chunk_overlap") or 50),
        embedding_model=args.embedding_model,
        build_graph=not bool(args.skip_graph),
        graph_extraction_strategy=args.graph_extraction_strategy,
        domain_adapter=args.domain_adapter,
        enable_legacy_rule_backbone=bool(args.enable_legacy_rule_backbone),
        enable_graph_llm_extraction=not bool(args.disable_graph_llm_extraction),
        graph_extraction_model=args.graph_extraction_model,
        enable_graph_verifier=not bool(args.disable_graph_verifier),
        enable_graph_verifier_llm=bool(args.enable_graph_verifier_llm),
        enable_community_index=not bool(args.disable_community_index),
    )

    session["graph_build_config"] = {
        "graph_extraction_strategy": args.graph_extraction_strategy,
        "domain_adapter": args.domain_adapter,
        "enable_legacy_rule_backbone": bool(args.enable_legacy_rule_backbone),
        "enable_graph_llm_extraction": not bool(args.disable_graph_llm_extraction),
        "graph_extraction_model": args.graph_extraction_model,
        "enable_graph_verifier": not bool(args.disable_graph_verifier),
        "enable_graph_verifier_llm": bool(args.enable_graph_verifier_llm),
        "enable_community_index": not bool(args.disable_community_index),
    }
    session.update(result)
    save_sessions(sessions, args.session if current_session_name is None else current_session_name)

    graph_info = result.get("graph_index_info") or {}
    print(f"[index] session={args.session}")
    print(f"[index] chunks={result['chunk_result']['total_chunks']}")
    print(f"[index] vector_index={result['vector_index_info']['index_path']}")
    if graph_info:
        print(
            f"[index] graph_index={graph_info.get('graph_path')} "
            f"entities={graph_info.get('total_entities')} relations={graph_info.get('total_relations')}"
        )
        print(
            f"[index] strategy={graph_info.get('graph_extraction_strategy')} "
            f"effective_strategy={graph_info.get('effective_graph_extraction_strategy')} "
            f"build_mode={graph_info.get('build_mode')} "
            f"fallback_triggered={graph_info.get('fallback_triggered')}"
        )
    else:
        print("[index] graph_index=skipped")


if __name__ == "__main__":
    main()
