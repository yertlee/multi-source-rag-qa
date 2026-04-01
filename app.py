from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Tuple

import streamlit as st

from core.graph_store import GraphStore
from core.indexing_pipeline import build_session_knowledge_base, sanitize_session_name
from core.llm_answering import generate_rag_answer
from core.retrievers import GraphEnhancedRetriever, build_retriever
from core.session_persistence import load_chunks_from_file, load_sessions, save_sessions
from core.vector_retrieval import DEFAULT_MODEL_NAME, load_faiss_index, load_index_metadata


def _default_graph_build_config() -> Dict[str, Any]:
    return {
        "graph_extraction_strategy": "generic_llm_primary",
        "domain_adapter": "none",
        "enable_legacy_rule_backbone": False,
        "enable_graph_llm_extraction": True,
        "graph_extraction_model": "gpt-4o-mini",
        "enable_graph_verifier": True,
        "enable_graph_verifier_llm": False,
        "enable_community_index": True,
    }


def _default_session(name: str = "default_session") -> Dict[str, Any]:
    return {
        "name": name,
        "chunk_size": 500,
        "chunk_overlap": 50,
        "uploaded_docs": [],
        "graph_build_config": _default_graph_build_config(),
        "vector_index_info": None,
        "graph_index_info": None,
        "rag_history": [],
    }


def _ensure_session_state() -> None:
    if "sessions" in st.session_state and "current_session" in st.session_state:
        return

    sessions, current_name, error = load_sessions()
    if sessions:
        st.session_state.sessions = sessions
        st.session_state.current_session = current_name or next(iter(sessions.keys()))
        if error:
            st.sidebar.warning(error)
        return

    st.session_state.sessions = {"default_session": _default_session()}
    st.session_state.current_session = "default_session"
    if error:
        st.sidebar.warning(error)


def _persist() -> None:
    save_sessions(st.session_state.sessions, st.session_state.current_session)


def process_current_session_for_chat(current_session: Dict[str, Any]) -> None:
    if not (current_session.get("uploaded_docs") or []):
        st.warning("This session has no uploaded documents yet.")
        return

    graph_build_config = current_session.get("graph_build_config") or _default_graph_build_config()
    try:
        result = build_session_knowledge_base(
            session_name=current_session["name"],
            uploaded_docs=current_session["uploaded_docs"],
            chunk_size=int(current_session.get("chunk_size") or 500),
            chunk_overlap=int(current_session.get("chunk_overlap") or 50),
            embedding_model=DEFAULT_MODEL_NAME,
            build_graph=True,
            graph_extraction_strategy=graph_build_config.get("graph_extraction_strategy") or "generic_llm_primary",
            domain_adapter=graph_build_config.get("domain_adapter") or "none",
            enable_legacy_rule_backbone=bool(graph_build_config.get("enable_legacy_rule_backbone", False)),
            enable_graph_llm_extraction=bool(graph_build_config.get("enable_graph_llm_extraction", True)),
            graph_extraction_model=graph_build_config.get("graph_extraction_model") or "gpt-4o-mini",
            enable_graph_verifier=bool(graph_build_config.get("enable_graph_verifier", True)),
            enable_graph_verifier_llm=bool(graph_build_config.get("enable_graph_verifier_llm", False)),
            enable_community_index=bool(graph_build_config.get("enable_community_index", True)),
        )
    except Exception as exc:  # noqa: BLE001
        st.error(f"Failed to build knowledge base: {exc}")
        return

    current_session.update(result)
    st.success("Vector index and generalized graph index were rebuilt.")


def _load_runtime_assets(current_session: Dict[str, Any]) -> Tuple[List[Dict[str, Any]], Any, Dict[str, Any], GraphStore | None]:
    vector_info = current_session.get("vector_index_info") or {}
    chunk_result = current_session.get("chunk_result") or {}
    if not vector_info or not chunk_result:
        raise RuntimeError("This session has not been indexed yet.")

    chunks = chunk_result.get("chunks") or []
    if not chunks and chunk_result.get("chunks_path"):
        chunks = load_chunks_from_file(chunk_result["chunks_path"])
        current_session.setdefault("chunk_result", {})["chunks"] = chunks
    if not chunks:
        raise RuntimeError("Unable to load chunks.json.")

    index = load_faiss_index(Path(vector_info["index_path"]))
    meta = load_index_metadata(Path(vector_info["meta_path"]))

    graph_store = None
    graph_info = current_session.get("graph_index_info") or {}
    graph_path = graph_info.get("graph_path")
    if graph_path and Path(graph_path).exists():
        graph_store = GraphStore.load(graph_path)

    return chunks, index, meta, graph_store


def _run_retrieval(
    current_session: Dict[str, Any],
    *,
    query: str,
    mode: str,
    top_k: int,
    graph_hops: int,
    graph_top_k: int,
    community_top_k: int,
    vector_weight: float,
    community_weight: float,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    chunks, index, meta, graph_store = _load_runtime_assets(current_session)
    chunk_ids = meta.get("chunk_ids") or []
    model_name = meta.get("embedding_model") or DEFAULT_MODEL_NAME

    effective_mode = mode
    if mode.startswith("graph_enhanced") and graph_store is None:
        st.warning("No graph index is available for this session yet. Falling back to vector_only.")
        effective_mode = "vector_only"

    retriever = build_retriever(
        effective_mode,
        index=index,
        model_name=model_name,
        chunk_ids=chunk_ids,
        all_chunks=chunks,
        graph_store=graph_store,
    )

    results = retriever.retrieve(
        query,
        top_k=top_k,
        base_top_k=max(top_k, 6),
        graph_top_k=graph_top_k,
        community_top_k=community_top_k,
        graph_max_hops=graph_hops,
        graph_community_enabled=mode in {"graph_enhanced_llm_community", "light_graph_rag"},
        graph_community_hits=max(community_top_k, 4),
        vector_weight=vector_weight,
        graph_weight=max(0.0, 1.0 - vector_weight),
        community_weight=community_weight,
    )
    graph_context = retriever.get_last_graph_context(results) if isinstance(retriever, GraphEnhancedRetriever) else {}
    return [result.to_legacy_dict() for result in results], graph_context


def _save_uploaded_files(current_session: Dict[str, Any], uploaded_files: List[Any]) -> tuple[int, int]:
    if not uploaded_files:
        return 0, 0

    session_dir = Path("data") / "uploads" / sanitize_session_name(current_session["name"])
    session_dir.mkdir(parents=True, exist_ok=True)

    saved_count = 0
    skipped_existing = 0
    existing_paths = {doc.get("saved_path") for doc in current_session.get("uploaded_docs") or []}
    for uploaded in uploaded_files:
        target_path = session_dir / uploaded.name
        if target_path.exists():
            skipped_existing += 1
            if str(target_path) not in existing_paths:
                current_session.setdefault("uploaded_docs", []).append(
                    {
                        "file_name": uploaded.name,
                        "file_type": getattr(uploaded, "type", "") or "",
                        "file_size": target_path.stat().st_size,
                        "saved_path": str(target_path),
                    }
                )
            continue

        data = uploaded.read()
        target_path.write_bytes(data)
        current_session.setdefault("uploaded_docs", []).append(
            {
                "file_name": uploaded.name,
                "file_type": getattr(uploaded, "type", "") or "",
                "file_size": len(data),
                "saved_path": str(target_path),
            }
        )
        saved_count += 1

    return saved_count, skipped_existing


def _render_history(current_session: Dict[str, Any]) -> None:
    history = current_session.get("rag_history") or []
    if not history:
        st.info("No QA history yet.")
        return
    for item in history[-8:]:
        st.markdown(
            f"**Q ({item.get('created_at', '')}) [{item.get('retrieval_mode', 'vector_only')}]**  \n{item.get('question', '')}"
        )
        st.markdown(f"**A**  \n{item.get('answer_text', '')}")
        citations = item.get("citations") or []
        if citations:
            st.caption("Citations: " + " | ".join(c.get("file_name") or "unknown" for c in citations[:3]))
        st.markdown("---")


def main() -> None:
    st.set_page_config(page_title="LLM-Generalized Graph RAG", layout="wide")
    _ensure_session_state()

    st.title("LLM-Generalized Graph RAG")
    st.caption(
        "Default mode: generalized LLM graph extraction. Weak graph is only degraded fallback/debug, "
        "and domain adapters stay experimental."
    )

    session_names = list(st.session_state.sessions.keys())
    current_name = st.session_state.current_session
    if current_name not in session_names:
        current_name = session_names[0]
        st.session_state.current_session = current_name

    st.sidebar.header("Session")
    new_session_name = st.sidebar.text_input("new session", placeholder="enter a new session name")
    if st.sidebar.button("create session"):
        name = (new_session_name or "").strip()
        if not name:
            st.sidebar.warning("Please enter a session name.")
        elif name in st.session_state.sessions:
            st.sidebar.warning("That session already exists.")
        else:
            st.session_state.sessions[name] = _default_session(name)
            st.session_state.current_session = name
            _persist()
            st.sidebar.success(f"Created session: {name}")

    selected_session = st.sidebar.selectbox(
        "current session",
        options=session_names,
        index=session_names.index(st.session_state.current_session),
    )
    if selected_session != st.session_state.current_session:
        st.session_state.current_session = selected_session
        _persist()

    current_session = st.session_state.sessions[st.session_state.current_session]
    current_session.setdefault("graph_build_config", _default_graph_build_config())
    graph_build_config = current_session["graph_build_config"]

    st.sidebar.header("Chunking")
    current_session["chunk_size"] = st.sidebar.slider(
        "chunk_size", min_value=100, max_value=2000, value=int(current_session.get("chunk_size") or 500), step=100
    )
    current_session["chunk_overlap"] = st.sidebar.slider(
        "chunk_overlap", min_value=0, max_value=500, value=int(current_session.get("chunk_overlap") or 50), step=10
    )

    st.sidebar.header("Graph Build")
    graph_build_config["graph_extraction_strategy"] = st.sidebar.selectbox(
        "graph extraction strategy",
        options=["generic_llm_primary", "generic_weak_graph"],
        index=0 if (graph_build_config.get("graph_extraction_strategy") or "generic_llm_primary") == "generic_llm_primary" else 1,
        format_func=lambda value: (
            "generic_llm_primary (default generalized mainline)"
            if value == "generic_llm_primary"
            else "generic_weak_graph (degraded fallback / debug only)"
        ),
        help="Default mainline is LLM-generalized graph extraction. generic_weak_graph is only for degraded fallback or debug inspection.",
    )
    graph_build_config["domain_adapter"] = st.sidebar.selectbox(
        "domain adapter",
        options=["none", "recruitment"],
        index=0 if (graph_build_config.get("domain_adapter") or "none") == "none" else 1,
        help="Experimental only. Adapters are not merged into the default generalized graph pipeline.",
    )
    graph_build_config["enable_legacy_rule_backbone"] = st.sidebar.checkbox(
        "legacy rule backbone (deprecated / debug only)",
        value=bool(graph_build_config.get("enable_legacy_rule_backbone", False)),
        disabled=True,
        help="Deprecated. The generalized graph pipeline no longer merges rule backbones into the primary graph.",
    )
    graph_build_config["enable_graph_llm_extraction"] = st.sidebar.checkbox(
        "enable LLM generalized graph extraction",
        value=bool(graph_build_config.get("enable_graph_llm_extraction", True)),
    )
    graph_build_config["graph_extraction_model"] = st.sidebar.text_input(
        "graph extraction model",
        value=graph_build_config.get("graph_extraction_model") or "gpt-4o-mini",
    )
    graph_build_config["enable_graph_verifier"] = st.sidebar.checkbox(
        "enable graph verifier",
        value=bool(graph_build_config.get("enable_graph_verifier", True)),
    )
    graph_build_config["enable_graph_verifier_llm"] = st.sidebar.checkbox(
        "enable LLM verifier on borderline facts",
        value=bool(graph_build_config.get("enable_graph_verifier_llm", False)),
    )
    graph_build_config["enable_community_index"] = st.sidebar.checkbox(
        "enable community index",
        value=bool(graph_build_config.get("enable_community_index", True)),
    )

    st.sidebar.header("Retrieval")
    retrieval_mode = st.sidebar.selectbox(
        "retrieval_mode",
        options=[
            "graph_enhanced_llm_community",
            "graph_enhanced",
            "vector_only",
            "hybrid_rerank",
            "hybrid",
            "sparse",
        ],
        index=0,
    )
    top_k = st.sidebar.slider("top_k", min_value=2, max_value=8, value=4, step=1)
    graph_hops = st.sidebar.slider("graph_hops", min_value=1, max_value=2, value=1, step=1)
    graph_top_k = st.sidebar.slider("graph_top_k", min_value=2, max_value=12, value=8, step=1)
    community_top_k = st.sidebar.slider("community_top_k", min_value=2, max_value=8, value=4, step=1)
    vector_weight = st.sidebar.slider("vector_weight", min_value=0.1, max_value=0.9, value=0.78, step=0.02)
    community_weight = st.sidebar.slider("community_weight", min_value=0.0, max_value=0.4, value=0.14, step=0.02)

    uploaded_files = st.sidebar.file_uploader(
        "upload documents",
        type=["pdf", "docx", "xlsx", "md", "txt"],
        accept_multiple_files=True,
    )
    if st.sidebar.button("save uploads"):
        saved_count, skipped_existing = _save_uploaded_files(current_session, uploaded_files or [])
        if saved_count > 0:
            process_current_session_for_chat(current_session)
            _persist()
            st.sidebar.success(f"Saved {saved_count} file(s) and rebuilt indexes.")
        elif skipped_existing > 0:
            st.sidebar.info("Files already exist; no duplicates were written.")
        else:
            st.sidebar.warning("Please choose files to upload.")

    if st.sidebar.button("rebuild indexes"):
        process_current_session_for_chat(current_session)
        _persist()

    vector_info = current_session.get("vector_index_info") or {}
    graph_info = current_session.get("graph_index_info") or {}

    st.subheader("Current Session Status")
    st.write(f"- session: **{current_session['name']}**")
    st.write(f"- uploaded_docs: **{len(current_session.get('uploaded_docs') or [])}**")
    st.write(f"- vector_index_ready: **{'yes' if vector_info else 'no'}**")
    if graph_info:
        st.write(
            "- graph_index_ready: **yes** "
            f"(entities={graph_info.get('total_entities')}, relations={graph_info.get('total_relations')}, communities={graph_info.get('total_communities', 0)})"
        )
        st.write(
            "- graph_defaults: "
            f"`requested_strategy={graph_info.get('graph_extraction_strategy', 'generic_llm_primary')}` "
            f"`effective_strategy={graph_info.get('effective_graph_extraction_strategy', 'generic_llm_primary')}` "
            f"`domain_adapter={graph_info.get('domain_adapter', 'none')}` "
            f"`requested_domain_adapter={graph_info.get('requested_domain_adapter', 'none')}`"
        )
        st.write(
            f"- build_mode: **{graph_info.get('build_mode', 'unknown')}** "
            f"(llm_extraction={graph_info.get('enable_graph_llm_extraction')}, verifier={graph_info.get('enable_graph_verifier')}, community={graph_info.get('enable_community_index')})"
        )
        if graph_info.get("fallback_triggered"):
            st.warning(
                "Graph build fell back to degraded weak extraction: "
                + ", ".join(graph_info.get("fallback_reasons") or [])
            )
        if graph_info.get("graph_warning"):
            st.warning(f"graph warning: {graph_info.get('graph_warning')}")
        extraction_meta = graph_info.get("extraction_meta") or {}
        if extraction_meta:
            st.write(
                "- extraction_meta: "
                f"`avg_entities_per_chunk={extraction_meta.get('avg_entities_per_chunk', 0)}` "
                f"`avg_relations_per_chunk={extraction_meta.get('avg_relations_per_chunk', 0)}` "
                f"`llm_success_chunk_ratio={extraction_meta.get('llm_success_chunk_ratio', 0)}` "
                f"`graph_groundedness_rate={extraction_meta.get('graph_groundedness_rate', 0)}`"
            )
            st.write(
                "- source_distribution: "
                f"`{extraction_meta.get('source_distribution', {})}`"
            )
    else:
        st.write("- graph_index_ready: **no**")

    with st.expander("Uploaded Documents", expanded=False):
        docs = current_session.get("uploaded_docs") or []
        if not docs:
            st.write("No documents uploaded yet.")
        for doc in docs:
            st.write(f"- {doc.get('file_name')} ({doc.get('file_size')} bytes)")

    st.subheader("History")
    _render_history(current_session)

    st.subheader("Ask")
    query_text = st.text_input("question")
    if st.button("run qa"):
        if not (query_text or "").strip():
            st.warning("Please enter a question.")
        elif not current_session.get("vector_index_info"):
            st.warning("This session has not been indexed yet.")
        else:
            try:
                retrieved_chunks, graph_context = _run_retrieval(
                    current_session,
                    query=query_text,
                    mode=retrieval_mode,
                    top_k=top_k,
                    graph_hops=graph_hops,
                    graph_top_k=graph_top_k,
                    community_top_k=community_top_k,
                    vector_weight=vector_weight,
                    community_weight=community_weight,
                )
                if not retrieved_chunks:
                    st.info("No supporting context was retrieved.")
                else:
                    answer_text, used_citations = generate_rag_answer(
                        question=query_text,
                        retrieved_chunks=retrieved_chunks,
                        model_name=None,
                        graph_context=graph_context,
                        retrieval_mode=retrieval_mode,
                    )
                    current_session["rag_result"] = {
                        "question": query_text,
                        "answer_text": answer_text,
                        "citations": used_citations,
                        "retrieved_chunks": retrieved_chunks,
                        "graph_context": graph_context,
                        "retrieval_mode": retrieval_mode,
                    }
                    current_session.setdefault("rag_history", []).append(
                        {
                            "question": query_text,
                            "answer_text": answer_text,
                            "citations": used_citations,
                            "retrieval_mode": retrieval_mode,
                            "created_at": datetime.now().isoformat(timespec="seconds"),
                        }
                    )
                    _persist()
                    st.success("QA completed.")
            except Exception as exc:  # noqa: BLE001
                st.error(str(exc))

    latest_result = current_session.get("rag_result") or {}
    if latest_result:
        st.subheader("Latest Answer")
        st.markdown(latest_result.get("answer_text", ""))

        with st.expander("Supporting Chunks", expanded=True):
            for idx, item in enumerate(latest_result.get("retrieved_chunks") or [], start=1):
                chunk = item.get("chunk") or {}
                st.markdown(
                    f"**#{idx} {chunk.get('file_name')} | chunk={chunk.get('chunk_id')} | score={float(item.get('score') or 0.0):.3f}**"
                )
                st.write(chunk.get("text") or "")

        graph_context = latest_result.get("graph_context") or {}
        if graph_context:
            with st.expander("Graph / Community Trace", expanded=False):
                st.write("Matched entities:")
                for entity in graph_context.get("matched_entities") or []:
                    st.write(
                        f"- {entity.get('name')} ({entity.get('type')}, score={float(entity.get('score', 0.0)):.3f}, source={entity.get('source')})"
                    )
                st.write("Relations:")
                for relation in graph_context.get("relations") or []:
                    st.write(
                        f"- {relation.get('head')} --{relation.get('relation')}--> {relation.get('tail')} "
                        f"[chunk={relation.get('chunk_id')}, verified={relation.get('verification_status')}]"
                    )
                st.write("Communities:")
                for community in graph_context.get("communities") or []:
                    st.write(f"- {community.get('community_id')}: {community.get('community_label') or community.get('summary')}")
                    st.write(f"  summary: {community.get('community_summary') or community.get('summary')}")
                    for fact in (community.get("key_facts") or [])[:3]:
                        st.write(f"  fact: {fact}")
                    for uncertainty in (community.get("uncertainties") or [])[:2]:
                        st.write(f"  uncertainty: {uncertainty}")
                st.write("Trace:")
                for line in graph_context.get("trace") or []:
                    st.write(f"- {line}")


if __name__ == "__main__":
    main()
