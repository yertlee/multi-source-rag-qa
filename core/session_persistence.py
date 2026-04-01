from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Tuple


SESSION_FILE = Path("data") / "sessions" / "sessions.json"


def load_sessions() -> Tuple[Dict[str, Any] | None, str | None, str | None]:
    if not SESSION_FILE.exists():
        return None, None, None

    try:
        data = json.loads(SESSION_FILE.read_text(encoding="utf-8"))
    except Exception as exc:  # noqa: BLE001
        return None, None, f"Failed to load sessions.json: {exc}"

    raw_sessions = data.get("sessions") or {}
    current_name = data.get("current_session")
    if not isinstance(raw_sessions, dict) or not raw_sessions:
        return None, None, "sessions.json is empty or malformed."

    sessions: Dict[str, Any] = {}
    for name, raw in raw_sessions.items():
        session: Dict[str, Any] = {
            "name": raw.get("name", name),
            "chunk_size": raw.get("chunk_size", 500),
            "chunk_overlap": raw.get("chunk_overlap", 50),
            "uploaded_docs": raw.get("uploaded_docs", []),
            "graph_build_config": raw.get("graph_build_config")
            or {
                "graph_extraction_strategy": "generic_llm_primary",
                "domain_adapter": "none",
                "enable_legacy_rule_backbone": False,
                "enable_graph_llm_extraction": True,
                "graph_extraction_model": "gpt-4o-mini",
                "enable_graph_verifier": True,
                "enable_graph_verifier_llm": False,
                "enable_community_index": True,
            },
            "vector_index_info": raw.get("vector_index_info"),
            "graph_index_info": raw.get("graph_index_info"),
            "rag_history": raw.get("rag_history", []),
        }

        parse_result = raw.get("parse_result")
        if isinstance(parse_result, dict):
            session["parse_result"] = {
                "metadata_path": parse_result.get("metadata_path"),
                "files": parse_result.get("files", []),
                "segments": [],
                "total_segments": parse_result.get("total_segments"),
            }

        chunk_result = raw.get("chunk_result")
        if isinstance(chunk_result, dict):
            session["chunk_result"] = {
                "chunks_path": chunk_result.get("chunks_path"),
                "chunk_size": chunk_result.get("chunk_size", 500),
                "chunk_overlap": chunk_result.get("chunk_overlap", 50),
                "chunks": [],
                "total_chunks": chunk_result.get("total_chunks"),
            }

        sessions[name] = session

    if not sessions:
        return None, None, "sessions.json does not contain any session."
    if current_name not in sessions:
        current_name = next(iter(sessions.keys()))
    return sessions, current_name, None


def save_sessions(sessions: Dict[str, Any], current_session_name: str) -> None:
    SESSION_FILE.parent.mkdir(parents=True, exist_ok=True)

    payload: Dict[str, Any] = {
        "current_session": current_session_name,
        "sessions": {},
    }

    for name, session in sessions.items():
        parse_result = session.get("parse_result") if isinstance(session.get("parse_result"), dict) else None
        chunk_result = session.get("chunk_result") if isinstance(session.get("chunk_result"), dict) else None

        payload["sessions"][name] = {
            "name": session.get("name", name),
            "chunk_size": session.get("chunk_size", 500),
            "chunk_overlap": session.get("chunk_overlap", 50),
            "uploaded_docs": session.get("uploaded_docs", []),
            "graph_build_config": session.get("graph_build_config")
            or {
                "graph_extraction_strategy": "generic_llm_primary",
                "domain_adapter": "none",
                "enable_legacy_rule_backbone": False,
                "enable_graph_llm_extraction": True,
                "graph_extraction_model": "gpt-4o-mini",
                "enable_graph_verifier": True,
                "enable_graph_verifier_llm": False,
                "enable_community_index": True,
            },
            "vector_index_info": session.get("vector_index_info"),
            "graph_index_info": session.get("graph_index_info"),
            "rag_history": session.get("rag_history", []),
            "parse_result": {
                "metadata_path": parse_result.get("metadata_path") if parse_result else None,
                "files": parse_result.get("files", []) if parse_result else [],
                "total_segments": parse_result.get("total_segments") if parse_result else None,
            }
            if parse_result
            else None,
            "chunk_result": {
                "chunks_path": chunk_result.get("chunks_path") if chunk_result else None,
                "chunk_size": chunk_result.get("chunk_size", 500) if chunk_result else 500,
                "chunk_overlap": chunk_result.get("chunk_overlap", 50) if chunk_result else 50,
                "total_chunks": chunk_result.get("total_chunks") if chunk_result else None,
            }
            if chunk_result
            else None,
        }

    SESSION_FILE.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def load_segments_from_metadata(metadata_path: str | Path) -> List[Dict[str, Any]]:
    path = Path(metadata_path)
    if not path.exists():
        return []

    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return []

    segments = payload.get("segments") or []
    return segments if isinstance(segments, list) else []


def load_chunks_from_file(chunks_path: str | Path) -> List[Dict[str, Any]]:
    path = Path(chunks_path)
    if not path.exists():
        return []

    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return []

    chunks = payload.get("chunks") or []
    return chunks if isinstance(chunks, list) else []
