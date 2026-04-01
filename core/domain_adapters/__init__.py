from __future__ import annotations

from typing import Any, Dict, List

from .recruitment_adapter import RecruitmentDomainAdapter


def get_domain_adapter(name: str | None) -> RecruitmentDomainAdapter | None:
    """Resolve an experimental domain adapter.

    Adapters are not part of the default generalized graph build path.
    They are kept only for separate experiments or debug-only entrypoints.
    """

    normalized = (name or "none").strip().lower()
    if normalized in {"", "none", "off", "disabled"}:
        return None
    if normalized == "recruitment":
        return RecruitmentDomainAdapter()
    raise ValueError(f"Unsupported domain adapter: {name}")


def run_domain_adapter(name: str | None, chunks: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    adapter = get_domain_adapter(name)
    if adapter is None:
        return []
    return [adapter.extract_from_chunk(chunk) for chunk in chunks]
