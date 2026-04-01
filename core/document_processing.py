from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

from docx import Document
from openpyxl import load_workbook
from pypdf import PdfReader


def _parse_pdf(path: Path) -> List[Dict[str, Any]]:
    segments: List[Dict[str, Any]] = []
    reader = PdfReader(str(path))
    segment_index = 0
    for page_number, page in enumerate(reader.pages, start=1):
        text = (page.extract_text() or "").strip()
        if not text:
            continue
        segments.append(
            {
                "file_name": path.name,
                "source_type": "pdf",
                "segment_index": segment_index,
                "text": text,
                "page_number": page_number,
                "paragraph_id": None,
                "sheet_name": None,
                "row_index": None,
            }
        )
        segment_index += 1
    return segments


def _parse_docx(path: Path) -> List[Dict[str, Any]]:
    segments: List[Dict[str, Any]] = []
    doc = Document(str(path))
    segment_index = 0
    for pid, para in enumerate(doc.paragraphs, start=1):
        text = (para.text or "").strip()
        if not text:
            continue
        segments.append(
            {
                "file_name": path.name,
                "source_type": "docx",
                "segment_index": segment_index,
                "text": text,
                "page_number": None,
                "paragraph_id": pid,
                "sheet_name": None,
                "row_index": None,
            }
        )
        segment_index += 1
    return segments


def _parse_xlsx(path: Path) -> List[Dict[str, Any]]:
    segments: List[Dict[str, Any]] = []
    wb = load_workbook(filename=str(path), read_only=True, data_only=True)
    segment_index = 0
    for sheet in wb.worksheets:
        sheet_name = sheet.title
        for row_index, row in enumerate(sheet.iter_rows(values_only=True), start=1):
            cells = [str(cell) for cell in row if cell is not None]
            text = " ".join(cells).strip()
            if not text:
                continue
            segments.append(
                {
                    "file_name": path.name,
                    "source_type": "xlsx",
                    "segment_index": segment_index,
                    "text": text,
                    "page_number": None,
                    "paragraph_id": None,
                    "sheet_name": sheet_name,
                    "row_index": row_index,
                }
            )
            segment_index += 1
    return segments


def _parse_text_like(path: Path, source_type: str) -> List[Dict[str, Any]]:
    segments: List[Dict[str, Any]] = []
    content = path.read_text(encoding="utf-8", errors="ignore")
    raw_paragraphs = [p.strip() for p in content.split("\n\n")]
    if len(raw_paragraphs) <= 1:
        raw_paragraphs = [line.strip() for line in content.splitlines()]

    segment_index = 0
    paragraph_id = 1
    for para in raw_paragraphs:
        text = para.strip()
        if not text:
            continue
        segments.append(
            {
                "file_name": path.name,
                "source_type": source_type,
                "segment_index": segment_index,
                "text": text,
                "page_number": None,
                "paragraph_id": paragraph_id,
                "sheet_name": None,
                "row_index": None,
            }
        )
        segment_index += 1
        paragraph_id += 1
    return segments


def parse_documents(uploaded_docs: List[Dict[str, Any]]) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """解析已保存到磁盘的文档，返回文件元信息与 segments。"""
    file_metadatas: List[Dict[str, Any]] = []
    all_segments: List[Dict[str, Any]] = []

    for doc in uploaded_docs:
        path = Path(doc["saved_path"])
        file_name = doc.get("file_name", path.name)
        file_type = (doc.get("file_type") or "").lower()
        suffix = path.suffix.lower()

        segments_for_file: List[Dict[str, Any]] = []
        parse_status = "success"
        error_message = ""

        try:
            if suffix == ".pdf":
                segments_for_file = _parse_pdf(path)
            elif suffix == ".docx":
                segments_for_file = _parse_docx(path)
            elif suffix == ".xlsx":
                segments_for_file = _parse_xlsx(path)
            elif suffix in {".md", ".txt"}:
                segments_for_file = _parse_text_like(path, source_type=suffix.lstrip("."))
            else:
                parse_status = "failed"
                error_message = f"Unsupported file type: {suffix}"
        except Exception as e:  # noqa: BLE001
            parse_status = "failed"
            error_message = str(e)
            segments_for_file = []

        all_segments.extend(segments_for_file)

        file_meta: Dict[str, Any] = {
            "file_name": file_name,
            "file_type": file_type or suffix.lstrip("."),
            "saved_path": str(path),
            "parse_status": parse_status,
            "parsed_segment_count": len(segments_for_file),
        }
        if error_message:
            file_meta["error_message"] = error_message

        file_metadatas.append(file_meta)

    return file_metadatas, all_segments


def save_parsed_metadata_json(
    output_path: Path,
    session_name: str,
    file_metadatas: List[Dict[str, Any]],
    segments: List[Dict[str, Any]],
) -> None:
    """将解析结果保存为 JSON 文件。"""
    payload: Dict[str, Any] = {
        "session_name": session_name,
        "files": file_metadatas,
        "segments": segments,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

