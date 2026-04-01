from __future__ import annotations

import re
from typing import Any, Dict, List

from ..entity_extraction import infer_entity_type, normalize_aliases, normalize_entity_name


CITY_NAMES = [
    "北京",
    "上海",
    "杭州",
    "成都",
    "广州",
    "深圳",
    "苏州",
    "南京",
    "天津",
    "重庆",
    "武汉",
    "西安",
    "长沙",
    "青岛",
    "宁波",
]

POSITION_SUFFIXES = ("岗", "岗位", "职位", "专员", "助理", "联络岗", "协调岗", "研究岗", "研究员", "运营岗")
SKILL_TERMS = ("普通话", "SQL", "Excel", "Python", "写作能力", "沟通能力", "社会工作", "社区治理")
REQUIREMENT_TERMS = ("政策分析写作样例", "纸质材料", "轮班", "值班", "值守", "宿舍", "本科及以上", "大专及以上")
BENEFIT_TERMS = ("宿舍", "补贴", "福利", "待遇", "住宿")


class RecruitmentDomainAdapter:
    name = "recruitment"

    def extract_from_chunk(self, chunk: Dict[str, Any]) -> Dict[str, Any]:
        text = (chunk.get("text") or "").strip()
        entities: List[Dict[str, Any]] = []
        relations: List[Dict[str, Any]] = []
        attributes: List[Dict[str, Any]] = []
        events: List[Dict[str, Any]] = []

        for city in CITY_NAMES:
            if city in text:
                entities.append(self._make_entity(city, "location", chunk, city))

        for match in re.finditer(r"([\u4e00-\u9fffA-Za-z0-9]{2,36}(?:岗|岗位|职位|专员|助理|联络岗|协调岗|研究岗|研究员|运营岗))", text):
            role = normalize_entity_name(match.group(1))
            if role:
                entities.append(self._make_entity(role, "role", chunk, match.group(0)))

        for term in SKILL_TERMS:
            if term in text:
                entities.append(self._make_entity(term, "task", chunk, term))
        for term in REQUIREMENT_TERMS:
            if term in text:
                entities.append(self._make_entity(term, "policy", chunk, term))

        for city in CITY_NAMES:
            if city not in text:
                continue
            for match in re.finditer(rf"{re.escape(city)}[：:]\s*(.*?)(?=(?:{'|'.join(CITY_NAMES)})[：:]|$)", text, re.S):
                body = match.group(1)
                for role_match in re.finditer(r"([\u4e00-\u9fffA-Za-z0-9]{2,36}(?:岗|岗位|职位|专员|助理|联络岗|协调岗|研究岗|研究员|运营岗))\s*(\d{{1,4}})\s*人", body):
                    role, count = role_match.groups()
                    relations.append(self._make_relation(city, "located_in", role, chunk, role_match.group(0)))
                    relations.append(self._make_relation(role, "has_quantity", f"{count}人", chunk, role_match.group(0)))
                total_match = re.search(r"(?:总计|合计|共)\s*(\d{1,4})\s*人", body)
                if total_match:
                    relations.append(self._make_relation(city, "has_quantity", f"{total_match.group(1)}人", chunk, total_match.group(0)))

        for line in text.splitlines():
            if "报名" in line and re.search(r"\d", line):
                events.append(
                    {
                        "event_name": "报名",
                        "participants": [],
                        "time": normalize_entity_name(line),
                        "location": None,
                        "evidence_span": line[:240],
                        "confidence": 0.62,
                        "chunk_id": chunk.get("chunk_id"),
                        "source_doc": chunk.get("file_name"),
                        "source": "adapter_rule",
                    }
                )

        for term in BENEFIT_TERMS:
            if term in text:
                attributes.append(
                    {
                        "entity": "招聘信息",
                        "attribute": "offers",
                        "value": term,
                        "confidence": 0.58,
                        "evidence_span": term,
                        "chunk_id": chunk.get("chunk_id"),
                        "source_doc": chunk.get("file_name"),
                        "source": "adapter_rule",
                    }
                )

        return {
            "chunk_id": chunk.get("chunk_id"),
            "source_doc": chunk.get("file_name"),
            "entities": self._dedupe_entities(entities),
            "relations": self._dedupe_relations(relations),
            "attributes": attributes,
            "events": events,
            "abstentions": [],
            "meta": {
                "status": "ok",
                "adapter": self.name,
                "strategy": "experimental_domain_adapter",
                "source": "adapter_rule",
            },
        }

    def _make_entity(self, name: str, entity_type: str, chunk: Dict[str, Any], evidence: str) -> Dict[str, Any]:
        canonical = normalize_entity_name(name)
        return {
            "mention": canonical,
            "canonical_name": canonical,
            "name": canonical,
            "type": entity_type,
            "description": None,
            "aliases": normalize_aliases(canonical, infer_entity_type(canonical)),
            "confidence": 0.64,
            "evidence_span": evidence[:240],
            "chunk_id": chunk.get("chunk_id"),
            "source_doc": chunk.get("file_name"),
            "source": "adapter_rule",
        }

    def _make_relation(self, head: str, relation: str, tail: str, chunk: Dict[str, Any], evidence: str) -> Dict[str, Any]:
        return {
            "subject": normalize_entity_name(head),
            "subject_type": infer_entity_type(head),
            "relation_raw": relation,
            "relation": relation,
            "object": normalize_entity_name(tail),
            "object_type": infer_entity_type(tail),
            "confidence": 0.61,
            "evidence_span": evidence[:240],
            "chunk_id": chunk.get("chunk_id"),
            "source_doc": chunk.get("file_name"),
            "source": "adapter_rule",
            "is_cross_sentence": False,
        }

    def _dedupe_entities(self, entities: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        seen = set()
        unique: List[Dict[str, Any]] = []
        for entity in entities:
            key = normalize_entity_name(entity.get("canonical_name") or entity.get("name") or "")
            if not key or key in seen:
                continue
            seen.add(key)
            unique.append(entity)
        return unique

    def _dedupe_relations(self, relations: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        seen = set()
        unique: List[Dict[str, Any]] = []
        for relation in relations:
            key = (
                relation.get("subject"),
                relation.get("relation"),
                relation.get("object"),
                relation.get("chunk_id"),
            )
            if key in seen:
                continue
            seen.add(key)
            unique.append(relation)
        return unique
