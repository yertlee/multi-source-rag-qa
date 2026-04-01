from __future__ import annotations

import re
import unicodedata
from typing import Any, Dict, List


TIME_PATTERN = re.compile(
    r"^(?:20\d{2}[/-])?\d{1,2}[/-]\d{1,2}(?:\s+\d{1,2}:\d{2}(?::\d{2})?)?$"
    r"|^(?:20\d{2}\s*年\s*)?\d{1,2}\s*月\s*\d{1,2}\s*日(?:\s*\d{1,2}:\d{2}(?::\d{2})?)?$"
    r"|^\d{1,2}:\d{2}(?::\d{2})?$"
)
NUMBER_PATTERN = re.compile(
    r"^\d+(?:\.\d+)?\s*(?:%|个|人|次|项|页|章|条|小时|分钟|秒|天|周|月|年|GB|MB|TB|ms|s|kg|km|m|mL|万元|亿元)?$",
    re.IGNORECASE,
)
ROLE_PATTERN = re.compile(
    r"(?:岗位|职位|角色|专员|助理|协调员|研究员|工程师|经理|主任|总监|顾问|官员|leader|manager|engineer|analyst|director|officer)$",
    re.IGNORECASE,
)
ORG_PATTERN = re.compile(
    r"(?:公司|集团|大学|学院|研究院|实验室|委员会|部门|中心|研究所|学校|医院|office|team|committee|agency|lab|laboratory|department|institute|university|company|group)$",
    re.IGNORECASE,
)
LOCATION_PATTERN = re.compile(
    r"(?:省|市|区|县|镇|乡|村|路|街|大道|园区|校区|大厦|园|city|province|district|county|campus|park|road|street)$",
    re.IGNORECASE,
)
SECTION_PATTERN = re.compile(
    r"(?:section|chapter|appendix|overview|summary|faq|note|步骤|流程|概览|附录|问答|说明|总结)$",
    re.IGNORECASE,
)
EVENT_PATTERN = re.compile(
    r"(?:会议|论坛|发布会|讲座|活动|项目|训练|实验|评审|报名|面试|投标|签约|event|conference|meeting|release|training|experiment)$",
    re.IGNORECASE,
)
ARTIFACT_PATTERN = re.compile(
    r"(?:文件|文档|报告|系统|平台|模块|接口|模型|原型|规范|手册|工具|dashboard|api|sdk|system|platform|module|report|manual|tool|model)$",
    re.IGNORECASE,
)
METHOD_PATTERN = re.compile(
    r"(?:方法|算法|框架|流程|机制|策略|pipeline|workflow|method|algorithm|framework|approach)$",
    re.IGNORECASE,
)
DATASET_PATTERN = re.compile(
    r"(?:数据集|语料|样本|题库|benchmark|dataset|corpus|collection)$",
    re.IGNORECASE,
)
METRIC_PATTERN = re.compile(
    r"(?:指标|精度|准确率|召回率|延迟|时延|分数|score|metric|accuracy|precision|recall|latency|throughput)$",
    re.IGNORECASE,
)
PRODUCT_PATTERN = re.compile(
    r"(?:产品|服务|套件|应用|客户端|助手|product|service|suite|app|client|assistant)$",
    re.IGNORECASE,
)
POLICY_PATTERN = re.compile(
    r"(?:政策|条例|办法|规定|规则|制度|policy|regulation|guideline|protocol)$",
    re.IGNORECASE,
)
TASK_PATTERN = re.compile(
    r"(?:任务|事项|工单|议题|需求|里程碑|task|ticket|issue|requirement|milestone)$",
    re.IGNORECASE,
)
PERSON_PATTERN = re.compile(r"(?:先生|女士|老师|教授|博士|同学|主任)$")
QUESTION_LIKE_PATTERN = re.compile(r"(?:什么|为什么|如何|多少|几个|是否|what|why|how|when)", re.IGNORECASE)
PUNCT_DENSE_PATTERN = re.compile(r"[，。；;,:、?？!！]")


def normalize_entity_name(name: str) -> str:
    text = unicodedata.normalize("NFKC", (name or "").strip())
    if not text:
        return ""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"^[#*\-]+", "", text).strip()
    text = re.sub(r"^\d+[.)、]\s*", "", text)
    text = text.strip(" ,:;，。；（）()[]{}<>《》“”\"'`")
    return text


def normalize_aliases(name: str, entity_type: str) -> List[str]:
    base = normalize_entity_name(name)
    if not base:
        return []
    aliases = {base, base.lower(), base.replace(" ", "")}
    if entity_type in {"organization", "product", "artifact", "method"}:
        aliases.add(base.replace("-", " "))
        aliases.add(base.replace("_", " "))
    if entity_type in {"time", "number"}:
        aliases.add(base.replace(" ", ""))
    return sorted(alias for alias in aliases if alias)


def is_time_like(name: str) -> bool:
    value = normalize_entity_name(name)
    return bool(value and TIME_PATTERN.fullmatch(value))


def is_number_like(name: str) -> bool:
    value = normalize_entity_name(name)
    return bool(value and NUMBER_PATTERN.fullmatch(value))


def infer_entity_type(name: str) -> str:
    value = normalize_entity_name(name)
    if not value:
        return "other"
    lowered = value.lower()
    if is_time_like(value):
        return "time"
    if is_number_like(value):
        return "number"
    if PERSON_PATTERN.search(value):
        return "person"
    if ORG_PATTERN.search(value):
        return "organization"
    if LOCATION_PATTERN.search(value):
        return "location"
    if ROLE_PATTERN.search(value):
        return "role"
    if SECTION_PATTERN.search(lowered):
        return "document_section"
    if EVENT_PATTERN.search(value):
        return "event"
    if POLICY_PATTERN.search(lowered):
        return "policy"
    if TASK_PATTERN.search(lowered):
        return "task"
    if METHOD_PATTERN.search(lowered):
        return "method"
    if DATASET_PATTERN.search(lowered):
        return "dataset"
    if METRIC_PATTERN.search(lowered):
        return "metric"
    if PRODUCT_PATTERN.search(lowered):
        return "product"
    if ARTIFACT_PATTERN.search(lowered):
        return "artifact"
    if re.search(r"\b(?:API|SDK|CLI|GUI|RAG|LLM|BERT|GPT)\b", value, re.IGNORECASE):
        return "artifact"
    if re.search(r"(framework|pipeline|system|platform|module|tool|service|protocol)", lowered):
        return "artifact"
    if re.fullmatch(r"[\u4e00-\u9fff]{2,4}", value):
        return "person"
    return "concept"


def is_noise_entity(name: str) -> bool:
    value = normalize_entity_name(name)
    if not value:
        return True
    if len(value) < 2 or len(value) > 48:
        return True
    if QUESTION_LIKE_PATTERN.search(value):
        return True
    if len(PUNCT_DENSE_PATTERN.findall(value)) >= 2:
        return True
    if value.count(" ") >= 5:
        return True
    if value.endswith(("吗", "呢", "么", "?")):
        return True
    return False


def quality_gate_entity(name: str) -> bool:
    value = normalize_entity_name(name)
    if not value or is_noise_entity(value):
        return False
    return len(value) >= 2


def extract_graph_elements_from_chunk(chunk: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "chunk_id": chunk.get("chunk_id"),
        "source_doc": chunk.get("file_name"),
        "entities": [],
        "relations": [],
        "attributes": [],
        "events": [],
        "abstentions": [],
        "meta": {"status": "legacy_disabled", "extractor": "none"},
    }
