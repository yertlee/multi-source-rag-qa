# 任务：在当前 LLMproject2 基础上，升级为“LLM 图抽取 + Verifier + Community Summaries”的更泛化 Graph-Enhanced RAG

不要先给我泛泛的建议，也不要只输出设计说明。
请你**直接基于当前项目代码做工程级改造**，完成一版**可运行、可回退、可评测、可讲解**的升级版本。

本次任务不是从零重写，也不是做一个脱离当前项目结构的小 demo，而是要在当前已经跑通的轻量 Graph RAG 基础上，继续升级为：

> **规则骨架抽取 + LLM 图抽取补全 + Verifier 校验 + Community Detection + Community Summaries + 在线 graph/community 融合检索**

---

## 一、你必须先理解当前项目现状

当前项目已经不是普通 RAG 雏形，而是一版已经落地的轻量 Graph-Enhanced RAG。
请基于这个前提继续开发，而不是推翻重做。

### 当前已有的主干与文件

至少已经有以下模块：

- `app.py`
  - Streamlit 前端入口
  - 支持会话、上传文档、构建索引、切换检索模式问答
- `build_session_index.py`
  - CLI 索引入口
- `core/document_processing.py`
  - 多格式文档解析
- `core/chunk_processing.py`
  - chunk 切分与落盘
- `core/vector_retrieval.py`
  - SentenceTransformer + FAISS 向量索引构建与向量检索
- `core/entity_extraction.py`
  - 当前轻量规则式实体/关系抽取
- `core/graph_store.py`
  - 图谱索引保存 / 加载 / 基础查询
- `core/graph_retrieval.py`
  - query entity extraction / entity linking / 邻居扩展 / graph candidate chunk retrieval
- `core/retrievers.py`
  - 当前包含 `vector_only / sparse / hybrid / hybrid_rerank / graph_enhanced`
- `core/llm_answering.py`
  - 当前已经支持把 `Matched Entities / Relevant Relations / Graph Trace` 注入 prompt
- `core/indexing_pipeline.py`
  - 当前离线建库主链已经会：文档解析 -> chunk -> 向量索引 -> graph index
- `rag_eval.py`
  - 当前已经支持普通评测与 graph 评测
- `eval_cases_graph.json`
  - 图增强专项评测集
- `eval_cases_high_quality.json`
  - 普通高质量评测集
- `README.md`
  - 当前项目说明文档

### 当前 graph 方案的优点

当前项目已经实现了：

- 保留原始 Vector RAG 主干
- 新增图谱持久化
- 在线 `graph_enhanced` 检索模式
- query -> vector seeds -> graph expansion -> candidate fusion
- `Matched Entities / Relevant Relations / Graph Trace` 注入回答阶段
- 基础评测闭环

### 当前最大短板

当前 `graph` 的图构建仍然主要依赖 `core/entity_extraction.py` 的规则抽取，因此：

- 对当前测试文本有效
- 但泛化不足
- schema 偏领域定制
- 对开放领域、多样表达、跨句关系的适应性弱
- 还没有 verifier 过滤
- 还没有 community detection
- 还没有 community summaries
- 还没有 community-aware retrieval

---

## 二、本次升级的总目标

请将当前项目升级为：

### 最终目标形态

**Vector RAG 主干 + 规则骨架抽取 + LLM 图抽取补全 + Verifier + Community Summaries + 现有 graph_enhanced 链路升级版**

也就是：

### 离线建库阶段

文档解析  
-> chunk 切分  
-> 向量索引  
-> 规则骨架抽取  
-> LLM 图抽取补全  
-> 实体/关系规范化与融合  
-> verifier 校验过滤  
-> 图索引构建  
-> community detection  
-> community summaries  
-> 持久化保存 graph/community index

### 在线问答阶段

query  
-> vector retrieval 先拿 seed chunks  
-> entity linking  
-> graph expansion  
-> community matching / community retrieval  
-> vector + graph + community 融合重排  
-> 把 chunks + entities + relations + community summaries 一起喂给 LLM  
-> 最终回答

---

## 三、硬性约束（必须遵守）

### 1. 不允许推翻当前主链
必须保留：

- `vector_only`
- `graph_enhanced`
- 当前 `app.py` 主交互逻辑
- 当前 `rag_eval.py` 基本入口
- 当前 `build_session_knowledge_base(...)` 主调用方式

### 2. 不允许做成完全陌生的新项目结构
可以新增模块，但不要把当前已有职责打碎重写。
要尽量沿用现有目录：
- `core/...`
- `app.py`
- `rag_eval.py`
- `README.md`

### 3. 不要先做小 demo
直接做相对完整的工程实现，但允许你按阶段提交代码。
每一步都要能继续向最终链路收敛。

### 4. 当前阶段不要引入 Neo4j
本次升级不使用 Neo4j。
图仍然使用当前轻量本地持久化方案（JSON/本地 graph artifacts）。
重点是升级：
- 图抽取质量
- 验证质量
- community summaries
- 在线融合检索

### 5. 规则抽取必须保留
`core/entity_extraction.py` 不能删除。
它应继续作为：
- 高精度骨架抽取通道
- 候选生成器
- fallback 方案

### 6. LLM 抽取必须强约束、可回溯
不能做成“自由发挥式抽图”。
所有实体/关系都必须尽量带：
- `chunk_id`
- `source_doc`
- `evidence_span`
- `confidence`

### 7. verifier 必须加入主链
不是只生成 verifier 日志，而是要影响最终是否入图。

### 8. community summaries 必须 grounded
社区摘要不能胡编，必须来源于：
- 社区内代表实体
- 社区内高权重 relations
- 社区内代表性 chunks
- 社区内 evidence

### 9. 所有新增能力都要可评测
最后必须补充：
- 代码
- 配置/开关
- README
- 评测指标
- 评测输出说明

---

## 四、你需要完成的核心能力

---

# A. 新增 LLM 图抽取器

## 目标
在当前规则抽取之外，增加一条更泛化的 LLM extraction 通道，用于：

- 实体抽取
- 关系抽取
- 属性抽取
- 必要时抽少量 entity description
- 输出严格结构化结果

## 建议新增文件

- `core/llm_graph_extraction.py`

## 建议实现的核心类与函数

例如：

- `LLMGraphExtractor`
- `extract_from_chunk(...)`
- `extract_batch(...)`
- `build_candidate_entities(...)`
- `parse_extraction_response(...)`

## 关键要求

### 1. 先做候选约束，再做 LLM 抽取
不要让 LLM 在整段文本里自由枚举全世界的实体和关系。

请先构建候选：
- 使用现有规则抽取结果作为高精度种子
- 额外补充：noun phrases / heading candidates / time / number / list items / table cells 等轻量候选
- 将候选实体列表提供给 LLM
- 让 LLM 优先在这些候选内做实体确认和关系判断
- 允许 LLM 补充少量候选外实体，但必须降低置信度

### 2. 输出必须是严格 JSON
建议格式如下：

```json
{
  "entities": [
    {
      "mention": "杭州",
      "canonical_name": "杭州",
      "type": "CITY",
      "description": "城市实体",
      "aliases": ["杭州市"],
      "confidence": 0.94,
      "evidence_span": "杭州岗位报名截止时间为4月20日18:00"
    }
  ],
  "relations": [
    {
      "subject": "杭州",
      "subject_type": "CITY",
      "relation": "has_deadline",
      "object": "4月20日18:00",
      "object_type": "TIME",
      "confidence": 0.92,
      "evidence_span": "杭州岗位报名截止时间为4月20日18:00",
      "is_cross_sentence": false
    }
  ],
  "attributes": [
    {
      "entity": "数字政务助理岗",
      "attribute": "requires_skill",
      "value": "跨部门沟通",
      "confidence": 0.88,
      "evidence_span": "岗位需要较强的跨部门沟通能力"
    }
  ],
  "abstentions": []
}
```

### 3. Prompt 必须强约束
提示词里必须明确要求模型：
- 只根据当前 chunk 文本抽取
- 不得补充文本外知识
- 不确定时宁可 abstain
- relation 名称尽量使用有限 schema
- 每条 relation 都尽量带 evidence_span
- 输出必须能被程序直接解析

### 4. LLM 不可用时必须 graceful fallback
如果没有 key、模型失败、响应异常，不能让整条建库失败。
应自动回退到：
- 仅规则抽取
- 或 LLM extraction 置空

---

# B. 新增图规范化与融合层

## 目标
把：
- 规则抽取结果
- LLM 抽取结果
- 属性抽取结果

融合为统一的图表示，供 graph store 和 retrieval 使用。

## 建议新增文件

- `core/graph_normalization.py`

## 建议实现的能力

例如：
- `canonicalize_entity_name(...)`
- `normalize_entity_record(...)`
- `normalize_relation_record(...)`
- `map_relation_to_schema(...)`
- `merge_rule_and_llm_extractions(...)`
- `dedupe_entities(...)`
- `dedupe_relations(...)`

## 关键要求

### 1. 实体规范化
至少做：
- 大小写 / 空白 / 标点统一
- alias 合并
- canonical name 归一
- mention 去重
- source 标记（rule / llm / merged）

### 2. 关系规范化
LLM 可能会输出多种近义关系，请统一映射到有限 schema。
建议保留：
- `relation_raw`
- `relation`

可考虑的统一 schema 示例：
- `mentions`
- `related_to`
- `belongs_to`
- `located_in`
- `has_deadline`
- `requires`
- `offers`
- `has_attribute`
- `uses`
- `causes`

### 3. 属性统一表示
属性可以：
- 保留在 `attributes`
- 或转成 relation（如 `entity --has_attribute--> value`）

但最终必须让 retrieval 能利用它们。

### 4. 融合策略必须明确
建议：
- 规则高置信结果优先保留
- LLM 用于补齐长尾关系和泛化实体
- 冲突项不要直接覆盖，后面交给 verifier 或冲突决策策略

---

# C. 新增 Graph Verifier

## 目标
降低 LLM 抽取产生的幻觉关系，把图质量做稳。

## 建议新增文件

- `core/graph_verifier.py`

## 建议实现的核心类与函数

例如：
- `GraphRelationVerifier`
- `verify_relation(...)`
- `verify_batch(...)`

## 要求

### 1. verifier 只做判别，不做自由生成
输入：
- `subject`
- `relation`
- `object`
- `evidence_span`
- `chunk_text`

输出：
- `SUPPORTED`
- `PARTIALLY_SUPPORTED`
- `UNSUPPORTED`
- `confidence`
- `reason`

### 2. 进入主图的关系必须满足
至少满足：
- 有 evidence_span
- 置信度不低于阈值
- verifier 结果不是 `UNSUPPORTED`

### 3. 允许保留“弱关系 / 候选关系”机制
如果你认为工程可控，可以区分：
- 主图关系
- 弱图关系（候选）

但如果这会把当前项目搞得太复杂，可以先做简化版：
- 通过 verifier 的进主图
- 未通过的丢弃

### 4. verifier 必须接入主链，而不是只打日志
它的结果必须真实影响：
- `graph_index.json` 内容
- retrieval 可用关系集合
- 统计信息

---

# D. 扩展 GraphStore 与 graph payload schema

## 目标
让当前 `core/graph_store.py` 同时支持：
- 规则+LLM 融合图
- verifier 元数据
- community 信息

## 关键要求
在尽量保持兼容的前提下，扩展 graph payload。

### 当前已有核心字段
- `entities`
- `relations`
- `chunk_entity_map`
- `entity_to_chunks`
- `adjacency`

### 需要新增的建议字段
- `attributes`
- `entity_alias_map`
- `relation_schema_stats`
- `communities`
- `community_membership`
- `community_to_chunks`
- `community_summaries`
- `extraction_meta`

### community 字段建议格式

```json
{
  "communities": [
    {
      "community_id": "comm_001",
      "entity_ids": ["..."],
      "chunk_ids": ["..."],
      "top_relations": [
        {
          "subject": "...",
          "relation": "...",
          "object": "...",
          "evidence_chunk_id": "..."
        }
      ],
      "label": "报名流程与时间节点",
      "summary": "该社区主要描述城市岗位的报名、截止时间与材料要求。",
      "key_facts": ["..."],
      "uncertainties": ["..."],
      "evidence_chunk_ids": ["..."]
    }
  ]
}
```

### extraction_meta 建议包含
- 是否启用 rule extraction
- 是否启用 llm extraction
- 是否启用 verifier
- rule 抽取实体数 / 关系数
- llm 抽取实体数 / 关系数
- verifier 通过关系数 / 拒绝关系数
- community 数量
- 构建耗时

---

# E. 改造离线建库流程：把新链路接进 indexing pipeline

## 目标
修改 `core/indexing_pipeline.py`，把以下链路真正接进去：

文档解析  
-> chunk 切分  
-> 向量索引  
-> 规则抽取  
-> LLM 抽取  
-> 规范化融合  
-> verifier 过滤  
-> 图索引构建  
-> community detection  
-> community summaries  
-> 落盘保存

## 要求

### 1. 建议增加配置开关
例如在 `build_session_knowledge_base(...)` 中增加可选参数：
- `enable_graph_llm_extraction: bool = True`
- `enable_graph_verifier: bool = True`
- `enable_community_index: bool = True`
- `community_algorithm: str = "greedy_modularity"`

也可放到配置对象里，但务必保持当前调用兼容。

### 2. 失败时要能回退
- LLM 抽取失败 -> 仅规则图
- verifier 失败 -> 至少不要让建库整体崩
- community 生成失败 -> 不阻塞已有 graph index 生成

### 3. 结果必须正式写入 graph index
不能只是运行期内存结构。

---

# F. 新增 Community Detection 与 Community Summaries

## 目标
在当前轻量图上增加社区发现和社区摘要，但仍保持轻量工程化，不去复刻微软 GraphRAG 的全套 global search / map-reduce。

## 建议新增文件

- `core/community_index.py`

## 需要实现的能力

例如：
- `build_community_index(...)`
- `detect_communities(...)`
- `select_community_representative_chunks(...)`
- `summarize_community(...)`
- `match_query_to_communities(...)`

## 关键要求

### 1. 社区发现优先使用图算法，不要用 LLM 聚类
建议优先：
- `networkx.algorithms.community.greedy_modularity_communities`

如依赖可控，也可选 Louvain，但不要引入太重的外部系统。

### 2. 社区发现的输入图
应基于：
- entity 节点
- verified relations
- 可选 relation weight / co-occurrence weight

### 3. 为每个社区选择代表证据
不要把整个社区所有 chunk 都丢给 LLM。
建议先选：
- top entities
- top relations
- representative chunks
- chunk diversity

### 4. community summaries 必须 grounded
生成社区摘要时，输入给 LLM 的应包括：
- 社区 top entities
- 社区 top relations
- 社区 representative chunks
- 社区主题候选关键词

输出建议是结构化 JSON，例如：

```json
{
  "community_label": "报名流程与时间节点",
  "community_summary": "该社区主要描述各城市岗位的报名流程、截止时间和材料要求。",
  "key_facts": [
    "北京岗位报名截止时间为4月15日18:00",
    "上海岗位报名截止时间为4月18日18:00"
  ],
  "uncertainties": [
    "部分岗位纸质材料要求存在描述不完全一致的情况"
  ]
}
```

### 5. community summary 不能跨社区乱写
只允许使用当前社区提供的 evidence。

### 6. 允许 community summary 缺失
如果某社区证据太弱，允许 summary 为空或非常简短。
不要硬写一段看起来流畅但不 grounded 的描述。

---

# G. 升级在线检索：让 community 进入 graph_enhanced 链路

## 目标
不是只离线生成 community，而是让它在 query 阶段真正参与候选构建。

## 需要改造的重点文件
- `core/graph_retrieval.py`
- `core/retrievers.py`
- 必要时 `app.py`

## 新的在线 graph_enhanced 主流程建议

1. 向量检索拿初始 seed chunks
2. 从 query 与 seed chunks 中做 entity linking
3. 图扩展召回 entity-related chunks
4. 做 community matching / community retrieval
5. 将三类候选融合：
   - vector candidates
   - graph candidates
   - community-derived candidates
6. 统一打分、去重、重排
7. 输出给回答模块

## 你需要实现的 community retrieval
建议至少支持：
- 从 matched entities 命中 community
- 从 query embedding / text overlap 命中 community summary
- 从 seed chunk 覆盖的实体社区回溯 community

## 建议新增 community score
例如综合：
- entity overlap
- relation overlap
- summary lexical overlap
- representative chunk overlap
- query-community embedding similarity（如你认为成本可接受）

然后把 `community_score` 融合进最终排序。

## `graph_enhanced` 的最终融合建议保留以下思路
继续保留现有的：
- vector score
- graph score
- entity bonus
- relation bonus
- overlap bonus

在此基础上新增：
- community bonus
- community support count

但注意：
**不要让 community 完全盖过 vector 主干。**
当前仍然建议保持：
- vector-first, graph/community-augmented

---

# H. 升级回答阶段：注入 community context

## 目标
让 `core/llm_answering.py` 不仅能看：
- Supporting Chunks
- Matched Entities
- Relevant Relations
- Graph Trace

还可以看：
- Relevant Communities
- Community Summaries
- Community Key Facts

## 要求

### 1. prompt 仍然要 grounded
明确要求回答模型：
- 只能根据 chunks + graph context + community summaries 回答
- community summaries 只是辅助组织，不得覆盖文本证据
- 如果 community summary 与原始 chunks 不一致，以 chunk evidence 为准

### 2. 结构化注入建议
可以把上下文组织成：
- User Query
- Matched Entities
- Relevant Relations
- Relevant Communities
- Community Key Facts
- Supporting Chunks

### 3. 不要让 prompt 过载
社区摘要不应无上限注入。
建议控制：
- top community 数量
- 每个 community 摘要长度
- 每个 community key facts 数量

---

# I. 扩展评测：补齐“图抽取质量 + community 价值 + 最终回答质量”

## 目标
当前 `rag_eval.py` 已有：
- Hit@k
- Recall@k
- MRR
- EntityCov@k
- RelationCov@k
- CrossChunk@k
- Avg Trace
- Keyword Recall
- F1
- ROUGE-L

请继续扩展，使其能评估：
- LLM 图抽取是否更泛化
- verifier 是否提升质量
- community summaries 是否带来增益

## 至少新增以下指标中的一部分

### 1. 抽取层指标（强烈建议）
如果可以基于评测样本定义 gold graph facts，请加入：
- entity extraction precision / recall / F1
- relation extraction precision / recall / F1

如果当前无法大规模标 gold，可先在小规模 graph 专项 case 中加入：
- expected entities
- expected relations

并进行评估。

### 2. community 层指标（建议）
增加类似：
- `CommunityHit@k`
- `CommunityFactCov`
- `CommunitySummaryGroundingRate`

至少要能评估：
- query 命中的社区是否相关
- 社区摘要是否覆盖 gold facts

### 3. verifier 作用指标
至少统计：
- verifier 过滤前 relation 数
- verifier 过滤后 relation 数
- 被拒绝 relation 比例
- 过滤后 relation coverage 变化

### 4. 最终回答层继续保留
必须继续保留并对比：
- Keyword Recall
- F1
- ROUGE-L
- Citation grounding / file hit
- Unsupported answer rate

## 评测模式建议新增
在不破坏现有模式基础上，可以增加：
- `graph_enhanced_llm`
- `graph_enhanced_llm_community`

或者保持外部模式名不变，但让 `graph_enhanced` 支持不同开关组合。

## 最低要求
必须能跑出以下对比中的至少一组：
- `vector_only`
- 旧版 `graph_enhanced`
- 新版 `graph_enhanced`（带 llm extraction / verifier / community）

---

## 五、建议新增或改造的文件清单

你不一定必须完全按这个命名，但职责必须存在。

### 建议新增
- `core/llm_graph_extraction.py`
- `core/graph_normalization.py`
- `core/graph_verifier.py`
- `core/community_index.py`

### 必须改造
- `core/indexing_pipeline.py`
- `core/graph_store.py`
- `core/graph_retrieval.py`
- `core/retrievers.py`
- `core/llm_answering.py`
- `app.py`
- `rag_eval.py`
- `README.md`

### 可选改造
- `build_session_index.py`
- `requirements.txt`

---

## 六、工程实现要求

### 1. 开关化设计
新增能力尽量做成可配置开关，避免一刀切。
例如：
- `enable_graph_llm_extraction`
- `enable_graph_verifier`
- `enable_community_index`
- `enable_community_retrieval`

### 2. 保持当前项目可运行
即使：
- 没有 API key
- LLM 抽取失败
- verifier 失败
- community summary 失败

整个项目仍应能：
- 正常构建向量索引
- 正常保留规则图
- 正常在线问答
- 正常评测

### 3. 不要过度引入重量依赖
优先使用：
- 标准库
- 当前项目已有依赖
- `networkx`（如果还没有，可谨慎加入）

不要引入：
- Neo4j
- 外部服务端图库
- 很重的大模型图框架
- 难以在当前项目中直接跑通的新平台

### 4. 注意持久化兼容
新 graph index 写盘后，旧逻辑不要全挂。
尽量让老字段仍然可读。

### 5. 注意 prompt token 控制
社区摘要和 relations 注入后，回答 prompt 可能膨胀。
请主动控制注入预算。

---

## 七、推荐的落地顺序（按这个顺序实现）

请不要乱序大改，优先按以下顺序推进：

### 阶段 1：LLM 图抽取器 + 规范化融合
先打通：
- `rule extraction`
- `llm extraction`
- `normalization`
- 新 graph payload

### 阶段 2：Verifier
把 verifier 接入主图构建逻辑，使图质量受控。

### 阶段 3：Community Detection + Community Summaries
先完成离线 community index。

### 阶段 4：Community-aware Retrieval
把 community 真实接进在线 `graph_enhanced` 链路。

### 阶段 5：Answering + Eval + README
最后把回答层、评测层、说明文档全部补齐。

---

## 八、最终必须交付的内容

完成后，你必须交付以下内容，而不是只给口头说明：

### 1. 真实代码修改
必须直接改项目代码，而不是只写方案。

### 2. 可运行链路
要能说明：
- 如何构建索引
- 如何启用新 graph 能力
- 如何跑在线问答
- 如何跑评测

### 3. README 更新
README 必须补充：
- 新增模块说明
- 新增离线建图流程
- community 流程说明
- 配置项说明
- 运行命令
- 评测命令

### 4. 评测输出
至少说明：
- 新指标如何看
- 对比模式如何运行
- 新版 graph/community 是否带来收益

### 5. 最终汇报
在你完成代码后，请按以下结构输出汇报：

#### （1）改了哪些文件
逐文件说明改动要点。

#### （2）新链路是什么
说明：
- 离线建图链路
- 在线检索链路
- 回答链路

#### （3）如何运行
给出可复制命令。

#### （4）如何评测
给出可复制命令。

#### （5）当前实现边界
坦诚说明：
- 做到了什么
- 还没做什么
- 哪些地方为了轻量工程化做了简化

---

## 九、明确禁止事项

请不要做以下事情：

### 1. 不要重新做一个全新“GraphRAG demo 项目”
必须是在当前项目上升级。

### 2. 不要只生成 graph json 然后说完成了
图必须接入在线 retrieval。

### 3. 不要只加 community 文件但不接 retrieval
community 不是摆设，必须有在线价值。

### 4. 不要只让 LLM 自由总结 community
必须 grounded。

### 5. 不要让 verifier 只存在于日志
必须真实影响是否入图。

### 6. 不要引入 Neo4j
当前不是重点。

### 7. 不要为了“看起来高级”把项目搞得无法运行
轻量、稳健、能跑通、能评测，比堆复杂性更重要。

---

## 十、完成标准（你必须对照自检）

在最终交付前，请你自检以下问题：

### A. 离线阶段
- 是否已经同时保留规则抽取与 LLM 抽取？
- 是否做了 normalization？
- verifier 是否真实影响入图？
- community 是否被构建并写盘？

### B. 在线阶段
- `graph_enhanced` 是否真的利用了 community？
- community 是否影响最终 candidate ranking？
- graph/community 结果是否真实进入 LLM prompt？

### C. 评测阶段
- 是否增加了新指标或至少增加了 community 相关统计？
- 是否能对比旧 graph_enhanced 与新 graph_enhanced？

### D. 工程质量
- 无 key 时是否可 fallback？
- README 是否完整更新？
- 命令是否可直接复制运行？

只有当这些问题大多数都能回答“是”时，才算完成。

---

## 十一、你现在就开始做

请不要先只回复我“计划怎么做”。
直接进入代码级改造，并在完成后统一给出：

1. 修改的文件清单  
2. 每个文件的核心改动  
3. 运行方式  
4. 评测方式  
5. 当前实现边界  

目标不是论文式空谈，而是**真正把当前 LLMproject2 升级成更泛化、但仍然轻量可控的 Graph-Enhanced RAG 工程版本。**
