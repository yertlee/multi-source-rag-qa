# 任务：基于当前 LLMproject2 完成方案 2 —— 在普通 RAG 基础上升级为完整的轻量 Graph RAG

不要先给我泛泛的设计建议，也不要只输出方案说明。  
请你**直接进入代码级改造**，在我当前的 `LLMproject2` 项目基础上，完成一版**完整闭环、可运行、可评测、可讲解**的轻量 Graph RAG 升级版。  
完成后再统一汇报改动内容、运行方式、评测入口和结果。

---

## 一、项目背景与当前基础

当前项目本质上是一个普通 RAG 系统，已经具备比较完整的标准链路。根据现有工程结构，至少包括以下能力或同类模块：

- 文档处理：`document_processing.py`
- 分块处理：`chunk_processing.py`
- 向量检索：`vector_retrieval.py`
- 检索封装：`retrievers.py`
- LLM 回答：`llm_answering.py`
- 评测：`rag_eval.py`
- 数据目录中已有：
  - vectorstores
  - metadata / chunks
  - eval outputs
  - 以及其他普通 RAG 产物

这说明当前项目不是从零开始，而是一个已经具备普通 RAG 主干的工程。

本次任务**不是推翻重做**，而是要在此基础上完成：

> **保留原有普通 RAG 主干 + 新增轻量实体关系图 + 让图谱进入在线检索链路 + 最终形成 Graph-Enhanced RAG 的完整版本**

---

## 二、总目标

请把当前项目升级为一版**完整的轻量 Graph RAG 系统**，满足以下原则：

### 1. 保留原有普通 RAG 主干
必须尽量复用现有的：
- 文档解析
- chunk 切分
- 向量索引
- 向量检索
- LLM 回答
- 评测框架

不要为了“看起来更高级”就推翻当前工程重写一套。

### 2. 新增轻量知识图谱层
必须新增并真正落地：
- 实体抽取
- 关系抽取
- chunk -> entities 映射
- entity -> chunks 映射
- entity graph adjacency
- graph retrieval / graph expansion

### 3. 图谱必须融入主链路，而不是外挂
图谱层不能只是“离线生成一个 json 看看”，而必须真正参与在线查询阶段的候选构建。  
最终查询流程必须变成：

**用户问题 → 向量检索 + 图检索 / 图扩展 → 融合重排 → LLM 回答**

### 4. 目标是轻量工程版 Graph RAG，不是微软完整版 GraphRAG
这次不要求做以下重型内容：
- community detection
- hierarchical community summaries
- global search / local search / DRIFT 全套
- map-reduce 式全局问答
- 重型图数据库工作流

本次实现重点放在：

- entity-centric retrieval
- relation-aware expansion
- graph-enhanced candidate fusion
- 保持工程复杂度可控
- 保证与现有普通 RAG 项目自然融合

---

## 三、最终必须交付的系统形态

你最终交付的必须是一版**完整升级后的系统**，不是某个局部 demo。  
至少需要包含以下四大部分：

---

## A. 离线索引阶段：图谱构建

在现有文档处理 / chunk 处理完成后，新增正式的图谱索引流程。

### 必做内容
1. 从每个 chunk 中抽取实体
2. 从每个 chunk 中抽取实体间关系
3. 建立以下图谱数据结构：
   - entity list
   - relation / triple list
   - chunk -> entities 映射
   - entity -> chunks 反向映射
   - graph adjacency
4. 把这些结果保存为可持久化、可复用的图谱索引文件

### 强制要求
- 不要只是运行期间的临时变量
- 必须能落盘保存
- 必须支持重复加载
- 不允许每次查询时都重新抽取实体/关系
- 要有统一 schema，不要零散存储

---

## B. 在线检索阶段：图增强检索

在线查询时，不能只做向量检索，必须把图谱层真正接入检索主链路。

### 必做内容
对于用户 query，系统至少要支持以下流程：

1. 对 query 做实体识别 / query entity extraction
2. 将 query 中的实体尽量链接到已有图谱实体
3. 从命中的实体出发做图扩展（至少支持 1-hop，最好可配置到 2-hop）
4. 根据图扩展结果找到相关 chunk
5. 与原始向量召回结果进行融合
6. 形成统一候选上下文
7. 再交给 LLM 回答

### 允许采用的轻量实现方式
可以采用以下任一实现方式或组合，但必须真的接入主链路：

- query entity extraction + exact/fuzzy entity match
- vector top-k 先召回，再从这些 chunk 中提取实体进行图扩展
- query 命中图实体后，直接通过 entity -> chunks 反向召回
- graph neighbor expansion 后再补召回更多 chunks
- 融合向量结果与图谱结果后统一重排

### 强制要求
图谱层必须对最终候选构建产生实际影响，而不是只做日志展示或调试输出。

---

## C. 回答阶段：结构化上下文注入

`llm_answering.py` 或对应回答模块必须改造。  
不要再只把若干 chunk 平铺给 LLM。

### 要求
给 LLM 的上下文尽量结构化，建议包含：

- User Query
- Matched Entities
- Relevant Relations / Triples
- Supporting Chunks
- 可选：graph retrieval trace（简洁版）

### 目标
让回答阶段体现出：
- 不是简单的“相似 chunk 拼接”
- 而是“图关系 + 文本证据”共同支持回答
- 证据路径更清晰
- 复杂问题的支持更强

---

## D. 评测阶段：普通 RAG vs Graph RAG 对比

必须改造现有 `rag_eval.py` 或现有评测链路，做出**真正的对比评测**。

### 至少要支持比较
1. 原始普通 RAG
2. 轻量 Graph RAG

如果原项目已有：
- pure_vector
- sparse
- hybrid

则可以继续保留这些模式，并新增：
- graph_enhanced
- 或 `light_graph_rag`

### 评测建议增加的维度
至少从以下维度中实现若干个：
- answer correctness / quality
- entity coverage
- relation coverage
- citation / support consistency
- multi-hop question performance
- cross-chunk aggregation quality

### 强制要求
必须体现：

> Graph RAG 不是概念替换，而是通过评测能观察到其在复杂问题、关系问题、跨 chunk 聚合问题上的潜在增益。

---

## 四、推荐主路线（必须优先采用）

本次改造请优先走下面这条路线，不要跑偏：

# 主路线
**保留原向量检索主干 + 新增轻量实体关系图 + 图扩展召回 + 融合重排**

即：

### 建议的在线主流程
1. 原向量检索得到 top-k chunks
2. 对 query 做实体识别，或从 top-k chunk 中抽取相关实体
3. 在图中进行 1-hop / 2-hop 邻居扩展
4. 找到更多相关 chunks
5. 与原向量召回结果合并
6. 去重、打分、重排
7. 输出给 LLM

### 不建议你走的路线
- 不要重构成纯图数据库问答系统
- 不要直接照搬微软 GraphRAG 全流程
- 不要只做离线 graph json 生成
- 不要只写 notebook / 实验脚本
- 不要把重点放在图可视化前端

---

## 五、代码层必须完成的改造

请基于当前项目实际结构落地，具体文件名可以适当调整，但职责必须存在。

---

## 1. 新增图谱构建模块

请新增类似模块（命名可微调，但职责必须具备）：

- `entity_extraction.py`
- `graph_store.py`
- `graph_retrieval.py`

### 各模块职责建议

#### `entity_extraction.py`
负责：
- 从 chunk 文本中抽取实体
- 从 chunk 文本中抽取关系 / 三元组
- 清洗和标准化实体
- 输出统一 schema 的结构化数据

#### `graph_store.py`
负责：
- 保存 / 加载 graph artifacts
- 管理图谱索引产物
- 提供 entity / relation / adjacency / chunk 映射查询接口

#### `graph_retrieval.py`
负责：
- query entity extraction
- 图实体匹配
- 邻居扩展
- 通过 graph 结果找到相关 chunks
- 输出 graph retrieval candidates 及其简洁 trace 信息

---

## 2. 改造现有检索调度层

请重点改造 `retrievers.py` 或现有检索封装模块。

### 最终至少支持以下模式
- `vector_only`
- `graph_enhanced`

如果已有 hybrid/sparse，可以继续保留。

### `graph_enhanced` 模式必须包含
- 向量召回
- 图扩展召回
- 融合逻辑
- 去重逻辑
- 排序逻辑

### 融合逻辑要求
不要简单拼接。  
至少实现一个合理、清晰、可解释的融合策略，例如：

- 向量分数归一化
- graph hit score
- entity exact/fuzzy 命中加权
- hop 距离惩罚
- relation 匹配加权
- 最终融合分数

即便是轻量实现，也要有明确可读的规则。

---

## 3. 改造回答生成层

请改造 `llm_answering.py` 或其等效模块，使其支持输入：

- 普通支持 chunks
- 命中的实体列表
- 命中的关系三元组
- graph retrieval trace（简洁版即可）

### 目标
让最终回答体现：
- 基于文本证据
- 同时基于图关系增强
- 能更好支持复杂查询和跨 chunk 聚合

---

## 4. 改造索引 / 构建入口

如果当前项目已有 build / ingest / index pipeline，请把图谱构建正式并入索引流程。

### 要求
- 不是手动临时运行一个独立脚本就结束
- 而是让图谱成为正式索引产物的一部分
- 支持文档更新后重新构建图谱索引
- 保持与项目原有 build/index 习惯一致

可以新增单独命令，但必须和主工程流程整合良好。

---

## 5. 改造评测模块

请扩展 `rag_eval.py` 或当前已有评测逻辑，新增 graph 模式实验。

### 要求
- 能跑现有评测集
- 如有必要，可补充一部分更适合 graph rag 的问题
- 输出结果要能比较普通 RAG 与 Graph RAG

如果项目里当前已有：
- markdown 报告
- json 报告
- 表格输出

请沿用原有风格，尽量保持一致。

---

## 六、统一数据结构要求

请设计清晰、统一、可读、可调试的数据结构，不要散乱存储。

至少应包含以下几类：

---

### 1. entities
建议格式：

```json
{
  "entity_id": "entity_001",
  "name": "xxx",
  "type": "xxx",
  "description": "optional",
  "chunk_ids": ["chunk_1", "chunk_5"]
}
```

---

### 2. relations / triples
建议格式：

```json
{
  "head": "xxx",
  "relation": "xxx",
  "tail": "xxx",
  "chunk_id": "chunk_1",
  "source_doc": "doc_01"
}
```

---

### 3. chunk_entity_map
建议格式：

```json
{
  "chunk_1": ["entity_a", "entity_b"]
}
```

---

### 4. entity_to_chunks
建议格式：

```json
{
  "entity_a": ["chunk_1", "chunk_8"]
}
```

---

### 5. adjacency
建议格式：

```json
{
  "entity_a": [
    {
      "relation": "xxx",
      "target": "entity_b"
    }
  ]
}
```

---

## 七、工程实现要求

### 1. 优先复用现有代码
不要为了“看起来高级”重写整个项目。  
目标是**升级**现有普通 RAG，而不是另起炉灶。

### 2. 代码必须可运行
不要只改文档或伪代码。  
必须真正落地为可执行代码。

### 3. 风格一致
新增模块尽量遵循当前项目风格：
- 命名风格
- 配置风格
- 目录结构风格
- 输出文件风格

### 4. 配置化
图相关能力尽量支持配置，例如：
- 是否启用 graph retrieval
- hop 数
- vector top-k
- graph top-k
- 融合权重
- 是否输出 graph trace

### 5. 保留普通 RAG 回退能力
必须保留一个普通模式，便于：
- 对比实验
- 回归测试
- 排查问题

---

## 八、你不能做的事

### 禁止事项
1. 不要只实现实体抽取 demo
2. 不要只生成 graph json 但不接入检索链路
3. 不要只做前端图谱可视化
4. 不要只给设计文档不改代码
5. 不要把重点放在 notebook 式实验
6. 不要为了 graph 而破坏原有普通 RAG 主干
7. 不要把项目改成只能 graph 检索、不能普通检索
8. 不要给我一个“后续还可以继续做”的半成品当最终结果
9. 不要直接上重型图数据库，除非当前项目已有明显依赖且必要
10. 不要把这次任务做成“只有离线图谱，没有在线检索接入”

---

## 九、最终必须交付的内容

代码改造完成后，请统一输出一份清晰的最终说明，至少包括以下内容：

---

### 1. 文件改动清单
明确说明：
- 新增了哪些文件
- 修改了哪些文件
- 每个文件负责什么

---

### 2. 新系统主流程说明
请明确描述：

#### 离线阶段
- 原文档如何处理
- chunk 如何生成
- 实体 / 关系如何抽取
- 图谱索引如何保存

#### 在线阶段
- query 如何进行实体识别
- 图实体如何匹配
- 如何做图扩展
- 如何与向量检索融合
- 最终如何组织上下文给 LLM

---

### 3. 运行方式
给出可以直接运行的命令或步骤，例如：
- 如何构建普通向量索引
- 如何构建图谱索引
- 如何启动 graph rag 问答
- 如何切换普通模式与 graph 模式
- 如何运行评测

---

### 4. 数据产物说明
说明 graph artifacts：
- 存放目录
- 文件格式
- 每类文件的含义

---

### 5. 评测入口与结果
如果可以跑通，请给出：
- 实际评测结果
- 普通 RAG 与 Graph RAG 的对比

如果环境限制不能完整跑完，也必须补齐：
- 评测入口
- 配置方式
- 输出格式
- 如何对比

---

### 6. 关键设计解释
请说明：
- graph-enhanced retrieval 的具体实现方式
- 融合分数如何计算
- 为什么这版属于轻量 Graph RAG
- 它与纯向量 RAG 的关键差异是什么

---

## 十、优先级要求

### 第一优先级
把**图谱真正接入在线检索主链路**

### 第二优先级
把**评测对比补齐**

### 第三优先级
优化代码结构、说明文档与可维护性

注意：  
这次任务不是做局部 demo，不是做概念验证脚本，而是做一个：

> **完整、轻量、工程可落地的 Graph RAG 升级版**

---

## 十一、验收标准

只有满足下面这些条件，才算任务完成：

- [ ] 原有普通 RAG 仍可运行
- [ ] 新增实体 / 关系抽取与图谱持久化
- [ ] 图谱真正进入在线检索主链路
- [ ] 查询时有 `graph_enhanced` 或等效模式
- [ ] 回答时可利用图结构信息
- [ ] 评测支持普通 RAG vs Graph RAG 对比
- [ ] 有清晰的改造说明、运行方式、数据产物说明
- [ ] 最终交付不是半成品，而是完整闭环版本

如果只是完成其中一部分，不算最终完成。

---

## 十二、工作方式要求

请你按下面方式推进：

1. 先阅读当前项目结构
2. 找出普通 RAG 主链路入口
3. 在不破坏现有工程的前提下融入图谱模块
4. 完成代码改造
5. 跑通至少基础链路
6. 补齐评测入口
7. 最后统一输出改造清单、运行方式、评测说明与结果

如果过程中发现某个模块名与我描述的不完全一致，请以当前项目实际代码为准，但必须保证最终功能与本任务要求对齐。

---

## 十三、补充要求（重要）

- 请优先追求“完整闭环”，不要追求花哨概念。
- 本次目标是工程升级版 Light Graph RAG，不是研究型巨系统。
- 允许实现保持轻量，但不允许只停留在离线图谱生成。
- 图谱必须真正参与在线召回和候选构建。
- 如需新增配置项，请统一纳入当前项目已有配置体系。
- 如需新增数据目录，请遵循当前项目既有目录风格。
- 如需新增模式名，请命名清晰，例如：
  - `graph_enhanced`
  - `light_graph_rag`
- 若存在多种可选实现，请优先选择：
  - 对当前项目侵入性较小
  - 可维护性更高
  - 容易跑通
  - 便于评测的方案
- 最终输出中，必须明确说明：
  - 普通 RAG 与 Graph RAG 的差异点
  - 为什么这次改造属于轻量 Graph RAG，而不是普通 RAG 上随便加点 metadata
  - 为什么它不是微软完整版 GraphRAG，但又已经具备图增强检索的本质特征

---

## 十四、最后强调

这次任务的核心不是做一个小 demo，也不是做一个“图谱生成脚本”，而是：

> **在当前普通 RAG 项目上，完成一版真正接入在线检索链路的轻量 Graph RAG 完整工程升级**

请直接开始阅读项目并改造代码。  
不要先停留在泛泛建议层面。  
等你完成代码改造后，再统一向我汇报：
- 改了哪些文件
- 如何运行
- 如何评测
- 普通 RAG 与 Graph RAG 的差异
- 这版系统的关键实现细节
