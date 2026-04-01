# LLMproject2: Graph RAG Community Upgrade

This project upgrades the existing Vector RAG baseline into a lightweight but complete graph-enhanced system:

- keep the original document parsing, chunking, FAISS vector indexing, QA, and evaluation pipeline
- keep the original `vector_only` and `graph_enhanced` paths for regression and comparison
- add rule-based graph extraction as the backbone
- add optional LLM graph extraction for entity / relation / attribute completion
- add verifier filtering so graph facts can be rejected before entering the final graph index
- add local community detection and grounded community summaries
- add online `graph + community` retrieval through `graph_enhanced_llm_community`

## Main Files

- `app.py`
  - Streamlit entrypoint
  - upload files, build indexes, switch retrieval modes, inspect graph/community trace
- `build_session_index.py`
  - CLI index builder
- `core/document_processing.py`
  - PDF / DOCX / XLSX / MD / TXT parsing
- `core/chunk_processing.py`
  - chunk splitting and persistence
- `core/vector_retrieval.py`
  - SentenceTransformer + FAISS indexing and dense retrieval
- `core/entity_extraction.py`
  - rule-based entity / relation extraction backbone
- `core/llm_graph_extraction.py`
  - optional LLM extraction supplement
- `core/graph_normalization.py`
  - merge rule + LLM graph facts into one normalized schema
- `core/graph_verifier.py`
  - relation verification and rejection
- `core/community_index.py`
  - community detection and grounded summaries
- `core/graph_store.py`
  - graph/community persistence and lookup
- `core/graph_retrieval.py`
  - entity linking, graph expansion, community matching
- `core/retrievers.py`
  - `vector_only / sparse / hybrid / hybrid_rerank / graph_enhanced / graph_enhanced_llm_community`
- `core/llm_answering.py`
  - structured prompt injection with entities, relations, communities, and chunks
- `rag_eval.py`
  - retrieval and answer evaluation

## Install

```bash
pip install -r requirements.txt
```

## Environment variables

If you want LLM extraction / answer generation (and optional LangSmith / OpenWeather integrations), create a local `.env`:

```env
OPENAI_API_KEY=your_key
# OPENAI_BASE_URL=https://your-proxy.example.com/v1
```

Recommended:

- Copy `.env.example` to `.env` and fill in keys.
- Never commit `.env` (already ignored by `.gitignore`).

## Build Index

CLI build:

```bash
python build_session_index.py --session "评测会话"
```

Optional switches:

```bash
python build_session_index.py `
  --session "评测会话" `
  --graph-extraction-model gpt-4o-mini `
  --enable-graph-verifier-llm
```

You can also build from the Streamlit UI after uploading documents.

Artifacts:

- `data/metadata/<session>/parsed_docs.json`
- `data/metadata/<session>/chunks.json`
- `data/vectorstores/<vectorstore_key>/index.faiss`
- `data/vectorstores/<vectorstore_key>/index_meta.json`
- `data/graphs/<session>/graph_index.json`

## Retrieval Modes

- `vector_only`
  - original dense baseline
- `graph_enhanced`
  - original graph-enhanced retrieval without community retrieval
- `graph_enhanced_llm_community`
  - upgraded mode with LLM extraction artifacts, verifier-filtered graph, and community-aware retrieval

## Offline Pipeline

1. parse documents
2. split into chunks
3. build FAISS vector index
4. rule-based graph extraction
5. optional LLM graph extraction
6. normalization and schema merge
7. verifier filtering
8. community detection and grounded summaries
9. persist final `graph_index.json`

## Online Pipeline

1. vector retrieval gets seed chunks
2. query entity extraction and entity linking
3. graph expansion over linked entities
4. community matching from entities, query text, and seed chunks
5. fuse vector, graph, and community candidates
6. build structured answer context:
   - matched entities
   - relevant relations
   - relevant communities
   - supporting chunks
   - graph trace
7. ask the LLM for the final grounded answer

## Run UI

```bash
streamlit run app.py
```

## Evaluate

Compare vector baseline, old graph mode, and upgraded community mode:

```bash
python rag_eval.py `
  --session "评测会话" `
  --cases eval_cases_graph.json `
  --modes vector_only graph_enhanced graph_enhanced_llm_community `
  --output-dir eval_outputs_graph_upgrade_compare `
  --graph-hops 1 `
  --graph-top-k 8 `
  --community-top-k 4 `
  --vector-weight 0.78 `
  --community-weight 0.14
```

Answer-level evaluation:

```bash
python rag_eval.py `
  --session "评测会话" `
  --cases eval_cases_graph.json `
  --modes graph_enhanced graph_enhanced_llm_community `
  --with-answer `
  --answer-model gpt-4o-mini `
  --output-dir eval_outputs_graph_upgrade_answer_compare
```

Reports:

- `eval_report.json`
- `eval_report.md`

## Graph Index Schema

`data/graphs/<session>/graph_index.json` includes:

- `entities`
  - `entity_id / name / type / aliases / confidence / chunk_ids / sources`
- `relations`
  - `relation_id / head / head_id / relation / tail / tail_id / chunk_id / evidence / confidence / sources / verification_status`
- `attributes`
  - attribute facts extracted by the LLM channel
- `chunk_entity_map`
  - `chunk_id -> [entity_id, ...]`
- `entity_to_chunks`
  - `entity_id -> [chunk_id, ...]`
- `adjacency`
  - `entity_id -> [{relation, target, chunk_id, evidence, confidence, verification_status}]`
- `rejected_relations`
  - verifier-filtered relations that did not enter the final graph
- `communities`
  - `community_id / entity_ids / chunk_ids / summary / key_facts / representative_relations / representative_chunks`
- `community_membership`
  - `entity_id -> [community_id, ...]`
- `community_to_chunks`
  - `community_id -> [chunk_id, ...]`
- `chunk_to_communities`
  - `chunk_id -> [community_id, ...]`
- `community_summaries`
  - compact summary cache used by retrieval and answering

Current evaluation snapshot on `eval_cases_graph.json`:

- `vector_only`
  - `hit@1=0.500`, `mrr=0.736`
- `graph_enhanced`
  - `relation_cov@3=0.583`, `verified_rel=1.000`
- `graph_enhanced_llm_community`
  - `community_cov=0.601`, `answer_kw_recall=0.861` on answer eval

This is still a lightweight engineering Graph RAG, not the full Microsoft GraphRAG stack:

- no community hierarchy
- no global/local/map-reduce search stack
- no graph database dependency

But it is no longer plain RAG with metadata tagging. The graph and community layers now participate in:

- offline graph construction
- verifier-controlled graph inclusion
- online candidate expansion
- fusion scoring
- structured answer grounding
