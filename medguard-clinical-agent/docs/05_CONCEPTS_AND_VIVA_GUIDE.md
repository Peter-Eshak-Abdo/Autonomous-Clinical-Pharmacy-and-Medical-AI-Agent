# 05 — Concepts Map & Viva (Oral Exam) Guide

This document maps every concept from the reference lecture and the course checklist to the exact file and function that implements it, gives the "one-sentence answer" you should be able to say in a viva, and ends with a demo script.

## 1. Concept → code map

| # | Concept | Where | Viva one-liner |
|---|---------|-------|----------------|
| 1 | **LLM abstraction / multi-provider** | `backend/llm_factory.py::get_llm()` | One env var `LLM_PROVIDER` returns a LangChain `BaseChatModel` for OpenAI (`ChatOpenAI`), Gemini (`ChatGoogleGenerativeAI`), Groq (`ChatGroq`) or OpenRouter (`ChatOpenAI` with `base_url=https://openrouter.ai/api/v1`); the rest of the code only sees the common Runnable interface. |
| 2 | **Tokens** | `backend/context_manager.py::count_tokens()` (tiktoken `cl100k_base`), `llm_factory.py::extract_usage()` | Tokens are sub-word units; we count them *before* the call with tiktoken to protect the context window and read the *exact* billed counts *after* the call from `AIMessage.usage_metadata` (`input_tokens`, `output_tokens`, `total_tokens`). |
| 3 | **Cost engineering** | `llm_factory.py::PRICING_USD_PER_1M`, `estimate_cost_usd()`, `TokenCostTracker` | cost = prompt_tokens × input_price/1M + completion_tokens × output_price/1M; the tracker is a LangChain callback that sums usage across every LLM call of a graph run, streamed to the UI meter. |
| 4 | **Context window management** | `context_manager.py::ContextWindowGuard.fit()`; used in `graph_agent.py::context_guard_node` and when packing evidence in `final_synthesizer_node` | When history exceeds the budget we keep the system prompt and the most recent turns, and replace older turns by a summary (LLM summary, or extractive summary without an LLM); evidence blocks are truncated per-item with `truncate_to_tokens()`. This prevents "lost in the middle" degradation and cost blow-up. |
| 5 | **Zero-shot prompting** | `backend/prompt_lab.py::build_prompt("zero_shot")` | Only instructions + question. |
| 6 | **One-shot** | `build_prompt("one_shot")` | One worked example (human/AI pair) is inserted before the question to show the output format. |
| 7 | **Few-shot** | `build_prompt("few_shot")` via `FewShotChatMessagePromptTemplate` | Three diverse examples (DDI, renal dose, pediatric dose) teach the pattern. |
| 8 | **Chain-of-Thought** | `build_prompt("cot")` | The system prompt asks for explicit numbered reasoning steps (`reasoning_steps` field) before the conclusion; improves multi-step clinical reasoning such as renal dosing. |
| 9 | **Structured output** | `prompt_lab.py::ClinicalAssessment` + `PydanticOutputParser` | The parser injects JSON format instructions and validates the response into a typed Pydantic object. |
| 10 | **LCEL** | `prompt_lab.py::build_chain()` → `prompt \| llm \| parser` | Runnables compose with the pipe operator; the same chain supports `.invoke`, `.ainvoke`, `.batch`, `.astream`. |
| 11 | **Embeddings & dimensionality** | `backend/rag_store.py::LocalMiniLMEmbeddings` | all-MiniLM-L6-v2 maps text to a 384-dimensional unit vector; semantically similar text → nearby vectors. |
| 12 | **Vector DB** | `rag_store.py::ClinicalKnowledgeBase` (ChromaDB `PersistentClient`, HNSW index, `hnsw:space=cosine`) | ChromaDB stores vectors + metadata on disk and performs approximate nearest-neighbour search. |
| 13 | **Cosine similarity & score threshold** | `ClinicalKnowledgeBase.search()` | similarity = 1 − cosine distance; results below `score_threshold` are dropped so weak matches never reach the LLM. |
| 14 | **Chunking & overlap** | `rag_store.py::chunk_markdown_document()` (`chunk_size=600`, `chunk_overlap=120`) | Paragraph-aware recursive splitting keeps semantic units intact; 20 % overlap avoids cutting facts at boundaries. |
| 15 | **Metadata filtering** | `search(..., drug_name=, category=)` → Chroma `where` | Narrows search to a drug or category before similarity ranking. |
| 16 | **RAG & source attribution** | `SourceAttribution` model; `final_synthesizer_node` cites `[S1]…` | Retrieved chunks are injected into the prompt and every claim is traceable to a document + similarity score. |
| 17 | **LangGraph State** | `backend/graph_state.py::ClinicalAgentState` | A typed dict shared by all nodes; reducers (`add_messages`, `operator.add`, custom merges) define how node updates combine. |
| 18 | **Nodes** | `graph_agent.py::*_node` functions | Each node is an async function `state → partial update`. |
| 19 | **Normal edges** | `build_graph()` `add_edge(START,"context_guard")`, `add_edge("rag_retriever","clinical_safety_evaluator")`, `add_edge("final_synthesizer", END)` | Unconditional transitions. |
| 20 | **Conditional edges / routing** | `route_after_guard`, `route_by_intent`, `route_after_safety` | Functions that read the state and return the next node name. |
| 21 | **Iterative self-evaluation loop** | `safety_evaluator_node` + `route_after_safety` | If the evidence/safety score < 75 and loop_count < 2, the graph cycles back to gather the missing evidence; otherwise it synthesizes. |
| 22 | **Checkpointer / memory** | `graph_agent.py::open_checkpointer()` (`AsyncSqliteSaver` → `MemorySaver` fallback) | State is persisted per `thread_id`, enabling multi-turn conversations and resumability. |
| 23 | **Tools / function calling** | `mcp_tool_agent_node` (`llm.bind_tools(hub.all_tools())`) | The LLM reads tool names, docstrings and JSON schemas and emits structured tool calls. |
| 24 | **MCP** | `mcp_servers/*.py` (`FastMCP`, `@mcp.tool()`), `backend/mcp_client.py::MCPHub` | MCP standardises how an AI app discovers and calls tools over JSON-RPC; one client can talk to many independent servers. |
| 25 | **Multi-server MCP** | `MCPHub.start()` with `MultiServerMCPClient` (3 stdio servers) | Plug-and-play: add a server entry → its tools appear in the agent and in the UI explorer without code changes. |
| 26 | **Observability (LangSmith)** | `.env` `LANGCHAIN_TRACING_V2`, `LANGCHAIN_API_KEY`, `LANGCHAIN_PROJECT`; `backend/config.py::configure_tracing()` | Traces every LLM/tool/node call with inputs, outputs, latency and tokens. |
| 27 | **Streaming** | `main.py::/api/chat/stream` (SSE via `sse-starlette`), `graph.astream(stream_mode="updates")` | The UI shows node transitions and tool calls as they happen. |
| 28 | **Guardrails** | `backend/clinical_nlp.py::check_guardrails()`; disclaimer in synthesizer | Self-harm/out-of-scope detection; mandatory disclaimer and sources. |

## 2. Likely viva questions (with answers)

1. **Why cosine similarity rather than Euclidean?** Embeddings are L2-normalised, so cosine focuses on direction (meaning) not magnitude; for unit vectors ranking by cosine and by Euclidean distance is equivalent, and cosine gives an interpretable 0–1 score for thresholding.
2. **What happens if the threshold is too high/low?** Too high → no context (the model answers without evidence; our evaluator then lowers the score and loops); too low → irrelevant chunks pollute the context and increase cost.
3. **Why chunk overlap?** Facts that straddle a chunk boundary would otherwise be split and lose meaning.
4. **What is the context window and how do you protect it?** The max tokens the model can attend to; we budget history and evidence with tiktoken and summarise/prune.
5. **Why LangGraph instead of a simple chain?** We need cycles (the safety loop), branching, shared state and persistence — a DAG chain cannot loop.
6. **How do you prevent an infinite loop?** `MAX_SAFETY_LOOPS=2` in the router plus LangGraph `recursion_limit`.
7. **Why MCP instead of plain LangChain tools?** Tools live in separate processes/teams, are language-agnostic, discoverable at runtime and reusable by any MCP client (Claude Desktop, IDEs).
8. **How is cost calculated?** From the exact token counts in `usage_metadata` and the per-model price table.
9. **Zero-shot vs CoT trade-off?** CoT spends more completion tokens (cost/latency) for better multi-step reasoning; compare live in the Prompt Lab.
10. **How do you avoid hallucinated clinical facts?** Tools return real data; the synthesizer must cite; the evaluator scores evidence coverage; without an LLM we return the raw evidence report.

## 3. Demo walkthrough script (≈ 8 minutes)

1. **Start** (`README` single command). Show `/api/health`: provider, 3 MCP servers `connected`, KB chunk count, 20 patients.
2. **MCP Explorer tab** — show 3 servers and 12 tools with their JSON schemas: "these schemas come from Python type hints and docstrings via `@mcp.tool()`".
3. **Copilot** — select patient **P003** (CKD stage 4 on warfarin) and ask *"Is ibuprofen 400 mg three times daily safe for this patient?"*
   - Watch the stepper: `context_guard → intent_router → hybrid_clinical_pipeline → clinical_safety_evaluator → final_synthesizer`.
   - Open tool cards: `get_patient_profile`, `audit_prescription_safety` (verdict UNSAFE: warfarin × NSAID major, NSAID with eGFR < 30), `check_drug_interactions`.
   - Point at source badges (renal dosing guideline, warfarin label) with similarity scores, and the token/cost meter.
4. **Safety loop** — ask *"What are the risks of dofetilide with this patient's medicines?"* (drug not in the KB): evaluator score < 75 → loops back (loop counter 1→2) fetching the FDA label → final answer labelled with its evidence score.
5. **Arabic** — *"هل يوجد تداخل دوائي بين الوارفارين والأميودارون؟"* → answer in Arabic, RTL rendering, same tools.
6. **Calculators** — *"Calculate the pediatric amoxicillin dose for P012: 90 mg/kg/day divided twice daily, max 4000 mg/day."*
7. **Semantic Search tab** — query *"high blood sugar pill kidney risk"*; move the threshold slider from 0.2 to 0.6 and show results disappearing; filter by category.
8. **Prompt Lab** — same question across Zero/One/Few/CoT; compare structure, tokens, cost, latency.
9. **LangSmith** (if key set) — open the trace tree.
10. Close with the guardrail demo: an out-of-scope question and the disclaimer.
