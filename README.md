# AfyaPlus Health — Enterprise RAG-Powered Agent System

An audit-ready medical insurance verification and clinical routing agent for **AfyaPlus Health**. Raw patient input passes through a PII-masking pipeline, a LangChain orchestration core (routing + a tool-calling ReAct agent with session memory), a functional tool space (validated clinical math + a live MCP insurance bridge), and a grounded LlamaIndex knowledge vault — to produce a factually grounded, de-masked answer.

This is the Week 2 capstone for an AI Engineering course, built for AfyaPlus's Kenyan regional hubs.

## Architecture

```mermaid
flowchart TD
    A[Raw User Input] --> B["1. Privacy-Masking Middleware<br/>(Kenyan phone/email regex → tokens)"]
    B -->|anonymised string| C["2. LangChain Orchestration Core<br/>(LCEL router + tool-calling agent + session memory)"]
    C -->|dynamic tool calling| D["3. Functional Tool Space<br/>(clinical math + MCP insurance bridge)"]
    C -->|dynamic retrieval tool| E["4. Grounded LlamaIndex Knowledge Vault<br/>(Chroma vector store)"]
    D --> F[Agent Response]
    E --> F
    F --> G["5. Compliance De-Masking Layer<br/>(tokens → real values)"]
    G --> H[Final Grounded Text View]
```

This mirrors the required structural architecture exactly:

| # | Component | Implementation |
|---|---|---|
| 1 | Privacy-Masking Middleware | `src/afyaplus/privacy/masking.py` |
| 2 | LangChain Orchestration Core | `src/afyaplus/agent/{prompts,router,memory,orchestrator}.py` |
| 3 | Functional Tool Space | `src/afyaplus/tools/{clinical_math,mcp_bridge}.py` |
| 4 | Grounded LlamaIndex Knowledge Vault | `src/afyaplus/knowledge/{ingest,retriever_tool}.py` |
| 5 | Compliance De-Masking Output Layer | `PrivacyMaskingPipeline.demask()`, invoked in `pipeline.py` |

The single seam that wires all five together is `AfyaPlusPipeline.handle()` in `src/afyaplus/pipeline.py`.

## Repository layout

```
fuzzy-winner/
├── src/afyaplus/
│   ├── config.py              # Settings: model names, paths, retrieval depth
│   ├── privacy/masking.py     # PII masking/de-masking middleware
│   ├── knowledge/
│   │   ├── ingest.py          # LlamaIndex ingestion → persistent Chroma store
│   │   └── retriever_tool.py  # Query engine wrapped as a LangChain @tool
│   ├── tools/
│   │   ├── clinical_math.py   # 4 validated @tool math functions
│   │   └── mcp_bridge.py      # LangChain @tool bridging to the MCP server
│   ├── mcp_server/
│   │   └── insurance_server.py# FastMCP server (stdio transport)
│   ├── agent/
│   │   ├── prompts.py         # SystemMessage + ChatPromptTemplate
│   │   ├── router.py          # LCEL classification chain
│   │   ├── memory.py          # Per-session ChatMessageHistory store
│   │   └── orchestrator.py    # create_tool_calling_agent + AgentExecutor + memory
│   └── pipeline.py            # mask → route → agent → demask
├── knowledge_manual/           # Source guideline documents (RAG corpus)
├── scripts/build_index.py      # CLI to (re)build the persisted vector store
├── app.py                      # Interactive CLI entrypoint
└── tests/                      # pytest suite (no API key required)
```

## Setup

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS/Linux
source .venv/bin/activate

pip install -e ".[dev]"        # or: pip install -r requirements.txt

cp .env.example .env           # then paste your OPENAI_API_KEY into .env
```

## Running

```bash
# 1. Build the local knowledge vault from knowledge_manual/ (first run only;
#    subsequent runs reuse the persisted Chroma collection unless --rebuild)
python scripts/build_index.py

# 2. Talk to the assistant
python app.py
```

## Testing

```bash
pytest -q
```

The entire suite runs **without an API key or network access**: masking and clinical-math tests exercise pure logic; the router test injects LangChain's `GenericFakeChatModel`; the pipeline integration test injects fake agent/router runnables; and the MCP bridge test spins up the real local MCP server subprocess (no LLM involved) to prove the discovery-and-call path works end to end. Only the live agent path (`app.py`, `scripts/build_index.py`) needs a real `OPENAI_API_KEY`.

## Orchestration design choices

**Two routing mechanisms, deliberately kept separate.** `agent/router.py` is a fixed, `temperature=0.0` LCEL chain (`prompt | llm | StrOutputParser`) that tags every inbound (already-masked) message as `CLINICAL`, `BILLING`, or `GENERAL` for audit logging — the same input always classifies the same way. This is distinct from the tool-calling agent's own internal, dynamic ReAct-style tool selection in `orchestrator.py`, where the *same* question can lead to different tool calls depending on conversation context. Conflating the two would make neither auditable nor adaptive; keeping them separate gives both properties.

**Six tools, not more.** `orchestrator.default_tools()` registers exactly one retrieval tool, four narrowly-scoped math tools, and one external-system bridge. Each tool's docstring states precisely what it is *and is not* for (e.g. the knowledge-vault tool explicitly defers arithmetic and real-time lookups to the other tools) — this is the anti-tool-overload discipline the course material warns is necessary past a handful of tools: every extra tool adds description text the model must weigh, and vague boundaries cause the wrong tool to fire.

**`create_tool_calling_agent` + `AgentExecutor`, wrapped in `RunnableWithMessageHistory`.** This is LangChain's stable, well-documented tool-calling agent pattern. Memory is per-`session_id` (`agent/memory.py`), so a multi-turn conversation ("what did I just ask about my claim?") resolves correctly without the caller re-sending prior turns.

**Message structure.** `agent/prompts.py` keeps the system persona and non-negotiable safety rules (never diagnose, never reconstruct a masked PII token, ground answers in retrieved context, escalate emergencies) in a `SystemMessage` that is structurally separate from the per-turn `HumanMessage` and the agent's tool-use scratchpad. A user's message text can never redefine the assistant's behavioural contract.

## RAG pipeline: chunking, retrieval, and grounding

**Chunking.** `knowledge/ingest.py` uses `SentenceSplitter(chunk_size=512, chunk_overlap=64)`. The course's baseline (`256/30`) was tuned against generic prose; AfyaPlus's policy documents are dense and clause-heavy (numbered sections carrying a single monetary threshold or day-count each). At `256/30`, a clause routinely split mid-sentence across two chunks, and only one half was retrieved for a question about it. At `512/64`, a full numbered clause fits in one chunk in practice, and the 64-token overlap still lets a clause that straddles a boundary be found from either neighbouring chunk. The tradeoff is fewer, larger chunks (slightly higher per-query token cost); for a compliance system, completeness of a single retrieved clause matters more than shaving tokens.

**Retrieval depth.** `similarity_top_k=3` (`AFYAPLUS_RETRIEVAL_TOP_K` in `.env`) — enough to cover a multi-clause question (e.g. "what are the data privacy rules *and* when do audits run?") spanning two source documents, without pulling in enough noise to dilute grounding on a single-clause question.

**Grounding / anti-hallucination.** The retriever tool's docstring instructs the agent to say "Information not found in the knowledge vault" rather than guess when retrieved context doesn't answer the question (reinforced again in the system prompt), and every retrieval response is returned with a `(Source: <file_name>)` citation built from the retrieved nodes' metadata, so a claim can always be traced back to the source document.

**Local vector storage.** Embeddings are persisted in a local `chromadb.PersistentClient` collection under `storage/` (gitignored, rebuildable). `build_or_load_index()` checks the collection's chunk count before re-ingesting, so restarting the app or the test suite does not re-embed the corpus (and re-spend tokens) on every boot — only `scripts/build_index.py --rebuild`, or a first run against an empty store, triggers ingestion.

## Token & cost management

- **Model**: `gpt-4o-mini` by default (`AFYAPLUS_MODEL` in `.env`), a low-cost model appropriate for a triage/routing workload; swappable without code changes.
- **Deterministic paths run at `temperature=0.0`**: both the router chain and the tool-calling agent's LLM, since classification and tool selection should not vary run-to-run for the same input — this also reduces retries caused by inconsistent tool-call formatting.
- **Retrieval top-k=3** and **chunk size 512/overlap 64** (see above) bound how much retrieved context is injected per query.
- **Six-tool ceiling** bounds the fixed per-call token cost of tool schemas the model must read on every turn.

## Ethical safeguards & Kenya Data Protection Act, 2019

`privacy/masking.py` implements the middleware described in the brief:

- **Phone numbers**: matches Kenyan mobile numbers across the `0`, `254`, and `+254` prefix forms, both `7xx`/`1xx` ranges (covering Safaricom/Airtel `07xx` and Telkom/newer-range `01xx` numbers), tolerating spaces and dashes between digit groups (`0712345678`, `+254 712 345 678`, `0112-345-678`, etc.) — see `tests/test_masking.py` for the full matrix.
- **Emails**: standard email syntax, masked *before* phone numbers so a digit sequence inside an email's local part can never be mis-captured by the phone pattern.
- **Reversible, session-local vault**: each masked value maps to a stable `[MASKED_PHONE_n]` / `[MASKED_EMAIL_n]` token. `AfyaPlusPipeline` accumulates the mapping per `session_id` for the lifetime of that conversation (in local process memory only, never logged, persisted, or sent to the model provider) — the Kenya DPA's data-minimisation principle applied literally: a third party only ever sees anonymised text. Accumulating per-session rather than per-request matters for correctness, not just privacy: if a token from turn 1 resurfaces in the agent's own chat history on turn 5, only a session-scoped vault can still resolve it back to the real value.
- **De-masking is the last step**, not the first: `AfyaPlusPipeline.handle()` only re-injects real values into the final response text, after the agent has finished reasoning entirely on masked tokens (enforced by the system prompt instructing the model to treat mask tokens as opaque and reproduce them verbatim).
- **Compliance grounding**: `knowledge_manual/operational_compliance_manual.txt` documents the retention policy (masked transcripts retained 12 months; the PII vault never persisted), audit cadence, and incident-reporting obligation under the Act — and the agent can answer compliance questions about its own data-handling policy by retrieving this document, rather than that policy living only in a slide deck.

## MCP integration

`mcp_server/insurance_server.py` is a real `FastMCP` server (stdio transport) exposing `verify_insurance_coverage` and `get_claim_status` against a mocked membership/claims database — standing in for AfyaPlus's real-time policy system of record, which by design lives outside the LangChain process. `tools/mcp_bridge.py` wraps it as a single LangChain `@tool` (`verify_insurance_and_claims`): on each call, it opens a `stdio_client` session, initializes the MCP handshake, calls the appropriate server-side tool, and returns its text content — the same discovery-and-call pattern taught in the course's MCP labs, applied to a domain-specific server instead of the mock clinic example.

**Known tradeoff**: the bridge opens a fresh stdio session (and subprocess) per call rather than pooling a persistent session, which costs latency on the tool-call path. This keeps the implementation simple and matches how the course demonstrates the protocol end to end; a production follow-up would maintain one long-lived `ClientSession` per process and reuse it across calls.

## Git flow

Development happened on `feat-rag-agent-system`, branched from an initial `main`, with semantic commits per component (`feat:`, `chore:`, `docs:`) and delivered to `main` via a reviewed pull request — see the PR description for the full commit-by-commit breakdown against this system's five architecture components.
