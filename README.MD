# Adaptive Research Agent

A production-grade research pipeline that replaces the generic ReAct agent with a custom LangGraph StateGraph. Instead of letting an LLM blindly decide tool calls, the pipeline explicitly **plans**, fans out to **parallel research workers**, **handles errors with automatic retry**, **evaluates** retrieval quality, and **synthesizes** a cited answer — all with full token and latency observability.

## Architecture

```
                              ┌─ [worker] ─┐
User Query → [plan] → fan-out┼─ [worker] ─┼→ fan-in → [error_handler] → [evaluate] ──→ [synthesize] → Response
                              └─ [worker] ─┘      ↑          │                │
                                                  │  (retry)  │                │
                                                  └───────────┘                │
                                    ↑                                          │
                                    └───────────── (refine) ───────────────────┘
                                                   (quality < 0.7 AND iteration < 3)
```

### Five Pipeline Nodes

**plan** — LLM decomposes the query into 1-4 sub-queries, selecting the optimal Tavily tool (Search, Extract, or Crawl) and parameters for each based on query characteristics. Credit-cost-aware prompting nudges toward efficient tool usage.

**research_worker** (parallel) — Each sub-query is dispatched to its own worker node via LangGraph's `Send` API. Workers execute in parallel — one Tavily call each. Results are structured into knowledge entries with content truncation (3000 chars) to prevent context window pollution. No LLM call in workers — pure tool execution. Includes exponential backoff on rate limits and automatic search parameter downgrade on retries.

**error_handler** — Scans for failed knowledge entries (relevance=0.0) and unresolved errors. Classifies errors by type (rate_limit, network, timeout, bad_query, empty_results). Uses LLM to generate alternative retry strategies. Fans out retry workers for failed sub-queries. Respects token budget — skips retries when 80% consumed.

**evaluate** — Scores retrieval quality on three dimensions: relevance (0.4 weight), completeness (0.4), and source diversity (0.2). If overall score < 0.7, generates refined sub-queries targeting identified gaps and fans out new workers. Forces synthesis when token budget is exhausted.

**synthesize** — LLM compiles accumulated knowledge into a comprehensive answer with inline citations and a sources section. Grounded exclusively in retrieved evidence. Includes error summary when retries occurred.

## Production Features

### Token & Latency Tracking
Every LLM call is wrapped with `_tracked_llm_call()` which captures:
- Input/output token counts via `usage_metadata`
- Wall-clock duration in milliseconds
- Timestamp for each node execution

The response includes a full `metrics` breakdown per node and pipeline totals.

### Token Budget Enforcement
- Configurable budget (default: 50,000 tokens, override via `TOKEN_BUDGET` env var)
- Error handler skips retries at 80% budget consumption
- Evaluator forces synthesis when budget is exhausted
- Response shows `budget_used_pct` for cost awareness

### Error Classification & Self-Healing
Errors are classified into types: `rate_limit`, `network`, `timeout`, `bad_query`, `empty_results`, `unknown`. Each type triggers different recovery:
- **Rate limit**: Exponential backoff (`1.5^attempt` seconds) + downgrade to basic search depth
- **Network/Timeout**: Automatic retry with 1s delay
- **Bad query**: LLM generates alternative query formulation
- All errors tracked with resolution status in the response

### Resilience
- Per-worker error isolation (one failure doesn't kill the pipeline)
- Up to 2 retries per worker with exponential backoff
- Max 3 evaluation iterations to prevent runaway loops
- Sub-query normalization handles LLM output format instability

## What This Improves Over the Original

| Original (`create_react_agent`) | This Implementation |
|---|---|
| LLM decides tool calls ad-hoc | Explicit planning stage selects tools strategically |
| Sequential tool execution | Parallel workers via fan-out/fan-in |
| No quality awareness | Self-evaluation with iterative refinement |
| Raw messages accumulate in context | Structured knowledge entries with truncation |
| Single text output | Structured response: answer + sources + scores + metrics |
| Agent rebuilt every request | Agent compiled once at startup |
| No visibility into process | SSE streaming + per-node metrics |
| One failure kills everything | Error classification + retry + exponential backoff |
| No cost awareness | Token budget tracking with enforcement |

## Setup

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

Create a `.env` file:
```
TAVILY_API_KEY=your_tavily_key_here
OPENAI_API_KEY=your_openai_key_here
TOKEN_BUDGET=50000  # optional, default 50000
```

Get a free Tavily API key (1000 credits/month, no credit card) at [app.tavily.com](https://app.tavily.com/home).

## Running

```bash
python app.py
```

Server starts on `http://localhost:8000`. Override port with `PORT` env var.

## API

### `POST /run` — Full research pipeline

```bash
curl -X POST http://localhost:8000/run \
  -H "Content-Type: application/json" \
  -d '{"query": "What are the key differences between LangChain and LlamaIndex for building RAG systems?"}'
```

Response:
```json
{
  "query": "What are the key differences...",
  "answer": "LangChain and LlamaIndex take different approaches... [1] [2] ...\n\nSources:\n[1] Title - url\n[2] Title - url",
  "sources": [
    {"url": "https://...", "title": "...", "tool": "search"}
  ],
  "errors": [],
  "evaluation": {
    "relevance": 0.9,
    "completeness": 0.8,
    "source_diversity": 0.6,
    "overall": 0.8,
    "gaps": [],
    "verdict": "sufficient"
  },
  "iterations": 1,
  "metrics": {
    "total_duration_ms": 26268.1,
    "total_tokens_in": 5402,
    "total_tokens_out": 1065,
    "total_tokens": 6467,
    "token_budget": 50000,
    "budget_used_pct": 12.9,
    "node_breakdown": [
      {"node": "plan", "duration_ms": 4188.2, "tokens_in": 299, "tokens_out": 208},
      {"node": "research_worker:search", "duration_ms": 1241.5, "tokens_in": 0, "tokens_out": 0},
      {"node": "research_worker:search", "duration_ms": 1307.3, "tokens_in": 0, "tokens_out": 0},
      {"node": "research_worker:search", "duration_ms": 1709.2, "tokens_in": 0, "tokens_out": 0},
      {"node": "evaluate", "duration_ms": 1889.0, "tokens_in": 1901, "tokens_out": 55},
      {"node": "synthesize", "duration_ms": 15932.9, "tokens_in": 3202, "tokens_out": 802}
    ]
  }
}
```

### `POST /stream` — Real-time SSE pipeline progress

```bash
curl -N -X POST http://localhost:8000/stream \
  -H "Content-Type: application/json" \
  -d '{"query": "Latest developments in AI agents"}'
```

Streams events for each pipeline stage:
```
data: {"node": "plan", "data": {"sub_queries": [...]}}
data: {"node": "research_worker", "data": {"knowledge": [...]}}
data: {"node": "research_worker", "data": {"knowledge": [...]}}
data: {"node": "error_handler", "data": {...}}
data: {"node": "evaluate", "data": {"evaluation": {...}}}
data: {"node": "synthesize", "data": {"final_answer": "..."}}
data: {"node": "done", "data": {}}
```

### `GET /health`

```bash
curl http://localhost:8000/health
```

---

## Technical Statement

### Problem

The provided agent uses LangGraph's `create_react_agent` — a generic ReAct loop where the LLM autonomously decides which tools to call and when to stop. This works for simple queries but has structural problems:

1. **No retrieval quality awareness.** The agent cannot assess whether what it found actually answers the question. It might stop after one weak search result or chase irrelevant tangents.

2. **Context pollution.** Raw tool outputs and LLM reasoning accumulate in the message history. By the time the agent formulates its answer, the context window is cluttered with intermediate noise.

3. **No strategic tool selection.** The agent treats TavilySearch, TavilyExtract, and TavilyCrawl as interchangeable. Different query types benefit from different tools — a documentation question needs Crawl, a current events question needs Search with time filtering.

4. **Sequential execution.** The ReAct loop processes one tool call at a time. If the query needs multiple searches, they run sequentially.

5. **No error recovery.** A single failed API call terminates the entire pipeline. No classification of failure modes, no retry logic, no graceful degradation.

6. **No cost visibility.** No tracking of token usage, latency per stage, or budget enforcement. In production, this leads to unpredictable costs and no ability to optimize.

### Approach

I replaced the ReAct agent with a **five-stage pipeline** as a custom LangGraph `StateGraph`, combining the **fan-out/fan-in pattern** for parallel execution with **production observability**.

- **Planning** decomposes complex queries and matches sub-queries to the most appropriate Tavily tool with optimized parameters. The planner prompt includes Tavily's credit costs, nudging the LLM toward efficient tool usage.

- **Parallel Research Workers** execute via LangGraph's `Send` API. Each sub-query is dispatched to its own worker node running independently. 3 sub-queries execute 3 Tavily calls in parallel, not sequentially. Workers include exponential backoff on rate limits and automatic parameter downgrade (e.g., switching from advanced to basic search depth).

- **Error Handler** classifies failures (rate_limit, network, timeout, bad_query, empty_results) and generates targeted retry strategies via LLM. Respects token budget — skips retries when 80% consumed to preserve budget for synthesis.

- **Evaluation** scores retrieval quality across three dimensions (relevance, completeness, source diversity). If the score falls below 0.7, the evaluator generates refined sub-queries targeting identified gaps, which are fanned out to a new batch of parallel workers. Hard cap of 3 iterations prevents runaway loops. Token budget enforcement forces synthesis when exhausted.

- **Synthesis** compiles all accumulated knowledge into a cited answer grounded exclusively in retrieved evidence.

The key architectural choices:
1. **Structured state over message accumulation** — typed fields (`sub_queries`, `knowledge`, `evaluation`, `metrics`, `errors`) instead of a growing messages list. Each node reads/writes specific fields. The `knowledge`, `errors`, and `metrics` fields use LangGraph's reducer pattern (`operator.add`) for clean accumulation from parallel workers.
2. **Token budget as a first-class concept** — every LLM call reports token usage. The budget propagates through state and triggers graceful degradation when exhausted.
3. **Error classification drives recovery strategy** — not all errors are equal. Rate limits get backoff, network errors get retries, bad queries get reformulation.

### Value

**For Tavily:** Demonstrates that Tavily's tool suite (Search/Extract/Crawl) is more powerful when used strategically rather than handed to a generic agent. The planner's awareness of tool characteristics and credit costs shows how purpose-built integrations improve both result quality and cost efficiency. Error classification reveals real-world API behavior patterns.

**For users:** The self-evaluation loop catches cases where a single search pass returns insufficient information. Parallel workers reduce latency. Full metrics (per-node token counts, latency, budget usage percentage) provide production-grade visibility. The structured response (answer + sources + quality scores + metrics + error history) gives complete transparency.

**Engineering quality:** Minimal dependencies (removed `langchain` and `langgraph-prebuilt`), parallel execution via fan-out/fan-in, per-worker error isolation with classified retry, exponential backoff, token budget enforcement, and SSE streaming for real-time visibility. The agent compiles once at startup and handles concurrent requests via FastAPI's thread pool.
