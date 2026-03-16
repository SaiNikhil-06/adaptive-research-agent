# Adaptive Research Agent — Complete Technical Documentation

## Table of Contents

1. [Project Overview](#1-project-overview)
2. [The Problem: Why the Original Agent Fails](#2-the-problem-why-the-original-agent-fails)
3. [Before vs After: Side-by-Side Comparison](#3-before-vs-after-side-by-side-comparison)
4. [Architecture Deep Dive](#4-architecture-deep-dive)
5. [How Tavily API Makes the Difference](#5-how-tavily-api-makes-the-difference)
6. [Implementation: Step-by-Step Walkthrough](#6-implementation-step-by-step-walkthrough)
7. [Techniques Implemented](#7-techniques-implemented)
8. [Behind the Workflow: What Happens When a Query Runs](#8-behind-the-workflow-what-happens-when-a-query-runs)
9. [State Management & Data Flow](#9-state-management--data-flow)
10. [Error Handling & Self-Healing](#10-error-handling--self-healing)
11. [Observability & Metrics](#11-observability--metrics)
12. [API Reference](#12-api-reference)
13. [Real Test Results](#13-real-test-results)
14. [Setup & Running](#14-setup--running)

---

## 1. Project Overview

This project takes the Tavily FDE Assignment's basic `create_react_agent` app and transforms it into a **production-grade adaptive research pipeline**. The original let an LLM blindly decide tool calls with no structure, no quality checks, and no error recovery. Our implementation replaces that with a **5-node LangGraph StateGraph** that plans strategically, executes in parallel, handles errors autonomously, evaluates its own output quality, and synthesizes grounded cited answers — all while tracking every token and millisecond.

### What Category Does This Fall Under?

This project spans **three** of the assignment's suggested improvement categories:

1. **Retrieval Enhancement** — Strategic tool selection (Search vs Extract vs Crawl), parallel execution, content truncation to prevent context pollution
2. **Context Engineering** — Structured state fields replace raw message accumulation, knowledge entries are truncated and typed, evaluator summaries are capped at 500 chars
3. **Evaluation Framework** — Self-scoring retrieval quality on 3 dimensions with iterative refinement loops

---

## 2. The Problem: Why the Original Agent Fails

### Original Code (98 lines)

The provided starter code uses `create_react_agent` from `langgraph.prebuilt`:

```python
# Original app.py — the entire "agent"
class WebAgent:
    def __init__(self, checkpointer=None):
        self.checkpointer = checkpointer

    def build_graph(self, api_key, llm, prompt):
        search = TavilySearch(api_key=api_key, search_depth="advanced")
        extract = TavilyExtract(api_key=api_key)
        crawl = TavilyCrawl(api_key=api_key, limit=20)
        return create_react_agent(
            prompt=prompt, model=llm,
            tools=[search, extract, crawl],
            checkpointer=self.checkpointer,
        )

@app.post("/run")
async def run_agent(request: QueryRequest):
    llm = ChatOpenAI(model="gpt-4o-mini", api_key=openai_api_key)
    agent = WebAgent()
    graph = agent.build_graph(api_key=tavily_api_key, llm=llm,
                              prompt="You are a helpful web research assistant.")
    result = graph.invoke({"messages": [("user", request.query)]})
    output = result["messages"][-1].content
    return {"query": request.query, "output": output}
```

### Six Structural Problems

| # | Problem | Impact |
|---|---------|--------|
| 1 | **No retrieval quality awareness** | Agent might stop after one weak result or chase irrelevant tangents. No way to know if retrieved information actually answers the question. |
| 2 | **Context pollution** | Raw tool outputs + LLM reasoning accumulate in `messages` list. By the time the agent writes its answer, the context window is full of intermediate noise — confusing the final response. |
| 3 | **No strategic tool selection** | Agent treats TavilySearch, TavilyExtract, and TavilyCrawl as interchangeable. A documentation question needs Crawl. A current events question needs Search with time filtering. The agent doesn't know this. |
| 4 | **Sequential execution** | ReAct loop processes one tool call at a time. If the query needs 3 searches, they run one after another — 3x the latency. |
| 5 | **No error recovery** | A single API failure (rate limit, network error, timeout) kills the entire pipeline. No retry logic, no fallback, no graceful degradation. |
| 6 | **No cost visibility** | No tracking of tokens consumed, latency per stage, or budget limits. In production, this means unpredictable costs and zero ability to optimize. |

### Additional Engineering Issues

- **Agent rebuilt every request**: `WebAgent()` + `build_graph()` called inside the endpoint handler. Tools are re-initialized, LLM connection re-established, graph re-compiled on every single API call.
- **Hardcoded search_depth="advanced"**: Always uses 2 credits per search even when basic (1 credit) would suffice. No cost awareness.
- **Single text output**: `result["messages"][-1].content` — just a string. No sources, no confidence, no structured metadata.
- **Unused MemorySaver**: The checkpointer parameter is defined but never actually used (passed as None).

---

## 3. Before vs After: Side-by-Side Comparison

### Code Metrics

| Metric | Original | New Implementation |
|--------|----------|-------------------|
| Total lines of code | 98 (app.py only) | 668 (agent.py) + 222 (app.py) = 890 |
| Pipeline nodes | 1 (ReAct black box) | 5 (plan, worker, error_handler, evaluate, synthesize) |
| Files | 1 | 2 (separation of concerns) |
| State fields | 1 (`messages` list) | 10 typed fields |
| Error handling | None (crash on failure) | Classification + retry + backoff + budget-aware skip |
| Response fields | 2 (`query`, `output`) | 7 (`query`, `answer`, `sources`, `errors`, `evaluation`, `iterations`, `metrics`) |
| Endpoints | 1 (`/run`) | 3 (`/run`, `/stream`, `/health`) |

### Architecture Comparison

```
ORIGINAL (create_react_agent):
    User Query → [LLM decides] → [tool call] → [LLM decides] → [tool call] → ... → [LLM stops] → text output
                  ↑                                                                    ↑
                  └── No control over this loop. LLM decides everything. ──────────────┘

NEW (custom StateGraph):
                                  ┌─ [worker] ─┐
    User Query → [plan] → fan-out┼─ [worker] ─┼→ fan-in → [error_handler] → [evaluate] ──→ [synthesize] → Structured Response
                                  └─ [worker] ─┘      ↑          │                │
                                                      │  (retry)  │                │
                                                      └───────────┘                │
                                        ↑                                          │
                                        └───────────── (refine) ───────────────────┘
                                                       (quality < 0.7 AND iteration < 3)
```

### Response Comparison

**Original Response:**
```json
{
  "query": "Compare LangChain vs LlamaIndex",
  "output": "LangChain and LlamaIndex are both frameworks..."
}
```

**New Response:**
```json
{
  "query": "Compare LangChain vs LlamaIndex",
  "answer": "LangChain and LlamaIndex take different approaches... [1] [2] ...\n\nSources:\n[1] Title - url",
  "sources": [{"url": "https://...", "title": "...", "tool": "search"}],
  "errors": [],
  "evaluation": {
    "relevance": 0.9, "completeness": 0.8, "source_diversity": 0.6,
    "overall": 0.8, "gaps": [], "verdict": "sufficient"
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
      {"node": "evaluate", "duration_ms": 1889.0, "tokens_in": 1901, "tokens_out": 55},
      {"node": "synthesize", "duration_ms": 15932.9, "tokens_in": 3202, "tokens_out": 802}
    ]
  }
}
```

### Dependency Comparison

**Original `requirements.txt`:**
```
python-dotenv==1.1.0
langchain==0.3.25          # ← full LangChain (heavy, unnecessary)
langchain-core==0.3.65
langchain-openai==0.3.23
langchain-tavily==0.2.6
langgraph==0.4.8
langgraph-prebuilt==0.2.2  # ← only used for create_react_agent
fastapi==0.115.5
uvicorn==0.32.1
```

**New `requirements.txt`:**
```
python-dotenv==1.1.0
langchain-core==0.3.65     # ← only core (messages, tools)
langchain-openai==0.3.23
langchain-tavily==0.2.6
langgraph==0.4.8           # ← StateGraph directly, no prebuilt wrapper
fastapi==0.115.5
uvicorn==0.32.1
```

Removed: `langchain==0.3.25` (93MB+ of unused orchestration code) and `langgraph-prebuilt==0.2.2` (replaced with custom graph).

---

## 4. Architecture Deep Dive

### The Five Pipeline Nodes

#### Node 1: `plan` (LLM Call)
**Purpose:** Decompose the user's query into 1-4 targeted sub-queries, each paired with the optimal Tavily tool and parameters.

**How it works:**
1. Receives the raw user query from state
2. Sends it to GPT-4o-mini with a system prompt that describes all three Tavily tools, their parameters, and credit costs
3. LLM returns JSON: `{"sub_queries": [{"query": "...", "tool": "search", "params": {...}, "reason": "..."}]}`
4. Each sub-query is normalized (handles LLM returning strings instead of dicts)
5. Returns sub_queries to state + records token/latency metrics

**Why this matters:** Instead of the LLM blindly calling tools, we have an explicit planning phase that considers:
- Which Tavily tool fits the query type (search for facts, extract for specific URLs, crawl for documentation)
- What parameters to use (basic vs advanced depth, time range for news, domain filters)
- Credit cost (prompt nudges toward basic depth at 1 credit vs advanced at 2 credits)

**Code location:** `agent.py:237-258`

#### Node 2: `research_worker` (Tool Execution — No LLM)
**Purpose:** Execute a single Tavily API call and structure the results.

**How it works:**
1. Receives ONE sub-query (via LangGraph `Send` — each worker gets its own copy of state with one sub-query)
2. Determines which Tavily tool to call based on `sq["tool"]`
3. Builds invoke parameters from the sub-query's params dict
4. Calls the Tavily API
5. Parses results into `KnowledgeEntry` dicts (content truncated to 3000 chars)
6. On failure: classifies the error, retries with exponential backoff (rate limits) or delay (network/timeout)
7. After MAX_RETRIES (2) failures: records an `ErrorRecord` with relevance=0.0

**Why there's no LLM call here:** Workers are pure tool executors. The LLM already decided what to search for in the plan node. Adding an LLM call per worker would add latency and cost without value — the tool output is structured data that doesn't need interpretation until synthesis.

**Parallel execution:** When the plan generates 3 sub-queries, 3 worker instances run simultaneously via LangGraph's `Send` API. This is a fan-out/fan-in pattern — the graph spawns N worker nodes, they execute in parallel, and their results are merged back into the shared state via the `operator.add` reducer.

**Code location:** `agent.py:262-354`

#### Node 3: `error_handler` (LLM Call — Conditional)
**Purpose:** Analyze failures, classify errors, generate retry strategies, and dispatch retry workers.

**How it works:**
1. Scans state for unresolved errors (`resolved=False`) and failed knowledge entries (`relevance=0.0`)
2. If no errors: returns empty dict (pass-through)
3. If token budget is 80%+ consumed: marks errors as resolved with "Skipped: token budget" and moves on (budget-aware)
4. Otherwise: sends failure summary to LLM with `ERROR_RETRY_PROMPT`
5. LLM generates alternative sub-queries (`retry_sub_queries`) with broader terms, different tools, or relaxed parameters
6. Updates all unresolved errors to `resolved=True` with the retry strategy description
7. If retry queries exist: routing function fans out new workers for them

**Routing after error_handler:** `route_after_error_handler()` checks if any sub-queries have a reason starting with "Retry". If yes → fan out retry workers. If no → proceed to evaluate.

**Code location:** `agent.py:358-449`

#### Node 4: `evaluate` (LLM Call)
**Purpose:** Score retrieval quality and decide whether to refine or proceed to synthesis.

**How it works:**
1. **Budget check:** If token budget is exhausted → force "sufficient" verdict immediately (no LLM call)
2. Filters knowledge for valid entries (relevance > 0.0)
3. If no valid entries → verdict "refine" with gap "No valid results retrieved"
4. Otherwise: sends knowledge summaries (truncated to 500 chars each) to LLM with `EVALUATE_PROMPT`
5. LLM scores three dimensions:
   - **Relevance** (weight 0.4): Does the knowledge directly address the query?
   - **Completeness** (weight 0.4): Are all aspects covered?
   - **Source diversity** (weight 0.2): Multiple independent sources?
6. Computes: `overall = 0.4*relevance + 0.4*completeness + 0.2*diversity`
7. If `overall >= 0.7` → verdict "sufficient"
8. If `overall < 0.7` → verdict "refine" with `refined_sub_queries` targeting identified gaps

**Routing after evaluate:** `route_after_evaluate()` checks three conditions:
- Verdict is "sufficient" → synthesize
- Iteration count >= 3 (hard cap) → synthesize
- Token budget exhausted → synthesize
- Otherwise → fan out workers with refined sub-queries (loop back)

**Code location:** `agent.py:453-529`

#### Node 5: `synthesize` (LLM Call)
**Purpose:** Compile all accumulated knowledge into a comprehensive, cited answer.

**How it works:**
1. Filters for valid knowledge entries (relevance > 0.0), falls back to all entries if none are valid
2. Formats knowledge as numbered references: `[1] Title\nSource: URL\nContent...`
3. Adds error note if any retries occurred
4. Sends to LLM with `SYNTHESIZE_PROMPT` instructing:
   - Use inline citations [1], [2] matching entry numbers
   - Note disagreements between sources
   - Explicitly state when knowledge is insufficient (don't guess)
   - End with Sources section
5. Returns `final_answer` string

**Code location:** `agent.py:533-563`

### Graph Wiring

```python
graph = StateGraph(AgentState)

graph.add_node("plan", plan)
graph.add_node("research_worker", research_worker)
graph.add_node("error_handler", error_handler)
graph.add_node("evaluate", evaluate)
graph.add_node("synthesize", synthesize)

graph.add_edge(START, "plan")
graph.add_conditional_edges("plan", distribute_research, ["research_worker"])
graph.add_edge("research_worker", "error_handler")
graph.add_conditional_edges("error_handler", route_after_error_handler, ["research_worker", "evaluate"])
graph.add_conditional_edges("evaluate", route_after_evaluate, ["research_worker", "synthesize"])
graph.add_edge("synthesize", END)
```

**Code location:** `agent.py:598-617`

---

## 5. How Tavily API Makes the Difference

### The Core Problem with Regular LLM Research

When you ask a regular LLM (GPT-4, Claude, etc.) a research question, you get:
- **Stale data**: Training data has a cutoff date. Anything after that is unknown or hallucinated.
- **No citations**: The LLM can't tell you WHERE it got the information. It may be fabricating sources.
- **Hallucination risk**: When uncertain, LLMs generate plausible-sounding but factually wrong answers.
- **No real-time data**: Stock prices, news, current events — all unavailable.

### What Tavily API Provides

Tavily is a **search API built specifically for AI agents**. Unlike generic web search APIs (Google Custom Search, Bing API), Tavily's responses are:

1. **Pre-processed for LLMs**: Results come with clean content (HTML stripped, boilerplate removed). Regular search APIs return raw HTML that needs parsing.
2. **Relevance-scored**: Each result includes a `score` (0.0 to 1.0) indicating relevance to the query. This lets our pipeline filter low-quality results automatically.
3. **Multi-tool**: Three distinct tools for different research patterns:

| Tool | Use Case | What It Does | Cost |
|------|----------|-------------|------|
| **TavilySearch** | Facts, news, broad topics | Web search with depth/topic/time controls | 1-2 credits |
| **TavilyExtract** | Specific URLs | Extracts clean content from given URLs | 1-2 credits |
| **TavilyCrawl** | Documentation, multi-page | Crawls a website following links | 1-5 credits |

### How Our Pipeline Uses Tavily Strategically

#### Strategic Tool Selection (Plan Node)

The planner LLM receives a prompt that describes each Tavily tool's strengths:

```
Tool options:
- "search": Web search. Best for factual questions, recent events, broad topics.
  Params: search_depth ("basic"|"advanced"), topic ("general"|"news"|"finance"),
          max_results (1-7), time_range ("day"|"week"|"month"|"year"|null)
- "extract": Extract content from specific URLs.
  Params: urls (list of URLs), extract_depth ("basic"|"advanced")
- "crawl": Crawl a website. For documentation sites, multi-page content.
  Params: url (single starting URL), max_depth (1-3), limit (5-15)

Credit budget: prefer "basic" search_depth (1 credit) over "advanced" (2 credits)
unless precision is critical.
```

**Example query decomposition:**

Query: *"How does FastAPI's dependency injection work? Show me examples from the official docs."*

The planner would generate:
```json
{
  "sub_queries": [
    {
      "query": "FastAPI dependency injection system how it works",
      "tool": "search",
      "params": {"search_depth": "basic", "max_results": 5, "topic": "general"},
      "reason": "Broad understanding from multiple sources"
    },
    {
      "query": "https://fastapi.tiangolo.com/tutorial/dependencies/",
      "tool": "crawl",
      "params": {"url": "https://fastapi.tiangolo.com/tutorial/dependencies/", "max_depth": 2, "limit": 10},
      "reason": "Official documentation with code examples — crawl to get full content"
    }
  ]
}
```

The ReAct agent would blindly call Search for everything.

#### Relevance Scoring

Tavily returns a `score` per result. Our parser stores this as the `relevance` field:

```python
entries.append({
    "content": r.get("content", "")[:3000],
    "url": r.get("url", ""),
    "title": r.get("title", ""),
    "source_tool": "search",
    "relevance": float(r.get("score", 0.5)),  # Tavily's relevance score
})
```

This score drives two critical decisions:
1. **Source filtering**: Only entries with `relevance > 0` are included as sources in the response
2. **Evaluation input**: The evaluator only sees valid entries, preventing noise from polluting the quality assessment

#### Content Truncation (Context Engineering)

Tavily can return long content (especially `raw_content` from Extract/Crawl). Raw accumulation would pollute the LLM's context window. We truncate:

```python
content[:3000]   # Research workers: preserve detail for synthesis
content[:500]    # Evaluator: just enough to assess quality
```

This is a **context engineering** technique — deliberately controlling what the LLM sees to improve output quality.

### Tavily vs No Tavily: What the Difference Looks Like

| Aspect | LLM Alone (No Tavily) | LLM + Tavily (Our Pipeline) |
|--------|----------------------|----------------------------|
| **Data freshness** | Training cutoff only | Real-time web results |
| **Citations** | None (or hallucinated) | Real URLs from Tavily results |
| **Factual accuracy** | Depends on training data | Grounded in retrieved evidence |
| **Source diversity** | Single model's knowledge | Multiple web sources with diversity scoring |
| **Verifiability** | Cannot verify | Every claim traceable to a source URL |
| **News/events** | Cannot handle recent events | Tavily's `time_range` + `topic="news"` |
| **Documentation** | May be outdated | TavilyCrawl gets current docs |
| **Cost control** | Token cost only | Tavily credits tracked + token budget |

### Credit Efficiency

Our pipeline is credit-aware through prompt engineering:

- **Typical query:** 1 iteration x 2-3 sub-queries x 1 credit = **2-3 credits**
- **Complex query:** 2 iterations x 3 sub-queries x 1.5 avg credits = **~9 credits**
- **Worst case:** 3 iterations x 4 sub-queries x 2 credits = **24 credits**
- **Free tier (1000 credits/month):** Supports 40-500 queries depending on complexity

The planner prompt explicitly says: *"prefer basic search_depth (1 credit) over advanced (2 credits) unless precision is critical."*

---

## 6. Implementation: Step-by-Step Walkthrough

### Step 1: Define the State Schema (`AgentState`)

The foundation of the entire pipeline. Instead of a `messages` list, we define typed fields:

```python
class AgentState(TypedDict):
    query: str                                              # Original user query
    sub_queries: list[SubQuery]                             # Planned research tasks
    knowledge: Annotated[list[KnowledgeEntry], operator.add]  # Accumulated results
    errors: Annotated[list[ErrorRecord], operator.add]        # Error tracking
    metrics: Annotated[list[NodeMetric], operator.add]        # Per-node metrics
    evaluation: Evaluation                                   # Quality scores
    iteration: int                                           # Refinement loop counter
    token_budget: int                                        # Max token spend
    tokens_used: int                                         # Running token count
    final_answer: str                                        # Synthesized output
```

**Key design choice — `Annotated[..., operator.add]`:** Three fields use LangGraph's reducer pattern. When parallel workers each return `{"knowledge": [...]}`, the reducer **appends** all results together instead of overwriting. This is what makes fan-out/fan-in work — without it, the last worker's results would overwrite all previous workers' results.

### Step 2: Define Supporting Types

```python
class SubQuery(TypedDict):
    query: str       # The search query text
    tool: str        # "search" | "extract" | "crawl"
    params: dict     # Tool-specific parameters
    reason: str      # Why this sub-query was chosen

class KnowledgeEntry(TypedDict):
    content: str      # Retrieved text (truncated to 3000 chars)
    url: str          # Source URL
    title: str        # Page title
    source_tool: str  # Which Tavily tool retrieved this
    relevance: float  # 0.0-1.0, from Tavily's score

class ErrorRecord(TypedDict):
    failed_query: str    # What we tried to search
    failed_tool: str     # Which tool failed
    error_type: str      # "rate_limit" | "network" | "timeout" | "bad_query" | "empty_results"
    error_msg: str       # Raw error message
    retry_strategy: str  # What we did about it
    resolved: bool       # Whether it was successfully retried

class NodeMetric(TypedDict):
    node: str          # Node name (e.g., "plan", "research_worker:search")
    duration_ms: float # Wall-clock time for this node
    tokens_in: int     # Input tokens consumed
    tokens_out: int    # Output tokens generated
    timestamp: str     # ISO 8601 timestamp
```

### Step 3: Write the Prompts

Four system prompts, each tightly scoped:

1. **PLAN_PROMPT** — Describes all Tavily tools, their parameters, credit costs. Instructs JSON-only output.
2. **EVALUATE_PROMPT** — Defines the 3 scoring dimensions, the 0.7 threshold, and the refine/sufficient verdict.
3. **SYNTHESIZE_PROMPT** — Instructs citation format, conflict handling, and grounding in evidence only.
4. **ERROR_RETRY_PROMPT** — Maps error types to fix strategies, generates alternative sub-queries.

Each prompt ends with `"Respond ONLY with JSON:"` followed by the exact expected schema. This + `response_format={"type": "json_object"}` ensures reliable structured output.

### Step 4: Build Utility Functions

#### Error Classification
```python
def _classify_error(exception: Exception) -> str:
    msg = str(exception).lower()
    if any(k in msg for k in ("rate limit", "429", "too many requests", "quota")):
        return "rate_limit"
    if any(k in msg for k in ("timeout", "timed out", "deadline")):
        return "timeout"
    if any(k in msg for k in ("connection", "network", "dns", "unreachable", "refused")):
        return "network"
    if any(k in msg for k in ("invalid", "bad request", "400", "validation")):
        return "bad_query"
    return "unknown"
```

Pattern-matches error messages to classify them. Different types trigger different recovery strategies in the worker retry loop.

#### Tracked LLM Call Wrapper
```python
def _tracked_llm_call(llm, messages, node_name, json_mode=False):
    start = time.time()
    response = llm.invoke(messages, **kwargs)
    duration_ms = (time.time() - start) * 1000

    tokens_in = response.usage_metadata.get("input_tokens", 0)
    tokens_out = response.usage_metadata.get("output_tokens", 0)

    metric = {"node": node_name, "duration_ms": round(duration_ms, 1),
              "tokens_in": tokens_in, "tokens_out": tokens_out, ...}
    return response, metric
```

Every LLM call goes through this wrapper. No raw `llm.invoke()` anywhere. This ensures 100% token and latency coverage.

#### Sub-Query Normalization
```python
def _normalize_sub_query(sq, fallback_query):
    if isinstance(sq, str):      # LLM returned a plain string
        return {"query": sq, "tool": "search", "params": {...}, ...}
    if isinstance(sq, dict):     # Normal case
        return {"query": sq.get("query", fallback_query), ...}
    return _fallback_query(fallback_query)  # Unknown type
```

LLMs are unpredictable. Sometimes the planner returns `["what is AI"]` instead of `[{"query": "what is AI", "tool": "search", ...}]`. This normalizer handles every case without crashing.

### Step 5: Implement the Five Node Functions

(See Section 4 — Architecture Deep Dive for detailed explanations of each node)

### Step 6: Implement Routing Functions

Three routing functions control the flow:

```python
def distribute_research(state):
    # After plan → fan out workers (one per sub-query)
    return _fan_out_workers(state, state["sub_queries"])

def route_after_error_handler(state):
    # After error_handler → retry workers if retries exist, else evaluate
    retries = [sq for sq in normalized if sq["reason"].startswith("Retry")]
    if retries: return [Send("research_worker", ...) for sq in retries]
    return "evaluate"

def route_after_evaluate(state):
    # After evaluate → synthesize if sufficient/maxed, else fan out refined workers
    if verdict == "sufficient" or iteration >= 3 or budget_exhausted:
        return "synthesize"
    return _fan_out_workers(state, state["sub_queries"])
```

### Step 7: Wire the Graph

```python
graph = StateGraph(AgentState)
graph.add_node("plan", plan)
graph.add_node("research_worker", research_worker)
graph.add_node("error_handler", error_handler)
graph.add_node("evaluate", evaluate)
graph.add_node("synthesize", synthesize)

graph.add_edge(START, "plan")
graph.add_conditional_edges("plan", distribute_research, ["research_worker"])
graph.add_edge("research_worker", "error_handler")
graph.add_conditional_edges("error_handler", route_after_error_handler, ["research_worker", "evaluate"])
graph.add_conditional_edges("evaluate", route_after_evaluate, ["research_worker", "synthesize"])
graph.add_edge("synthesize", END)

return graph.compile()
```

### Step 8: Build the API Layer (app.py)

Pydantic response models enforce the response structure:

```python
class ResearchResponse(BaseModel):
    query: str
    answer: str
    sources: list[SourceEntry]
    errors: list[ErrorEntry]
    evaluation: dict
    iterations: int
    metrics: PipelineMetrics
```

The `/run` endpoint:
1. Invokes the compiled graph with initial state
2. Deduplicates sources by URL
3. Compiles metrics into `PipelineMetrics` (totals + per-node breakdown)
4. Returns structured `ResearchResponse`

The `/stream` endpoint:
1. Uses `astream(stream_mode="updates")` to get real-time state updates
2. Yields SSE events for each node execution
3. Client sees the pipeline progress in real time

### Step 9: Result Parsers

Three parsers handle Tavily's different response formats:

```python
def _parse_search_results(results):   # TavilySearch → {"results": [{url, title, content, score}]}
def _parse_extract_results(results):  # TavilyExtract → {"results": [{url, raw_content}]}
def _parse_crawl_results(results):    # TavilyCrawl → {"results": [{url, raw_content}]}
```

Each parser:
- Handles `results` being a dict, string, or other type
- Truncates content to 3000 chars
- Uses `raw_content or content or ""` to handle None values
- Assigns default relevance scores by tool type (search uses Tavily's score, extract=0.7, crawl=0.6)

---

## 7. Techniques Implemented

### Technique 1: Fan-Out/Fan-In Parallel Execution

**What:** LangGraph's `Send` API spawns multiple instances of the `research_worker` node, each with its own sub-query. They execute in parallel and their results merge via the `operator.add` reducer.

**How:**
```python
def _fan_out_workers(state, sub_queries):
    return [
        Send("research_worker", {
            "query": state["query"],
            "sub_queries": [sq],       # Each worker gets ONE sub-query
            "knowledge": [],           # Empty — will be filled by worker
            "errors": [], "metrics": [],
            ...
        })
        for sq in normalized
    ]
```

**Why:** 3 sub-queries = 3 parallel Tavily calls = ~1.5s instead of ~4.5s sequential.

### Technique 2: Self-Evaluating Retrieval Loop

**What:** After research, the pipeline scores its own output quality. If insufficient, it generates refined queries and loops back.

**How:**
```
evaluate → score < 0.7 → generate refined_sub_queries → fan out workers → evaluate again
evaluate → score >= 0.7 → proceed to synthesize
```

**Iteration cap:** 3 iterations max to prevent runaway loops.

**Scoring formula:** `overall = 0.4 * relevance + 0.4 * completeness + 0.2 * source_diversity`

### Technique 3: Structured State Over Message Accumulation

**What:** Instead of appending everything to a `messages` list (ReAct pattern), we maintain separate typed fields that each node reads and writes independently.

**Why:** In the ReAct pattern, by iteration 3, the messages list contains the original query, system prompts, tool call requests, tool call results, LLM reasoning for each step, and all intermediate outputs. The LLM has to parse through ALL of this to generate its final answer. In our approach, the synthesizer only sees the `knowledge` entries — clean, structured, truncated.

### Technique 4: Context Engineering via Truncation

**What:** Content is truncated at different levels for different consumers:
- **3000 chars** in research workers (preserve detail for final synthesis)
- **500 chars** in evaluator summaries (just enough to assess quality, not more)

**Why:** Without truncation, a single TavilyCrawl response can be 50,000+ characters. Three sub-queries could consume the entire context window before synthesis even starts.

### Technique 5: Error Classification with Targeted Recovery

**What:** Errors are classified by type, and each type triggers a specific recovery strategy:

| Error Type | Detection Pattern | Recovery Strategy |
|------------|-------------------|-------------------|
| `rate_limit` | "429", "rate limit", "quota" | Exponential backoff (1.5^attempt seconds) + downgrade to basic search |
| `timeout` | "timeout", "timed out" | Retry with 1s delay |
| `network` | "connection", "dns", "refused" | Retry with 1s delay |
| `bad_query` | "invalid", "400", "validation" | LLM generates alternative query |
| `empty_results` | No results returned | LLM generates broader query |

### Technique 6: Token Budget Enforcement

**What:** A configurable token budget (default 50,000) propagates through state. Every LLM call reports its token usage. Budget checks trigger at two points:
- **80% consumed (error_handler):** Skip retries to save budget for synthesis
- **100% consumed (evaluate):** Force "sufficient" verdict and proceed to synthesis

**Why:** In production, uncapped LLM usage = unpredictable costs. The budget ensures worst-case spending is bounded.

### Technique 7: Exponential Backoff with Parameter Downgrade

**What:** On rate limits, workers don't just wait — they also downgrade their search parameters:

```python
if error_type == "rate_limit" and attempt < MAX_RETRIES:
    backoff = BACKOFF_BASE ** (attempt + 1)  # 1.5s, 2.25s
    time.sleep(backoff)
    sq = {**sq, "params": {**params, "search_depth": "basic", "max_results": 3}}
```

**Why:** Rate limits often mean we're making too many heavy requests. Downgrading from `advanced` to `basic` and reducing `max_results` makes retries more likely to succeed AND uses fewer credits.

### Technique 8: LLM Output Normalization

**What:** A normalization layer between LLM output and pipeline logic handles format instability:

```python
def _normalize_sub_query(sq, fallback_query):
    if isinstance(sq, str):   return {"query": sq, "tool": "search", ...}
    if isinstance(sq, dict):  return {validated fields with defaults}
    return _fallback_query(fallback_query)
```

**Why:** Even with JSON mode, LLMs sometimes return unexpected formats. Without normalization, the pipeline crashes on `sq["tool"]` when `sq` is a string. This was discovered during testing and fixed proactively in all routing paths.

### Technique 9: SSE Streaming for Real-Time Visibility

**What:** The `/stream` endpoint uses LangGraph's `astream(stream_mode="updates")` to yield Server-Sent Events as each node completes:

```
data: {"node": "plan", "data": {"sub_queries": [...]}}
data: {"node": "research_worker", "data": {"knowledge": [...]}}
data: {"node": "error_handler", "data": {...}}
data: {"node": "evaluate", "data": {"evaluation": {...}}}
data: {"node": "synthesize", "data": {"final_answer": "..."}}
data: {"node": "done", "data": {}}
```

**Why:** Research queries can take 15-30 seconds. Without streaming, users stare at a blank screen. With SSE, they see each stage complete in real time.

### Technique 10: Lazy Singleton Agent Initialization

**What:** The agent is compiled once on first request and reused for all subsequent requests:

```python
_agent = None

def _get_agent():
    global _agent
    if _agent is None:
        _agent = build_research_agent(tavily_key, openai_key, token_budget=budget)
    return _agent
```

**Why:** The original code rebuilt the agent on every request — reinitializing 3 Tavily tools, the LLM connection, and recompiling the graph. This added 100-200ms of overhead per request for zero benefit.

---

## 8. Behind the Workflow: What Happens When a Query Runs

### Complete Execution Trace

Let's trace exactly what happens for the query: *"What are the key differences between LangChain and LlamaIndex for building RAG systems?"*

#### 1. Request Arrives → `POST /run`

```
app.py:114 → run_agent() called
app.py:117 → _get_agent().invoke(_initial_state(request.query))
```

Initial state:
```python
{
    "query": "What are the key differences between LangChain and LlamaIndex for building RAG systems?",
    "sub_queries": [], "knowledge": [], "errors": [], "metrics": [],
    "evaluation": {}, "iteration": 0,
    "token_budget": 50000, "tokens_used": 0, "final_answer": ""
}
```

#### 2. START → `plan` Node

The graph starts. `plan()` is called.

```
agent.py:238 → _tracked_llm_call(llm, [PLAN_PROMPT, query], "plan", json_mode=True)
```

LLM receives:
- System: Full PLAN_PROMPT with Tavily tool descriptions + credit costs
- Human: The raw query

LLM returns (JSON):
```json
{
  "sub_queries": [
    {"query": "LangChain vs LlamaIndex key differences RAG", "tool": "search",
     "params": {"search_depth": "basic", "max_results": 5, "topic": "general"},
     "reason": "Direct comparison from multiple sources"},
    {"query": "LangChain RAG implementation features tutorial", "tool": "search",
     "params": {"search_depth": "basic", "max_results": 5},
     "reason": "LangChain-specific RAG capabilities"},
    {"query": "LlamaIndex RAG features and use cases", "tool": "search",
     "params": {"search_depth": "basic", "max_results": 5},
     "reason": "LlamaIndex-specific RAG capabilities"}
  ]
}
```

Metric recorded: `{node: "plan", duration_ms: 4188.2, tokens_in: 299, tokens_out: 208}`

State update: `{sub_queries: [...], metrics: [metric], tokens_used: 507}`

#### 3. `plan` → `distribute_research` → Fan-Out 3 Workers

```
agent.py:583 → distribute_research(state)
agent.py:567 → _fan_out_workers(state, state["sub_queries"])
```

Creates 3 `Send` objects, each targeting `"research_worker"` with one sub-query:
```
Send("research_worker", {query: "...", sub_queries: [sq1], knowledge: [], ...})
Send("research_worker", {query: "...", sub_queries: [sq2], knowledge: [], ...})
Send("research_worker", {query: "...", sub_queries: [sq3], knowledge: [], ...})
```

#### 4. Three `research_worker` Nodes Execute in Parallel

**Worker 1:** "LangChain vs LlamaIndex key differences RAG"
```
agent.py:276 → search_tool.invoke({"query": "LangChain vs LlamaIndex...", "search_depth": "basic", "max_results": 5})
→ Tavily returns 5 results with scores
→ _parse_search_results() creates 5 KnowledgeEntry dicts (content truncated to 3000 chars)
→ Metric: {node: "research_worker:search", duration_ms: 1241.5}
```

**Worker 2:** "LangChain RAG implementation features tutorial" (runs simultaneously)
```
→ Tavily returns 5 results
→ 5 more KnowledgeEntry dicts
→ Metric: {node: "research_worker:search", duration_ms: 1307.3}
```

**Worker 3:** "LlamaIndex RAG features and use cases" (runs simultaneously)
```
→ Tavily returns 5 results
→ 5 more KnowledgeEntry dicts
→ Metric: {node: "research_worker:search", duration_ms: 1709.2}
```

**Fan-in:** All 15 knowledge entries are merged into `state["knowledge"]` via `operator.add` reducer. All 3 metrics are merged into `state["metrics"]`. Total wall-clock time: ~1.7s (the slowest worker), not ~4.3s (sum of all three).

#### 5. Workers → `error_handler` Node

```
agent.py:359 → unresolved = [e for e in state["errors"] if not e["resolved"]]
→ No errors! All 3 workers succeeded.
agent.py:362 → return {}  # Pass-through
```

#### 6. `error_handler` → `route_after_error_handler` → `evaluate`

```
agent.py:432 → retries = [sq for sq in normalized if sq["reason"].startswith("Retry")]
→ No retries found
→ return "evaluate"
```

#### 7. `evaluate` Node

```
agent.py:467 → valid_knowledge = [k for k in state["knowledge"] if k["relevance"] > 0.0]
→ 15 valid entries found
agent.py:479 → knowledge_summary = ... (each entry truncated to 500 chars for evaluator)
agent.py:484 → _tracked_llm_call(llm, [EVALUATE_PROMPT, summary], "evaluate", json_mode=True)
```

LLM returns:
```json
{"relevance": 0.9, "completeness": 0.8, "source_diversity": 0.6,
 "overall": 0.8, "gaps": [], "verdict": "sufficient"}
```

Metric: `{node: "evaluate", duration_ms: 1889.0, tokens_in: 1901, tokens_out: 55}`

#### 8. `evaluate` → `route_after_evaluate` → `synthesize`

```
agent.py:588 → verdict == "sufficient" → return "synthesize"
```

#### 9. `synthesize` Node

```
agent.py:534 → valid_knowledge = 15 entries
agent.py:538 → references = formatted with [1], [2], ... [15]
agent.py:549 → _tracked_llm_call(llm, [SYNTHESIZE_PROMPT, references], "synthesize")
```

LLM produces a comprehensive cited answer (~800 tokens) with inline [1][2]... references and a Sources section.

Metric: `{node: "synthesize", duration_ms: 15932.9, tokens_in: 3202, tokens_out: 802}`

#### 10. `synthesize` → END → Response

```
app.py:122-160 → Deduplicates sources, compiles metrics, returns ResearchResponse
```

### Complete Timeline

```
t=0.0s    → Request received
t=0.0s    → plan starts (LLM call)
t=4.2s    → plan completes. 3 sub-queries generated
t=4.2s    → 3 workers fan out (parallel)
t=4.2s    │ Worker 1: TavilySearch starts
t=4.2s    │ Worker 2: TavilySearch starts
t=4.2s    │ Worker 3: TavilySearch starts
t=5.4s    │ Worker 1: complete (1.2s)
t=5.5s    │ Worker 2: complete (1.3s)
t=5.9s    │ Worker 3: complete (1.7s) ← bottleneck
t=5.9s    → All workers done. 15 knowledge entries merged
t=5.9s    → error_handler: no errors, pass-through
t=5.9s    → evaluate starts (LLM call)
t=7.8s    → evaluate completes. Score: 0.8, verdict: sufficient
t=7.8s    → synthesize starts (LLM call)
t=23.7s   → synthesize completes. Answer generated
t=23.7s   → Response returned (total: ~26s)
```

### Token Breakdown

```
Plan:       299 in + 208 out = 507 tokens
Worker 1:   0 (no LLM call — pure tool execution)
Worker 2:   0
Worker 3:   0
Evaluate:   1901 in + 55 out = 1956 tokens
Synthesize: 3202 in + 802 out = 4004 tokens
─────────────────────────────────────────
Total:      5402 in + 1065 out = 6467 tokens (12.9% of 50k budget)
```

---

## 9. State Management & Data Flow

### How State Flows Through the Graph

```
                    ┌──────────────────────────────────────────────────────────────┐
                    │                      AgentState                              │
                    ├──────────────────────────────────────────────────────────────┤
Node                │ query │ sub_queries │ knowledge │ errors │ metrics │ eval  │ iteration │ tokens_used │ final_answer │
────────────────────┼───────┼─────────────┼───────────┼────────┼─────────┼───────┼───────────┼─────────────┼──────────────┤
Initial             │ "..." │ []          │ []        │ []     │ []      │ {}    │ 0         │ 0           │ ""           │
After plan          │ "..." │ [sq1,sq2,3] │ []        │ []     │ [m1]    │ {}    │ 0         │ 507         │ ""           │
After workers       │ "..." │ [sq1,sq2,3] │ [15 items]│ []     │ [m1-m4] │ {}    │ 0         │ 507         │ ""           │
After error_handler │ "..." │ [sq1,sq2,3] │ [15 items]│ []     │ [m1-m4] │ {}    │ 0         │ 507         │ ""           │
After evaluate      │ "..." │ [sq1,sq2,3] │ [15 items]│ []     │ [m1-m5] │ {0.8} │ 1         │ 2463        │ ""           │
After synthesize    │ "..." │ [sq1,sq2,3] │ [15 items]│ []     │ [m1-m6] │ {0.8} │ 1         │ 6467        │ "Answer..."  │
```

### The Reducer Pattern

Three fields use `Annotated[list[...], operator.add]`:

```python
knowledge: Annotated[list[KnowledgeEntry], operator.add]
errors: Annotated[list[ErrorRecord], operator.add]
metrics: Annotated[list[NodeMetric], operator.add]
```

**What this means:** When a node returns `{"knowledge": [entry1, entry2]}`, LangGraph APPENDS these to the existing knowledge list rather than replacing it. This is critical for:
1. **Parallel workers:** 3 workers each return 5 entries → state has 15 entries
2. **Refinement loops:** Iteration 2 adds new knowledge on top of iteration 1's knowledge
3. **Metrics accumulation:** Every node's metrics are preserved for the full pipeline report

**Fields WITHOUT reducers** (like `sub_queries`, `evaluation`, `iteration`) are **overwritten** by each node. This is intentional — the evaluator's refined sub-queries should replace the plan's original sub-queries, not accumulate.

---

## 10. Error Handling & Self-Healing

### Three Layers of Error Defense

#### Layer 1: Worker-Level Retry (agent.py:271-327)

Each research worker has its own retry loop:

```
Attempt 1: Execute Tavily call
  → Success? Break and return results
  → Rate limit? Backoff 1.5s, downgrade params, retry
  → Network/timeout? Wait 1s, retry
  → Other error? Break (escalate to error_handler)

Attempt 2: Same with longer backoff
  → Rate limit? Backoff 2.25s (1.5^2)
  → Still failing? Break

Attempt 3 (MAX_RETRIES + 1 = 3): Final attempt
  → Failed? Record ErrorRecord with resolved=False
```

#### Layer 2: Error Handler Node (agent.py:358-429)

After ALL workers complete, the error handler analyzes failures:

1. Collects all unresolved errors
2. Classifies error distribution (e.g., "2 rate_limit, 1 empty_results")
3. Checks token budget (skip retries if 80%+ consumed)
4. Sends failure summary to LLM, which generates alternative sub-queries
5. Fans out retry workers for the alternative queries
6. Marks original errors as resolved

#### Layer 3: Evaluation Graceful Degradation (agent.py:453-465)

If all retries fail and we still have insufficient data:
- The evaluator scores whatever knowledge IS available
- If score is low, it tries one more refinement iteration
- After 3 iterations OR budget exhaustion → forces synthesis with whatever data exists
- Synthesizer includes error note: "N retrieval errors occurred, M resolved via retry"

### Error Recovery Example

```
Query: "Compare Tesla stock performance to market index"
Plan generates: sub_query with tool="search", params={topic: "finance", search_depth: "advanced"}

Worker attempt 1: TavilySearch → 429 Rate Limit
  → classify_error → "rate_limit"
  → backoff 1.5s
  → downgrade: search_depth="basic", max_results=3

Worker attempt 2: TavilySearch (basic) → Success! 3 results returned
  → No error recorded, results flow to evaluate

(If attempt 2 also failed):
Worker attempt 3: TavilySearch → Timeout
  → classify_error → "timeout"
  → All retries exhausted
  → ErrorRecord: {failed_query: "...", error_type: "rate_limit", resolved: False}

Error handler: sees 1 unresolved error
  → LLM generates: {query: "Tesla stock vs S&P 500 performance", tool: "search",
                     params: {search_depth: "basic"}, reason: "Retry: broadened terms"}
  → Fans out 1 retry worker
  → Original error marked resolved=True
```

---

## 11. Observability & Metrics

### What Gets Tracked

Every LLM call goes through `_tracked_llm_call()` which captures:

| Field | Source | Purpose |
|-------|--------|---------|
| `node` | Function name | Identify which pipeline stage |
| `duration_ms` | `time.time()` delta | Latency monitoring |
| `tokens_in` | `response.usage_metadata.input_tokens` | Cost tracking |
| `tokens_out` | `response.usage_metadata.output_tokens` | Cost tracking |
| `timestamp` | `datetime.now(UTC).isoformat()` | Ordering/debugging |

Research workers also record duration (but tokens_in/out = 0 since they make no LLM calls).

### Pipeline Metrics Response

The `/run` endpoint compiles all per-node metrics into a `PipelineMetrics` object:

```json
{
  "metrics": {
    "total_duration_ms": 26268.1,
    "total_tokens_in": 5402,
    "total_tokens_out": 1065,
    "total_tokens": 6467,
    "token_budget": 50000,
    "budget_used_pct": 12.9,
    "node_breakdown": [
      {"node": "plan", "duration_ms": 4188.2, "tokens_in": 299, "tokens_out": 208, "timestamp": "..."},
      {"node": "research_worker:search", "duration_ms": 1241.5, "tokens_in": 0, "tokens_out": 0, "timestamp": "..."},
      {"node": "research_worker:search", "duration_ms": 1307.3, "tokens_in": 0, "tokens_out": 0, "timestamp": "..."},
      {"node": "research_worker:search", "duration_ms": 1709.2, "tokens_in": 0, "tokens_out": 0, "timestamp": "..."},
      {"node": "evaluate", "duration_ms": 1889.0, "tokens_in": 1901, "tokens_out": 55, "timestamp": "..."},
      {"node": "synthesize", "duration_ms": 15932.9, "tokens_in": 3202, "tokens_out": 802, "timestamp": "..."}
    ]
  }
}
```

### What You Can Learn From Metrics

- **Which node is the bottleneck?** Synthesize takes 60% of total time (expected — it generates the longest output)
- **Are workers truly parallel?** All 3 workers have similar timestamps (within 100ms), confirming parallel execution
- **Token efficiency:** 6,467 tokens total = 12.9% of budget. Simple queries are very efficient.
- **Where tokens go:** Synthesize uses 62% of tokens (it receives all knowledge as context). Plan uses 8%.

---

## 12. API Reference

### `POST /run` — Full Research Pipeline

**Request:**
```json
{"query": "Your research question here"}
```

**Response:**
```json
{
  "query": "string — original query",
  "answer": "string — comprehensive cited answer",
  "sources": [
    {"url": "string", "title": "string", "tool": "search|extract|crawl"}
  ],
  "errors": [
    {
      "failed_query": "string", "failed_tool": "string",
      "error_type": "rate_limit|network|timeout|bad_query|empty_results|unknown",
      "error_msg": "string", "retry_strategy": "string", "resolved": true
    }
  ],
  "evaluation": {
    "relevance": 0.0-1.0, "completeness": 0.0-1.0,
    "source_diversity": 0.0-1.0, "overall": 0.0-1.0,
    "gaps": ["string"], "verdict": "sufficient|refine"
  },
  "iterations": 1-3,
  "metrics": {
    "total_duration_ms": 0.0,
    "total_tokens_in": 0, "total_tokens_out": 0, "total_tokens": 0,
    "token_budget": 50000, "budget_used_pct": 0.0,
    "node_breakdown": [{"node": "string", "duration_ms": 0.0, "tokens_in": 0, "tokens_out": 0, "timestamp": "ISO8601"}]
  }
}
```

### `POST /stream` — Real-Time SSE Pipeline Progress

**Request:** Same as `/run`.

**Response:** `text/event-stream` with events:
```
data: {"node": "plan", "data": {"sub_queries": [...]}}
data: {"node": "research_worker", "data": {"knowledge": [...]}}
data: {"node": "error_handler", "data": {...}}
data: {"node": "evaluate", "data": {"evaluation": {...}}}
data: {"node": "synthesize", "data": {"final_answer": "..."}}
data: {"node": "done", "data": {}}
```

On error: `data: {"node": "error", "data": {"message": "..."}}`

### `GET /health` — Health Check

**Response:** `{"status": "ok"}`

---

## 13. Real Test Results

### Test Query

```bash
curl -X POST http://localhost:8000/run \
  -H "Content-Type: application/json" \
  -d '{"query": "What are the key differences between LangChain and LlamaIndex for building RAG systems?"}'
```

### Actual Results (March 14, 2026)

| Metric | Value |
|--------|-------|
| **Total duration** | 26.3 seconds |
| **Iterations** | 1 (sufficient on first pass) |
| **Sub-queries generated** | 3 |
| **Workers executed** | 3 (parallel) |
| **Knowledge entries** | 15 (5 per worker) |
| **Sources in response** | 15 (deduplicated) |
| **Errors** | 0 |
| **Total tokens** | 6,467 (12.9% of 50k budget) |
| **Evaluation scores** | Relevance: 0.9, Completeness: 0.8, Diversity: 0.6, Overall: 0.8 |
| **Verdict** | "sufficient" |

### Latency Breakdown

| Node | Duration | % of Total |
|------|----------|-----------|
| plan | 4,188ms | 15.9% |
| research_worker:search (x3, parallel) | 1,242-1,709ms | 6.5% |
| evaluate | 1,889ms | 7.2% |
| synthesize | 15,933ms | 60.6% |

### Token Breakdown

| Node | Input | Output | Total | % of Total |
|------|-------|--------|-------|-----------|
| plan | 299 | 208 | 507 | 7.8% |
| workers (x3) | 0 | 0 | 0 | 0% |
| evaluate | 1,901 | 55 | 1,956 | 30.2% |
| synthesize | 3,202 | 802 | 4,004 | 61.9% |

---

## 14. Setup & Running

### Prerequisites

- Python 3.9+
- Tavily API key (free at [app.tavily.com](https://app.tavily.com/home) — 1000 credits/month, no credit card)
- OpenAI API key

### Installation

```bash
cd ~/Developer/adaptive-research-agent
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

### Configuration

Create `.env`:
```
TAVILY_API_KEY=your_tavily_key_here
OPENAI_API_KEY=your_openai_key_here
TOKEN_BUDGET=50000    # optional, default 50000
PORT=8000             # optional, default 8000
```

### Running

```bash
python app.py
```

Server starts on `http://localhost:8000`.

### Testing

```bash
# Health check
curl http://localhost:8000/health

# Full pipeline
curl -X POST http://localhost:8000/run \
  -H "Content-Type: application/json" \
  -d '{"query": "What are the latest developments in AI agents?"}'

# Streaming
curl -N -X POST http://localhost:8000/stream \
  -H "Content-Type: application/json" \
  -d '{"query": "Compare LangChain vs LlamaIndex for RAG"}'
```

### File Structure

```
adaptive-research-agent/
├── agent.py            # Core pipeline: state types, prompts, 5 nodes, graph wiring (668 lines)
├── app.py              # FastAPI server: endpoints, response models (222 lines)
├── requirements.txt    # Minimal dependencies (7 packages)
├── .env                # API keys (not committed)
├── .gitignore          # Standard Python gitignore
├── README.MD           # Project overview + Technical Statement
├── DOCUMENTATION.md    # This file
└── venv/               # Virtual environment
```
