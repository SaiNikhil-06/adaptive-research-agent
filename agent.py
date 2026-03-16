from __future__ import annotations

import json
import logging
import operator
import time
from datetime import datetime, timezone
from typing import Annotated, TypedDict

from langchain_core.messages import SystemMessage, HumanMessage
from langchain_openai import ChatOpenAI
from langchain_tavily import TavilyCrawl, TavilyExtract, TavilySearch
from langgraph.graph import StateGraph, START, END
from langgraph.types import Send

logger = logging.getLogger(__name__)

MAX_RETRIES = 2
BACKOFF_BASE = 1.5  # seconds, exponential backoff multiplier
DEFAULT_TOKEN_BUDGET = 50_000


# ---------------------------------------------------------------------------
# State types
# ---------------------------------------------------------------------------

class SubQuery(TypedDict):
    query: str
    tool: str        # "search" | "extract" | "crawl"
    params: dict
    reason: str


class KnowledgeEntry(TypedDict):
    content: str
    url: str
    title: str
    source_tool: str
    relevance: float


class ErrorRecord(TypedDict):
    failed_query: str
    failed_tool: str
    error_type: str      # "rate_limit" | "network" | "timeout" | "empty_results" | "unknown"
    error_msg: str
    retry_strategy: str
    resolved: bool


class NodeMetric(TypedDict):
    node: str
    duration_ms: float
    tokens_in: int
    tokens_out: int
    timestamp: str


class Evaluation(TypedDict):
    relevance: float
    completeness: float
    source_diversity: float
    overall: float
    gaps: list[str]
    verdict: str


class AgentState(TypedDict):
    query: str
    sub_queries: list[SubQuery]
    knowledge: Annotated[list[KnowledgeEntry], operator.add]
    errors: Annotated[list[ErrorRecord], operator.add]
    metrics: Annotated[list[NodeMetric], operator.add]
    evaluation: Evaluation
    iteration: int
    token_budget: int
    tokens_used: int
    final_answer: str


# ---------------------------------------------------------------------------
# Prompts
# ---------------------------------------------------------------------------

PLAN_PROMPT = """You are a research planner. Given a user query, decompose it into 1-4 targeted sub-queries. For each, select the best Tavily tool and parameters.

Tool options:
- "search": Web search. Best for factual questions, recent events, broad topics.
  Params: search_depth ("basic"|"advanced"), topic ("general"|"news"|"finance"), max_results (1-7), time_range ("day"|"week"|"month"|"year"|null), include_domains (list|null), exclude_domains (list|null).
- "extract": Extract content from specific URLs. Use when the query references or implies specific websites.
  Params: urls (list of URLs), extract_depth ("basic"|"advanced").
- "crawl": Crawl a website. Use for documentation sites, multi-page content from one domain.
  Params: url (single starting URL), max_depth (1-3), limit (5-15), instructions (str|null).

Credit budget: prefer "basic" search_depth (1 credit) over "advanced" (2 credits) unless precision is critical. Keep max_results <= 5 for focused queries.

Respond ONLY with JSON:
{"sub_queries": [{"query": "...", "tool": "search"|"extract"|"crawl", "params": {...}, "reason": "..."}]}"""

EVALUATE_PROMPT = """You are a research quality evaluator. Given a query and gathered knowledge entries, assess whether the retrieved information sufficiently answers the query.

Score each dimension 0.0 to 1.0:
- relevance: Does the knowledge directly address the query?
- completeness: Are all aspects of the query covered?
- source_diversity: Are there multiple independent sources?

Compute: overall = 0.4*relevance + 0.4*completeness + 0.2*source_diversity

If overall >= 0.7: verdict = "sufficient", gaps = []
If overall < 0.7: verdict = "refine", gaps = list of what's missing, and include "refined_sub_queries" targeting the gaps (same format as planner output).

Respond ONLY with JSON:
{"relevance": 0.0, "completeness": 0.0, "source_diversity": 0.0, "overall": 0.0, "gaps": [], "verdict": "sufficient"|"refine", "refined_sub_queries": [...]}"""

SYNTHESIZE_PROMPT = """You are a research synthesizer. Using ONLY the provided knowledge entries, write a comprehensive answer to the user's query.

Rules:
- Cite sources with inline references [1], [2], etc. matching entry numbers.
- If entries conflict, note the disagreement and present both sides.
- If knowledge is insufficient for any part, say so explicitly rather than guessing.
- Be concise but thorough. No filler or preamble.
- End with a "Sources:" section listing each cited source as: [n] title - url"""

ERROR_RETRY_PROMPT = """You are a search error recovery specialist. Some research sub-queries failed. Analyze the failures and generate alternative sub-queries more likely to succeed.

Common fixes:
- Rate limited → simplify query, use basic search depth
- Too specific → broaden search terms
- Wrong tool → switch to "search" (most reliable)
- Network/timeout → retry same query with basic depth

For each failed query, generate ONE retry sub-query.

Respond ONLY with JSON:
{"retry_sub_queries": [{"query": "...", "tool": "search", "params": {"search_depth": "basic", "max_results": 3}, "reason": "Retry: ..."}]}"""


# ---------------------------------------------------------------------------
# Error classification
# ---------------------------------------------------------------------------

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


# ---------------------------------------------------------------------------
# LLM call wrapper with token + latency tracking
# ---------------------------------------------------------------------------

def _tracked_llm_call(llm, messages, node_name, json_mode=False):
    """Call LLM and return (response, metric). Tracks tokens and latency."""
    start = time.time()
    kwargs = {}
    if json_mode:
        kwargs["response_format"] = {"type": "json_object"}

    response = llm.invoke(messages, **kwargs)
    duration_ms = (time.time() - start) * 1000

    tokens_in = 0
    tokens_out = 0
    if hasattr(response, "usage_metadata") and response.usage_metadata:
        tokens_in = response.usage_metadata.get("input_tokens", 0)
        tokens_out = response.usage_metadata.get("output_tokens", 0)

    metric: NodeMetric = {
        "node": node_name,
        "duration_ms": round(duration_ms, 1),
        "tokens_in": tokens_in,
        "tokens_out": tokens_out,
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }

    return response, metric


# ---------------------------------------------------------------------------
# Sub-query normalization
# ---------------------------------------------------------------------------

def _normalize_sub_query(sq, fallback_query: str) -> SubQuery:
    if isinstance(sq, str):
        return {
            "query": sq,
            "tool": "search",
            "params": {"search_depth": "basic", "max_results": 5},
            "reason": "Auto-normalized from string",
        }
    if isinstance(sq, dict):
        return {
            "query": sq.get("query", fallback_query),
            "tool": sq.get("tool", "search"),
            "params": sq.get("params") if isinstance(sq.get("params"), dict) else {},
            "reason": sq.get("reason", ""),
        }
    return _fallback_query(fallback_query)


def _fallback_query(query: str) -> SubQuery:
    return {
        "query": query,
        "tool": "search",
        "params": {"search_depth": "advanced", "max_results": 5},
        "reason": "Fallback query",
    }


# ---------------------------------------------------------------------------
# Graph builder
# ---------------------------------------------------------------------------

def build_research_agent(
    tavily_api_key: str,
    openai_api_key: str,
    model: str = "gpt-4o-mini",
    token_budget: int = DEFAULT_TOKEN_BUDGET,
):
    """Build and compile the production-grade adaptive research agent."""

    llm = ChatOpenAI(model=model, api_key=openai_api_key)

    search_tool = TavilySearch(api_key=tavily_api_key, max_results=5)
    extract_tool = TavilyExtract(api_key=tavily_api_key)
    crawl_tool = TavilyCrawl(api_key=tavily_api_key, limit=10)

    # -- plan node ----------------------------------------------------------

    def plan(state: AgentState) -> dict:
        response, metric = _tracked_llm_call(
            llm,
            [SystemMessage(content=PLAN_PROMPT), HumanMessage(content=state["query"])],
            "plan",
            json_mode=True,
        )

        try:
            parsed = json.loads(response.content)
            raw_queries = parsed["sub_queries"]
            sub_queries = [_normalize_sub_query(sq, state["query"]) for sq in raw_queries]
        except (json.JSONDecodeError, KeyError):
            logger.warning("Planner returned invalid JSON, using fallback search")
            sub_queries = [_fallback_query(state["query"])]

        new_tokens = metric["tokens_in"] + metric["tokens_out"]
        return {
            "sub_queries": sub_queries,
            "metrics": [metric],
            "tokens_used": state.get("tokens_used", 0) + new_tokens,
        }

    # -- research worker node -----------------------------------------------

    def research_worker(state: AgentState) -> dict:
        raw_sq = state["sub_queries"][0]
        sq = _normalize_sub_query(raw_sq, state["query"])
        entries: list[KnowledgeEntry] = []
        error_records: list[ErrorRecord] = []

        start = time.time()
        last_error = None

        for attempt in range(MAX_RETRIES + 1):
            try:
                tool_name = sq["tool"]
                params = sq.get("params", {})

                if tool_name == "search":
                    invoke_params = {"query": sq["query"]}
                    for k in ("search_depth", "topic", "max_results", "time_range",
                              "include_domains", "exclude_domains"):
                        if params.get(k) is not None:
                            invoke_params[k] = params[k]
                    results = search_tool.invoke(invoke_params)
                    entries.extend(_parse_search_results(results))

                elif tool_name == "extract":
                    urls = params.get("urls", [])
                    if urls:
                        results = extract_tool.invoke({
                            "urls": urls,
                            "extract_depth": params.get("extract_depth", "basic"),
                        })
                        entries.extend(_parse_extract_results(results))

                elif tool_name == "crawl":
                    url = params.get("url", "")
                    if url:
                        results = crawl_tool.invoke({
                            "url": url,
                            "max_depth": params.get("max_depth", 1),
                            "limit": params.get("limit", 10),
                        })
                        entries.extend(_parse_crawl_results(results))

                # Success — break retry loop
                if entries:
                    break

            except Exception as e:
                last_error = e
                error_type = _classify_error(e)
                logger.warning(
                    "Worker attempt %d/%d failed for '%s' [%s]: %s",
                    attempt + 1, MAX_RETRIES + 1, sq["query"], error_type, e,
                )

                if error_type == "rate_limit" and attempt < MAX_RETRIES:
                    backoff = BACKOFF_BASE ** (attempt + 1)
                    logger.info("Rate limited — backing off %.1fs", backoff)
                    time.sleep(backoff)
                    # Downgrade to basic search on retry
                    sq = {**sq, "params": {**params, "search_depth": "basic", "max_results": 3}}
                    continue
                elif error_type in ("network", "timeout") and attempt < MAX_RETRIES:
                    time.sleep(1)
                    continue
                else:
                    break

        duration_ms = (time.time() - start) * 1000
        metric: NodeMetric = {
            "node": f"research_worker:{sq['tool']}",
            "duration_ms": round(duration_ms, 1),
            "tokens_in": 0,
            "tokens_out": 0,
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }

        if not entries:
            error_type = _classify_error(last_error) if last_error else "empty_results"
            entries.append({
                "content": f"FAILED: No results for: {sq['query']}",
                "url": "", "title": "",
                "source_tool": "none", "relevance": 0.0,
            })
            error_records.append({
                "failed_query": sq["query"],
                "failed_tool": sq["tool"],
                "error_type": error_type,
                "error_msg": str(last_error) if last_error else "Empty results after retries",
                "retry_strategy": "",
                "resolved": False,
            })

        return {"knowledge": entries, "errors": error_records, "metrics": [metric]}

    # -- error handler node -------------------------------------------------

    def error_handler(state: AgentState) -> dict:
        unresolved = [e for e in state.get("errors", []) if not e["resolved"]]
        failed_knowledge = [k for k in state["knowledge"] if k["relevance"] == 0.0]

        if not unresolved and not failed_knowledge:
            return {}

        logger.info(
            "Error handler: %d unresolved errors, %d failed entries",
            len(unresolved), len(failed_knowledge),
        )

        # Classify error distribution for logging
        error_types = {}
        for e in unresolved:
            t = e.get("error_type", "unknown")
            error_types[t] = error_types.get(t, 0) + 1
        if error_types:
            logger.info("Error distribution: %s", error_types)

        # Check token budget before making an LLM call for retries
        if state.get("tokens_used", 0) >= state.get("token_budget", DEFAULT_TOKEN_BUDGET) * 0.8:
            logger.info("Token budget 80%% consumed, skipping retries to save budget")
            updated_errors = [{**e, "retry_strategy": "Skipped: token budget", "resolved": True} for e in unresolved]
            return {"errors": updated_errors}

        failure_summary = "\n".join(
            f"- Query: '{e['failed_query']}' | Tool: {e['failed_tool']} | Type: {e.get('error_type', '?')} | Error: {e['error_msg']}"
            for e in unresolved
        )
        if not failure_summary:
            failure_summary = "\n".join(
                f"- Query returned no useful results: '{k['content']}'"
                for k in failed_knowledge[:5]
            )

        response, metric = _tracked_llm_call(
            llm,
            [
                SystemMessage(content=ERROR_RETRY_PROMPT),
                HumanMessage(content=f"Original query: {state['query']}\n\nFailed sub-queries:\n{failure_summary}"),
            ],
            "error_handler",
            json_mode=True,
        )

        new_tokens = metric["tokens_in"] + metric["tokens_out"]

        try:
            parsed = json.loads(response.content)
            retry_queries = parsed.get("retry_sub_queries", [])
        except (json.JSONDecodeError, KeyError):
            logger.warning("Error handler LLM returned invalid JSON, skipping retries")
            retry_queries = []

        updated_errors: list[ErrorRecord] = []
        for e in unresolved:
            updated_errors.append({
                **e,
                "retry_strategy": f"Retried: broadened search (was {e.get('error_type', 'unknown')})",
                "resolved": True,
            })

        result: dict = {
            "errors": updated_errors,
            "metrics": [metric],
            "tokens_used": state.get("tokens_used", 0) + new_tokens,
        }
        if retry_queries:
            result["sub_queries"] = retry_queries

        return result

    def route_after_error_handler(state: AgentState):
        normalized = [_normalize_sub_query(sq, state["query"]) for sq in state.get("sub_queries", [])]
        retries = [sq for sq in normalized if sq.get("reason", "").startswith("Retry")]

        if retries:
            return [
                Send("research_worker", {
                    "query": state["query"],
                    "sub_queries": [sq],
                    "knowledge": [], "errors": [], "metrics": [],
                    "evaluation": state.get("evaluation", {}),
                    "iteration": state.get("iteration", 0),
                    "token_budget": state.get("token_budget", DEFAULT_TOKEN_BUDGET),
                    "tokens_used": state.get("tokens_used", 0),
                    "final_answer": "",
                })
                for sq in retries
            ]
        return "evaluate"

    # -- evaluate node ------------------------------------------------------

    def evaluate(state: AgentState) -> dict:
        # Token budget check — force synthesis if exhausted
        if state.get("tokens_used", 0) >= state.get("token_budget", DEFAULT_TOKEN_BUDGET):
            logger.info("Token budget exhausted (%d/%d), forcing synthesis",
                        state["tokens_used"], state["token_budget"])
            return {
                "evaluation": {
                    "relevance": 0.5, "completeness": 0.5, "source_diversity": 0.5,
                    "overall": 0.5, "gaps": ["Budget exhausted — synthesizing with available data"],
                    "verdict": "sufficient",
                },
                "iteration": state["iteration"] + 1,
            }

        valid_knowledge = [k for k in state["knowledge"] if k["relevance"] > 0.0]

        if not valid_knowledge:
            return {
                "evaluation": {
                    "relevance": 0.0, "completeness": 0.0, "source_diversity": 0.0,
                    "overall": 0.0, "gaps": ["No valid results retrieved"],
                    "verdict": "refine",
                },
                "iteration": state["iteration"] + 1,
            }

        knowledge_summary = "\n\n".join(
            f"[{i + 1}] ({e['source_tool']}) {e['url']}\n{e['content'][:500]}"
            for i, e in enumerate(valid_knowledge)
        )

        response, metric = _tracked_llm_call(
            llm,
            [
                SystemMessage(content=EVALUATE_PROMPT),
                HumanMessage(content=f"Query: {state['query']}\n\nGathered Knowledge:\n{knowledge_summary}"),
            ],
            "evaluate",
            json_mode=True,
        )

        new_tokens = metric["tokens_in"] + metric["tokens_out"]

        try:
            parsed = json.loads(response.content)
            evaluation: Evaluation = {
                "relevance": float(parsed.get("relevance", 0)),
                "completeness": float(parsed.get("completeness", 0)),
                "source_diversity": float(parsed.get("source_diversity", 0)),
                "overall": float(parsed.get("overall", 0)),
                "gaps": parsed.get("gaps", []),
                "verdict": parsed.get("verdict", "sufficient"),
            }
        except (json.JSONDecodeError, KeyError, ValueError):
            logger.warning("Evaluator returned invalid JSON, marking as sufficient")
            evaluation = {
                "relevance": 0.5, "completeness": 0.5, "source_diversity": 0.5,
                "overall": 0.5, "gaps": [], "verdict": "sufficient",
            }
            return {
                "evaluation": evaluation,
                "iteration": state["iteration"] + 1,
                "metrics": [metric],
                "tokens_used": state.get("tokens_used", 0) + new_tokens,
            }

        result: dict = {
            "evaluation": evaluation,
            "iteration": state["iteration"] + 1,
            "metrics": [metric],
            "tokens_used": state.get("tokens_used", 0) + new_tokens,
        }

        if evaluation["verdict"] == "refine" and parsed.get("refined_sub_queries"):
            result["sub_queries"] = parsed["refined_sub_queries"]

        return result

    # -- synthesize node ----------------------------------------------------

    def synthesize(state: AgentState) -> dict:
        valid_knowledge = [k for k in state["knowledge"] if k["relevance"] > 0.0]
        if not valid_knowledge:
            valid_knowledge = state["knowledge"]

        references = "\n\n".join(
            f"[{i + 1}] {e['title'] or e['url']}\nSource: {e['url']}\n{e['content']}"
            for i, e in enumerate(valid_knowledge)
        )

        error_note = ""
        errors = state.get("errors", [])
        if errors:
            resolved = sum(1 for e in errors if e["resolved"])
            error_note = f"\n\nNote: {len(errors)} retrieval errors occurred, {resolved} resolved via retry."

        response, metric = _tracked_llm_call(
            llm,
            [
                SystemMessage(content=SYNTHESIZE_PROMPT),
                HumanMessage(content=f"Query: {state['query']}\n\nKnowledge Entries:\n{references}{error_note}"),
            ],
            "synthesize",
        )

        new_tokens = metric["tokens_in"] + metric["tokens_out"]
        return {
            "final_answer": response.content,
            "metrics": [metric],
            "tokens_used": state.get("tokens_used", 0) + new_tokens,
        }

    # -- fan-out routing ----------------------------------------------------

    def _fan_out_workers(state: AgentState, sub_queries: list) -> list[Send]:
        normalized = [_normalize_sub_query(sq, state["query"]) for sq in sub_queries]
        return [
            Send("research_worker", {
                "query": state["query"],
                "sub_queries": [sq],
                "knowledge": [], "errors": [], "metrics": [],
                "evaluation": state.get("evaluation", {}),
                "iteration": state.get("iteration", 0),
                "token_budget": state.get("token_budget", DEFAULT_TOKEN_BUDGET),
                "tokens_used": state.get("tokens_used", 0),
                "final_answer": "",
            })
            for sq in normalized
        ]

    def distribute_research(state: AgentState) -> list[Send]:
        return _fan_out_workers(state, state["sub_queries"])

    def route_after_evaluate(state: AgentState):
        budget_exhausted = state.get("tokens_used", 0) >= state.get("token_budget", DEFAULT_TOKEN_BUDGET)
        if state["evaluation"]["verdict"] == "sufficient" or state["iteration"] >= 3 or budget_exhausted:
            if state["iteration"] >= 3:
                logger.info("Max iterations reached, forcing synthesis")
            if budget_exhausted:
                logger.info("Token budget exhausted, forcing synthesis")
            return "synthesize"
        return _fan_out_workers(state, state["sub_queries"])

    # -- wire the graph -----------------------------------------------------

    graph = StateGraph(AgentState)

    graph.add_node("plan", plan)
    graph.add_node("research_worker", research_worker)
    graph.add_node("error_handler", error_handler)
    graph.add_node("evaluate", evaluate)
    graph.add_node("synthesize", synthesize)

    graph.add_edge(START, "plan")
    graph.add_conditional_edges("plan", distribute_research, ["research_worker"])
    graph.add_edge("research_worker", "error_handler")
    graph.add_conditional_edges(
        "error_handler", route_after_error_handler, ["research_worker", "evaluate"],
    )
    graph.add_conditional_edges(
        "evaluate", route_after_evaluate, ["research_worker", "synthesize"],
    )
    graph.add_edge("synthesize", END)

    return graph.compile()


# ---------------------------------------------------------------------------
# Result parsers
# ---------------------------------------------------------------------------

def _parse_search_results(results) -> list[KnowledgeEntry]:
    entries = []
    if isinstance(results, dict):
        for r in results.get("results", []):
            entries.append({
                "content": r.get("content", "")[:3000],
                "url": r.get("url", ""),
                "title": r.get("title", ""),
                "source_tool": "search",
                "relevance": float(r.get("score", 0.5)),
            })
    elif isinstance(results, str):
        entries.append({"content": results[:3000], "url": "", "title": "", "source_tool": "search", "relevance": 0.5})
    else:
        entries.append({"content": str(results)[:3000], "url": "", "title": "", "source_tool": "search", "relevance": 0.5})
    return entries


def _parse_extract_results(results) -> list[KnowledgeEntry]:
    entries = []
    if isinstance(results, dict):
        for r in results.get("results", []):
            content = r.get("raw_content") or r.get("content") or ""
            entries.append({
                "content": content[:3000], "url": r.get("url", ""),
                "title": r.get("title", ""), "source_tool": "extract", "relevance": 0.7,
            })
    else:
        entries.append({"content": str(results)[:3000], "url": "", "title": "", "source_tool": "extract", "relevance": 0.7})
    return entries


def _parse_crawl_results(results) -> list[KnowledgeEntry]:
    entries = []
    if isinstance(results, dict):
        for r in results.get("results", []):
            content = r.get("raw_content") or r.get("content") or ""
            entries.append({
                "content": content[:3000], "url": r.get("url", ""),
                "title": r.get("title", ""), "source_tool": "crawl", "relevance": 0.6,
            })
    else:
        entries.append({"content": str(results)[:3000], "url": "", "title": "", "source_tool": "crawl", "relevance": 0.6})
    return entries
