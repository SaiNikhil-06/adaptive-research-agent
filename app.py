import json
import os
import logging

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from agent import build_research_agent, DEFAULT_TOKEN_BUDGET

load_dotenv()
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# App setup
# ---------------------------------------------------------------------------

app = FastAPI(
    title="Adaptive Research Agent",
    description="Production-grade research pipeline with parallel workers, self-evaluation, error recovery, and observability",
)

_agent = None


def _get_agent():
    global _agent
    if _agent is None:
        tavily_key = os.getenv("TAVILY_API_KEY")
        openai_key = os.getenv("OPENAI_API_KEY")
        if not tavily_key:
            raise RuntimeError("TAVILY_API_KEY not set — add it to .env")
        if not openai_key:
            raise RuntimeError("OPENAI_API_KEY not set — add it to .env")
        budget = int(os.getenv("TOKEN_BUDGET", DEFAULT_TOKEN_BUDGET))
        _agent = build_research_agent(tavily_key, openai_key, token_budget=budget)
    return _agent


def _initial_state(query: str) -> dict:
    return {
        "query": query,
        "sub_queries": [],
        "knowledge": [],
        "errors": [],
        "metrics": [],
        "evaluation": {},
        "iteration": 0,
        "token_budget": int(os.getenv("TOKEN_BUDGET", DEFAULT_TOKEN_BUDGET)),
        "tokens_used": 0,
        "final_answer": "",
    }


# ---------------------------------------------------------------------------
# Request / Response models
# ---------------------------------------------------------------------------

class QueryRequest(BaseModel):
    query: str


class SourceEntry(BaseModel):
    url: str
    title: str
    tool: str


class ErrorEntry(BaseModel):
    failed_query: str
    failed_tool: str
    error_type: str
    error_msg: str
    retry_strategy: str
    resolved: bool


class MetricEntry(BaseModel):
    node: str
    duration_ms: float
    tokens_in: int
    tokens_out: int
    timestamp: str


class PipelineMetrics(BaseModel):
    total_duration_ms: float
    total_tokens_in: int
    total_tokens_out: int
    total_tokens: int
    token_budget: int
    budget_used_pct: float
    node_breakdown: list[MetricEntry]


class ResearchResponse(BaseModel):
    query: str
    answer: str
    sources: list[SourceEntry]
    errors: list[ErrorEntry]
    evaluation: dict
    iterations: int
    metrics: PipelineMetrics


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------

@app.post("/run", response_model=ResearchResponse)
def run_agent(request: QueryRequest):
    """Execute the full research pipeline and return structured results with metrics."""
    try:
        result = _get_agent().invoke(_initial_state(request.query))

        # Deduplicate sources
        seen = set()
        sources = []
        for entry in result.get("knowledge", []):
            url = entry.get("url", "")
            if url and url not in seen and entry.get("relevance", 0) > 0:
                seen.add(url)
                sources.append(SourceEntry(
                    url=url,
                    title=entry.get("title", ""),
                    tool=entry.get("source_tool", ""),
                ))

        errors = [ErrorEntry(**e) for e in result.get("errors", [])]

        # Compile metrics
        raw_metrics = result.get("metrics", [])
        node_breakdown = [MetricEntry(**m) for m in raw_metrics]
        total_in = sum(m.get("tokens_in", 0) for m in raw_metrics)
        total_out = sum(m.get("tokens_out", 0) for m in raw_metrics)
        total_dur = sum(m.get("duration_ms", 0) for m in raw_metrics)
        total_tokens = total_in + total_out
        budget = result.get("token_budget", DEFAULT_TOKEN_BUDGET)

        pipeline_metrics = PipelineMetrics(
            total_duration_ms=round(total_dur, 1),
            total_tokens_in=total_in,
            total_tokens_out=total_out,
            total_tokens=total_tokens,
            token_budget=budget,
            budget_used_pct=round((total_tokens / budget * 100) if budget else 0, 1),
            node_breakdown=node_breakdown,
        )

        return ResearchResponse(
            query=request.query,
            answer=result.get("final_answer", ""),
            sources=sources,
            errors=errors,
            evaluation=result.get("evaluation", {}),
            iterations=result.get("iteration", 0),
            metrics=pipeline_metrics,
        )

    except Exception as e:
        logger.exception("Agent execution failed")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/stream")
async def stream_agent(request: QueryRequest):
    """Stream research pipeline progress via Server-Sent Events."""
    async def event_generator():
        try:
            async for event in _get_agent().astream(
                _initial_state(request.query), stream_mode="updates"
            ):
                for node_name, update in event.items():
                    payload = {"node": node_name, "data": _make_serializable(update)}
                    yield f"data: {json.dumps(payload)}\n\n"
            yield f"data: {json.dumps({'node': 'done', 'data': {}})}\n\n"
        except Exception as e:
            yield f"data: {json.dumps({'node': 'error', 'data': {'message': str(e)}})}\n\n"

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "Connection": "keep-alive"},
    )


@app.get("/health")
async def health():
    return {"status": "ok"}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_serializable(obj):
    if isinstance(obj, dict):
        return {k: _make_serializable(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_make_serializable(i) for i in obj]
    if hasattr(obj, "content"):
        return str(obj.content)
    try:
        json.dumps(obj)
        return obj
    except (TypeError, ValueError):
        return str(obj)


# ---------------------------------------------------------------------------
# Entrypoint
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import uvicorn

    port = int(os.getenv("PORT", 8000))
    uvicorn.run(app, host="0.0.0.0", port=port)
