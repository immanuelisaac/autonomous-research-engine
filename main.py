"""
Autonomous Multi-Agent Research Engine
========================================
Project    : Autonomous Multi-Agent Research Engine
Author     : Emmanuel
Student ID : 24WU0104008
Institution: Woxsen University
Program    : B.Tech Data Science (Semester 5)

Description
-----------
A production-ready FastAPI micro-service exposing a single POST /research
endpoint. Each request triggers a LangGraph-orchestrated multi-agent pipeline
that autonomously:
  1. Identifies authoritative source URLs (Manager Agent)
  2. Scrapes and vectorises content via ChromaDB (Scraper Agent)
  3. Quality-gates the retrieved context (Validator Agent)
  4. Synthesises a grounded, structured research report (Synthesis Agent)

All LLM calls are routed through OpenAI GPT-4o. Embeddings use
text-embedding-3-small. No API key is hard-coded; load from .env file.

Usage
-----
    # Create a .env file with: OPENAI_API_KEY=sk-...
    pip install -r requirements.txt
    python main.py
    # Then POST to http://localhost:8000/research
"""

import os
import traceback
from contextlib import asynccontextmanager

import uvicorn
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

# Load environment variables before importing agent modules
load_dotenv()

from agent_graph import research_app, AgentState  # noqa: E402 (post-env load)


# ---------------------------------------------------------------------------
# Application Lifespan
# ---------------------------------------------------------------------------

@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    FastAPI lifespan context manager.
    Validates critical environment variables on startup.
    """
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key or not api_key.startswith("sk-"):
        raise RuntimeError(
            "OPENAI_API_KEY is missing or invalid. "
            "Please set it in your .env file and restart the server."
        )
    print("[Startup] Autonomous Multi-Agent Research Engine is online.")
    print("[Startup] OpenAI API key loaded successfully.")
    yield
    print("[Shutdown] Research Engine shutting down.")


# ---------------------------------------------------------------------------
# FastAPI Application
# ---------------------------------------------------------------------------

app = FastAPI(
    title="Autonomous Multi-Agent Research Engine",
    description=(
        "A LangGraph-powered research pipeline that autonomously scrapes, "
        "vectorises, validates, and synthesises research reports."
    ),
    version="1.0.0",
    contact={
        "name": "Emmanuel",
        "url": "https://woxsen.edu.in",
    },
    lifespan=lifespan,
)

# Allow cross-origin requests (useful for frontend integrations)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------------------------------------------------------------------------
# Pydantic Schemas
# ---------------------------------------------------------------------------

class ResearchRequest(BaseModel):
    """Request payload for the /research endpoint."""
    query: str = Field(
        ...,
        min_length=10,
        max_length=500,
        description="The research question or topic to investigate.",
        examples=["What are the latest advancements in quantum computing?"],
    )


class ResearchResponse(BaseModel):
    """Successful response payload from the /research endpoint."""
    status: str = Field(
        default="success",
        description="Outcome status of the research pipeline run.",
    )
    query: str = Field(..., description="The original research query.")
    final_report: str = Field(
        ..., description="Synthesised Markdown research report."
    )
    sources: list[str] = Field(
        default_factory=list,
        description="List of URLs scraped during the research run.",
    )
    iterations_completed: int = Field(
        ..., description="Number of scrape-validate cycles completed."
    )
    validation_status: str = Field(
        ..., description="Final validation verdict: PASS or FAIL."
    )


class ErrorResponse(BaseModel):
    """Error response payload."""
    status: str = "error"
    detail: str


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@app.get("/", tags=["Health"])
async def health_check() -> dict:
    """
    Health-check endpoint.

    Returns:
        JSON confirming the service is running.
    """
    return {
        "service": "Autonomous Multi-Agent Research Engine",
        "status": "online",
        "version": "1.0.0",
        "author": "Emmanuel | 24WU0104008 | Woxsen University",
    }


@app.post(
    "/research",
    response_model=ResearchResponse,
    responses={500: {"model": ErrorResponse}},
    tags=["Research"],
    summary="Trigger an autonomous multi-agent research run",
    description=(
        "Accepts a research query, runs the full LangGraph pipeline "
        "(Manager -> Scraper -> Validator -> Synthesis), and returns a "
        "comprehensive, grounded research report."
    ),
)
async def run_research(request: ResearchRequest) -> ResearchResponse:
    """
    Execute the full autonomous research pipeline for the given query.

    The pipeline:
      1. **Manager Agent** — identifies 2 relevant source URLs.
      2. **Scraper Agent** — fetches, chunks, and vectorises page content.
      3. **Validator Agent** — assesses context quality; loops if insufficient.
      4. **Synthesis Agent** — generates a grounded Markdown research report.

    Args:
        request (ResearchRequest): JSON body containing the ``query`` field.

    Returns:
        ResearchResponse: Structured response with the final report and metadata.

    Raises:
        HTTPException 500: On unrecoverable pipeline errors.
    """
    print(f"\n{'='*60}")
    print(f"[API] New research request: {request.query}")
    print(f"{'='*60}")

    # Build initial state
    initial_state: AgentState = {
        "query": request.query,
        "target_urls": [],
        "retrieved_context": "",
        "validation_status": "",
        "validation_feedback": "",
        "iteration_count": 0,
        "final_report": "",
    }

    try:
        # Invoke the compiled LangGraph application
        final_state: AgentState = research_app.invoke(
            initial_state,
            config={"recursion_limit": 10},
        )
    except Exception as exc:
        tb = traceback.format_exc()
        print(f"[API] Pipeline error:\n{tb}")
        raise HTTPException(
            status_code=500,
            detail=f"Research pipeline encountered an error: {str(exc)}",
        ) from exc

    final_report = final_state.get("final_report", "")
    if not final_report:
        raise HTTPException(
            status_code=500,
            detail="Pipeline completed but produced no final report. Check server logs.",
        )

    print(f"[API] Research complete. Iterations: {final_state.get('iteration_count', 0)}")

    return ResearchResponse(
        status="success",
        query=request.query,
        final_report=final_report,
        sources=final_state.get("target_urls", []),
        iterations_completed=final_state.get("iteration_count", 0),
        validation_status=final_state.get("validation_status", "UNKNOWN"),
    )


# ---------------------------------------------------------------------------
# Entry Point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    uvicorn.run(
        "main:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
        log_level="info",
    )
