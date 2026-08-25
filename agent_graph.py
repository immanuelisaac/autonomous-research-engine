"""
agent_graph.py - LangGraph Stateful Multi-Agent Orchestration
Autonomous Multi-Agent Research Engine

Defines the agent state schema and four specialised agent nodes:
  1. manager_node   - Identifies research URLs from the user query
  2. scraper_node   - Scrapes URLs, stores and retrieves RAG context
  3. validator_node - Quality-gates the retrieved context
  4. synthesis_node - Writes the final grounded research report

Routing logic:
  Manager -> Scraper -> Validator --(PASS)--> Synthesis -> END
                             |----(FAIL)----> Scraper (loop)
"""

import os
import re
from typing import TypedDict, Annotated
from dotenv import load_dotenv

from langchain_openai import ChatOpenAI
from langgraph.graph import StateGraph, END
from langgraph.graph.message import add_messages

import rag_engine
from tools import scrape_webpage

load_dotenv()

# ---------------------------------------------------------------------------
# LLM singleton
# ---------------------------------------------------------------------------

_LLM = ChatOpenAI(
    model="gpt-4o",
    temperature=0.2,
    openai_api_key=os.getenv("OPENAI_API_KEY"),
)

_MAX_ITERATIONS = 2  # Force PASS after this many scrape rounds


# ---------------------------------------------------------------------------
# Agent State Schema
# ---------------------------------------------------------------------------

class AgentState(TypedDict):
    """
    Shared mutable state passed between every node in the LangGraph.

    Fields
    ------
    query              : Original research question from the user.
    target_urls        : List of URLs identified by the manager node.
    retrieved_context  : Concatenated RAG context from the scraper node.
    validation_status  : 'PASS' or 'FAIL' — set by the validator node.
    validation_feedback: Explanation produced by the validator node.
    iteration_count    : Number of completed scrape-validate cycles.
    final_report       : Fully synthesised research report (set last).
    """
    query: str
    target_urls: list[str]
    retrieved_context: str
    validation_status: str
    validation_feedback: str
    iteration_count: int
    final_report: str


# ---------------------------------------------------------------------------
# Node 1 — Manager
# ---------------------------------------------------------------------------

def manager_node(state: AgentState) -> dict:
    """
    Analyse the research query and identify exactly 2 high-quality source URLs.

    The manager acts as a research director: given the user's question, it
    selects authoritative web pages (Wikipedia, academic sites, reputable news)
    that are most likely to contain accurate, relevant information.

    Args:
        state (AgentState): Current graph state.

    Returns:
        dict: Updated state keys — ``target_urls`` and ``iteration_count``.
    """
    print(f"[Manager] Analysing query: {state['query']}")

    prompt = f"""You are a Senior Research Director. A user has submitted the following research query:

\"{state['query']}\"

Your task: Identify exactly 2 highly authoritative and relevant URLs that are most likely to contain 
accurate, comprehensive information to answer this query. Prefer Wikipedia, official documentation, 
academic sources, or well-known reputable publishers.

Return ONLY a Python-style list of exactly 2 URL strings, nothing else. Example format:
["https://example.com/page1", "https://example.com/page2"]"""

    response = _LLM.invoke(prompt)
    raw = response.content.strip()

    # Robustly extract URLs from the LLM response
    urls = re.findall(r'https?://[^\s\"\]\)]+', raw)
    target_urls = urls[:2] if len(urls) >= 2 else urls

    print(f"[Manager] Identified URLs: {target_urls}")
    return {
        "target_urls": target_urls,
        "iteration_count": 0,
    }


# ---------------------------------------------------------------------------
# Node 2 — Scraper
# ---------------------------------------------------------------------------

def scraper_node(state: AgentState) -> dict:
    """
    Scrape each target URL, store chunks in ChromaDB, and retrieve top context.

    Iterates over ``target_urls``, invoking the ``scrape_webpage`` LangChain
    tool for each. Scraped text is chunked and embedded into the vector store
    via ``rag_engine.process_and_store_text``. Finally, a similarity search
    against the original query populates ``retrieved_context``.

    Args:
        state (AgentState): Current graph state.

    Returns:
        dict: Updated state keys — ``retrieved_context``, ``iteration_count``.
    """
    iteration = state["iteration_count"] + 1
    print(f"[Scraper] Starting scrape iteration {iteration}...")

    all_text_parts = []
    for url in state["target_urls"]:
        print(f"[Scraper] Fetching: {url}")
        result = scrape_webpage.invoke({"url": url})
        if result and not result.startswith("ERROR:"):
            all_text_parts.append(result)
            rag_engine.process_and_store_text(result, iteration)
        else:
            print(f"[Scraper] Skipping URL due to error: {result[:80]}")

    # Retrieve semantically relevant context
    context = rag_engine.retrieve_context(state["query"], k=5)
    print(f"[Scraper] Retrieved {len(context)} chars of context.")

    return {
        "retrieved_context": context,
        "iteration_count": iteration,
    }


# ---------------------------------------------------------------------------
# Node 3 — Validator
# ---------------------------------------------------------------------------

def validator_node(state: AgentState) -> dict:
    """
    Critically evaluate whether the retrieved context sufficiently answers the query.

    If the context is judged insufficient, returns STATUS: FAIL and specific
    feedback so the scraper can attempt a better retrieval. To prevent infinite
    loops, the iteration limit (``_MAX_ITERATIONS``) forces a PASS regardless
    of context quality.

    Args:
        state (AgentState): Current graph state.

    Returns:
        dict: Updated state keys — ``validation_status``, ``validation_feedback``.
    """
    print(f"[Validator] Validating context (iteration {state['iteration_count']})...")

    # Hard recursion guard
    if state["iteration_count"] >= _MAX_ITERATIONS:
        msg = (f"Iteration limit ({_MAX_ITERATIONS}) reached. "
               f"Forcing PASS to proceed with available context.")
        print(f"[Validator] {msg}")
        return {"validation_status": "PASS", "validation_feedback": msg}

    prompt = f"""You are a rigorous Quality Assurance Agent for a research pipeline.

Original Research Query:
\"{state['query']}\"

Retrieved Context (from vector store):
---
{state['retrieved_context']}
---

Task: Critically evaluate if the retrieved context contains sufficient, relevant, and accurate 
information to thoroughly answer the research query.

Respond with EXACTLY one of the following two formats:
STATUS: PASS
REASON: <brief explanation of why the context is sufficient>

OR

STATUS: FAIL
REASON: <specific explanation of what information is missing or inadequate>

Do not include any other text."""

    response = _LLM.invoke(prompt)
    raw = response.content.strip()

    status = "FAIL"  # safe default
    if "STATUS: PASS" in raw.upper():
        status = "PASS"
    elif "STATUS: FAIL" in raw.upper():
        status = "FAIL"

    feedback = raw
    print(f"[Validator] Result: {status}")
    return {"validation_status": status, "validation_feedback": feedback}


# ---------------------------------------------------------------------------
# Node 4 — Synthesis
# ---------------------------------------------------------------------------

def synthesis_node(state: AgentState) -> dict:
    """
    Generate a comprehensive, grounded final research report.

    Uses only the retrieved context stored in state — does not rely on
    the LLM's parametric knowledge. All claims in the report must be
    directly traceable to the provided context.

    Args:
        state (AgentState): Current graph state.

    Returns:
        dict: Updated state key — ``final_report``.
    """
    print("[Synthesis] Generating final report...")

    prompt = f"""You are an expert Research Analyst and Technical Writer.

Research Query: \"{state['query']}\"

Verified Source Context:
---
{state['retrieved_context']}
---

Validator Feedback: {state['validation_feedback']}

Task: Write a comprehensive, well-structured research report that directly answers the query.

Strict Requirements:
- Ground every claim STRICTLY in the provided context above — do not use external knowledge.
- Structure the report with clear Markdown sections: ## Overview, ## Key Findings, ## Conclusion.
- Be analytical and insightful, not merely descriptive.
- Minimum length: 300 words.
- End with a ## Sources section listing the scraped URLs: {state['target_urls']}"""

    response = _LLM.invoke(prompt)
    report = response.content.strip()
    print(f"[Synthesis] Report generated ({len(report)} chars).")
    return {"final_report": report}


# ---------------------------------------------------------------------------
# Conditional Edge Router
# ---------------------------------------------------------------------------

def route_after_validation(state: AgentState) -> str:
    """
    LangGraph conditional edge: route based on validator verdict.

    Returns:
        'scraper_node' if validation failed (loop back for better context).
        'synthesis_node' if validation passed (proceed to report generation).
    """
    if state.get("validation_status") == "PASS":
        print("[Router] Validation PASSED — routing to Synthesis.")
        return "synthesis_node"
    print("[Router] Validation FAILED — routing back to Scraper.")
    return "scraper_node"


# ---------------------------------------------------------------------------
# Graph Compilation
# ---------------------------------------------------------------------------

def build_graph():
    """
    Assemble and compile the stateful LangGraph agent pipeline.

    Graph topology:
        START -> manager_node -> scraper_node -> validator_node
                                     ^                |
                                     |--- FAIL -------|
                                                      |
                                         PASS -> synthesis_node -> END

    Returns:
        CompiledGraph: A compiled, invocable LangGraph application.
    """
    graph = StateGraph(AgentState)

    # Register nodes
    graph.add_node("manager_node", manager_node)
    graph.add_node("scraper_node", scraper_node)
    graph.add_node("validator_node", validator_node)
    graph.add_node("synthesis_node", synthesis_node)

    # Define edges
    graph.set_entry_point("manager_node")
    graph.add_edge("manager_node", "scraper_node")
    graph.add_edge("scraper_node", "validator_node")

    # Conditional routing from validator
    graph.add_conditional_edges(
        "validator_node",
        route_after_validation,
        {
            "scraper_node": "scraper_node",
            "synthesis_node": "synthesis_node",
        },
    )

    graph.add_edge("synthesis_node", END)

    return graph.compile()


# Compile graph at module load time for efficient reuse across API requests
research_app = build_graph()
