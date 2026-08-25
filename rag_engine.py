"""
rag_engine.py - Retrieval-Augmented Generation Engine
Autonomous Multi-Agent Research Engine

Manages the ChromaDB vector store lifecycle:
  - Initializes embedding model and Chroma client
  - Chunks and stores scraped text
  - Retrieves semantically relevant context for queries
"""

import os
from dotenv import load_dotenv
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document

load_dotenv()

# ---------------------------------------------------------------------------
# Global singletons — initialised once, reused across all agent iterations
# ---------------------------------------------------------------------------

_EMBEDDING_MODEL = OpenAIEmbeddings(
    model="text-embedding-3-small",
    openai_api_key=os.getenv("OPENAI_API_KEY"),
)

_CHROMA_COLLECTION_NAME = "research_engine"

# Use ephemeral in-memory store; swap to `persist_directory="./chroma_db"`
# for full persistence across server restarts.
_VECTOR_STORE: Chroma = Chroma(
    collection_name=_CHROMA_COLLECTION_NAME,
    embedding_function=_EMBEDDING_MODEL,
)

_TEXT_SPLITTER = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=50,
    length_function=len,
    add_start_index=True,
)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def process_and_store_text(text: str, iteration: int) -> int:
    """
    Chunk the supplied raw text and upsert chunks into the Chroma vector store.

    Each chunk is stored with metadata recording which scraping iteration
    it originated from, enabling provenance tracking in retrieved results.

    Args:
        text      (str): Raw text scraped from a webpage.
        iteration (int): The current agent iteration number (used as metadata).

    Returns:
        int: Number of document chunks successfully stored.

    Raises:
        Does not raise; failures are printed and 0 is returned.
    """
    if not text or text.startswith("ERROR:"):
        print(f"[RAG] Skipping storage: received invalid or error text.")
        return 0

    try:
        docs = _TEXT_SPLITTER.create_documents(
            texts=[text],
            metadatas=[{"iteration": iteration, "source": "web_scrape"}],
        )
        _VECTOR_STORE.add_documents(docs)
        print(f"[RAG] Stored {len(docs)} chunks from iteration {iteration}.")
        return len(docs)
    except Exception as e:
        print(f"[RAG] ERROR during storage: {e}")
        return 0


def retrieve_context(query: str, k: int = 3) -> str:
    """
    Perform a semantic similarity search over stored chunks.

    Retrieves the top-k most relevant text chunks for the given query
    and concatenates them into a single context string.

    Args:
        query (str): The research question or sub-query to retrieve context for.
        k     (int): Number of top chunks to retrieve. Defaults to 3.

    Returns:
        str: Concatenated string of retrieved chunk texts, separated by
             double newlines. Returns a fallback message if nothing is found.
    """
    try:
        results: list[Document] = _VECTOR_STORE.similarity_search(query, k=k)
        if not results:
            return "No relevant context found in the vector store."

        context_parts = [doc.page_content for doc in results]
        return "\n\n".join(context_parts)
    except Exception as e:
        return f"ERROR during context retrieval: {e}"
