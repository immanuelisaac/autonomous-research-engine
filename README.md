# 🤖 Autonomous Multi-Agent Research Engine

**Author:** Emmanuel | **Student ID:** 24WU0104008  
**Institution:** Woxsen University | **Program:** B.Tech Data Science — Semester 5

---

A production-ready, LangGraph-orchestrated multi-agent pipeline that autonomously researches any topic by scraping the web, vectorising content into ChromaDB, quality-gating the results, and synthesising a grounded Markdown report — all exposed via a FastAPI REST API.

## 🧠 Architecture

```
POST /research
     │
     ▼
┌─────────────┐      ┌──────────────┐      ┌───────────────┐
│  Manager    │─────▶│   Scraper    │─────▶│   Validator   │
│  Agent      │      │   Agent      │      │   Agent       │
│ (GPT-4o)   │      │ (BS4+Chroma) │      │  (GPT-4o)    │
└─────────────┘      └──────────────┘      └───────┬───────┘
                             ▲                FAIL  │  PASS
                             └────────────────────  │
                                                    ▼
                                          ┌──────────────────┐
                                          │  Synthesis Agent │
                                          │    (GPT-4o)      │
                                          └────────┬─────────┘
                                                   │
                                                   ▼
                                          📄 Markdown Report
```

## 📁 Project Structure

```
.
├── requirements.txt   # All Python dependencies
├── tools.py           # @tool-decorated web scraper (BeautifulSoup)
├── rag_engine.py      # ChromaDB vector store (store + retrieve)
├── agent_graph.py     # LangGraph state machine (4 agents + router)
├── main.py            # FastAPI server (POST /research endpoint)
└── .env               # ← YOU CREATE THIS (never committed)
```

## ⚙️ Setup

### 1. Clone the repository
```bash
git clone https://github.com/immanuelisaac/autonomous-research-engine.git
cd autonomous-research-engine
```

### 2. Create a virtual environment
```bash
python -m venv venv
# Windows:
venv\Scripts\activate
# macOS/Linux:
source venv/bin/activate
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. Configure your OpenAI API key
Create a `.env` file in the project root:
```env
OPENAI_API_KEY=sk-your-openai-api-key-here
```

### 5. Start the server
```bash
python main.py
```
Server runs at: **http://localhost:8000**

## 🚀 API Usage

### Health Check
```bash
GET http://localhost:8000/
```

### Run a Research Query
```bash
POST http://localhost:8000/research
Content-Type: application/json

{
  "query": "What are the latest advancements in quantum computing?"
}
```

### Example Response
```json
{
  "status": "success",
  "query": "What are the latest advancements in quantum computing?",
  "final_report": "## Overview\n...\n## Key Findings\n...\n## Conclusion\n...\n## Sources\n...",
  "sources": ["https://en.wikipedia.org/wiki/Quantum_computing", "https://..."],
  "iterations_completed": 1,
  "validation_status": "PASS"
}
```

### Interactive Swagger UI
Visit **http://localhost:8000/docs** for the auto-generated API documentation.

## 🔧 Technology Stack

| Component | Technology |
|-----------|------------|
| Orchestration | LangGraph (StateGraph) |
| LLM | OpenAI GPT-4o |
| Embeddings | text-embedding-3-small |
| Vector Store | ChromaDB |
| Web Scraping | Requests + BeautifulSoup4 |
| API Framework | FastAPI + Uvicorn |
| Agent Framework | LangChain |

## 🔒 Security Notes

- **Never commit your `.env` file** — it is listed in `.gitignore`
- The API key is loaded exclusively via `python-dotenv` at runtime
- A startup lifespan guard validates the key format before accepting requests

## 📄 License

MIT License — free to use, modify, and distribute.
