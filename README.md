# Beauty AI — Personalized Skincare & Product Advisor

University Agentic AI project that answers skincare questions with a multi-agent LangGraph pipeline: classify intent, retrieve grounded product knowledge, then critique for ingredient conflicts and skin-type risk.

---

## Project Description

**Beauty AI** is a chat-first Streamlit advisor for product recommendations, ingredient analysis, and general skincare FAQs. Answers are grounded in a local PDF knowledge base (ChromaDB + HuggingFace embeddings) and refined by a safety critic that flags risky active combinations (e.g. Retinol + AHA/BHA).

It is an **educational demo**, not medical advice. Users with clinical skin conditions should consult a dermatologist.

---

## Features

- **Multi-agent LangGraph workflow** — Router → RAG Expert → Safety Critic
- **Intent classification** into Product Recommendation, Ingredient Analysis, or General Skincare FAQ
- **RAG-grounded answers** with source document citations from product PDFs
- **Safety reflection** for ingredient conflicts, skin-type risks, SPF / patch-test caveats
- **Skin-type context** (normal, dry, oily, combination, sensitive, acne-prone, mature)
- **Chat UI** with example prompts, conversation history, and optional agent-trace expanders
- **Sample knowledge base** — 22 generated skincare product / FAQ PDFs
- **Dual LLM providers** — Groq (fast routing) + OpenRouter (expert & critic)

---

## Architecture Diagram

```
┌─────────────────────────────────────────────────────────────────────────┐
│                         Streamlit UI (app.py)                            │
│         User query + skin type → run_beauty_pipeline()                   │
└───────────────────────────────┬─────────────────────────────────────────┘
                                │
                                ▼
┌─────────────────────────────────────────────────────────────────────────┐
│                    LangGraph StateGraph (agents/)                        │
│                                                                          │
│   START                                                                  │
│     │                                                                    │
│     ▼                                                                    │
│  ┌──────────────────────────────────────┐                                │
│  │ 1. Intent & Category Router          │  Llama 3.1 8B Instant (Groq)  │
│  │    Pattern: Router / Classification  │  → category + reasoning JSON  │
│  └──────────────────┬───────────────────┘                                │
│                     │ conditional edge (all → rag_expert)                │
│                     ▼                                                    │
│  ┌──────────────────────────────────────┐                                │
│  │ 2. RAG & Expert Advisor              │  GPT-4o-mini / Claude (OR)    │
│  │    Pattern: ReAct / Tool-Use         │                                │
│  │    Tool: query_skincare_knowledge_base│                               │
│  └──────────────────┬───────────────────┘                                │
│                     │ shared AgentState (query, category, rag_response…) │
│                     ▼                                                    │
│  ┌──────────────────────────────────────┐                                │
│  │ 3. Safety & Conflict Critic          │  Same OpenRouter model         │
│  │    Pattern: Reflection / Self-Critique│ → refined_answer + risk      │
│  └──────────────────┬───────────────────┘                                │
│                     ▼                                                    │
│                   END → final_answer + agent_trace                       │
└─────────────────────────────────────────────────────────────────────────┘
                                │
                                ▼
              ┌─────────────────────────────────┐
              │  ChromaDB (./chroma_db)          │
              │  collection: beauty_skincare_kb  │
              │  embeddings: all-MiniLM-L6-v2    │
              └─────────────────────────────────┘
```

**Pipeline topology:**

```
START → router → (conditional) → rag_expert → safety_critic → END
```

---

## Tech Stack

| Layer | Technology |
|-------|------------|
| UI | Streamlit |
| Orchestration | LangChain, LangGraph |
| Router LLM | Groq — `llama-3.1-8b-instant` |
| Expert & Critic LLM | OpenRouter — `openai/gpt-4o-mini` (default); Claude 3.5 Sonnet selectable in code |
| Vector store | ChromaDB (local persistence) |
| Embeddings | HuggingFace `sentence-transformers/all-MiniLM-L6-v2` |
| Document load | PyPDF / LangChain `DirectoryLoader` |
| Chunking | `RecursiveCharacterTextSplitter` (800 / 150 overlap) |
| Sample PDF gen | ReportLab |

---

## Agentic AI Design Patterns

| Agent | Pattern | What it does |
|-------|---------|--------------|
| **Intent & Category Router** | **Router / Classification** | Maps the query to one of three intents via structured JSON — no brittle keyword rules |
| **RAG & Expert Advisor** | **ReAct / Tool-Use** | Calls `query_skincare_knowledge_base` (ChromaDB), observes chunks, then synthesises a grounded answer. Default is a single retrieve→reason→answer cycle; optional full multi-turn ReAct via `use_full_react` |
| **Safety & Conflict Critic** | **Reflection / Self-Critique** | Second LLM pass reviews the draft for conflicts and skin-type risk, then emits the user-facing `refined_answer` |

Traces (`agent_trace`) record pattern, model, thought, tools used, and risk level for viva-friendly observability in the UI.

---

## Agent-to-Agent Communication

Agents do **not** call each other with messages directly. They collaborate through a shared **LangGraph `AgentState`**:

| Field | Written by | Read by |
|-------|------------|---------|
| `query`, `skin_type` | UI / pipeline entry | All agents |
| `category` | Router | Expert, Critic |
| `rag_response` | Expert | Critic |
| `safety_critique`, `final_answer` | Critic | UI |
| `agent_trace` | All (append-only) | UI |
| `error` | Soft-fail handlers | Downstream / UI |

Flow:

1. **Router** classifies intent → writes `category`
2. **Conditional edge** routes every valid category to `rag_expert` (extensible hook for future category-specific branches)
3. **Expert** retrieves KB context → writes `rag_response`
4. **Critic** reads draft + category + skin type → writes `final_answer`

This is sequential **state-passing A2A**, not peer-to-peer chat between agents.

---

## Model Selection Strategy

| Role | Provider | Model | Why |
|------|----------|-------|-----|
| Router | Groq | Llama 3.1 8B Instant | Low latency / cost for classification; temperature `0.0` |
| Expert | OpenRouter | GPT-4o-mini (default) | Balanced quality and speed for grounded synthesis |
| Critic | OpenRouter | Same as Expert | Consistency; lower temperature (`0.1`) for safer critique |
| Embeddings | Local HF | all-MiniLM-L6-v2 | Free, offline, good enough for short product chunks |

**Rationale:** route with a cheap fast model; reserve stronger OpenRouter models for reasoning and safety. Claude 3.5 Sonnet remains available via OpenRouter model IDs when higher accuracy is preferred (slower). Timeouts and soft-fail paths keep the UI responsive if a provider errors.

---

## RAG Pipeline

1. **Ingest** (`ingest.py`)
   - Load PDFs from `./data` via `DirectoryLoader` + `PyPDFLoader`
   - Chunk with `RecursiveCharacterTextSplitter` (`chunk_size=800`, `overlap=150`)
   - Enrich metadata (`doc_name`, `chunk_id`, page)
   - Embed with `all-MiniLM-L6-v2` (normalized, CPU)
   - Persist to `./chroma_db` collection `beauty_skincare_kb`

2. **Retrieve** (at query time)
   - Tool `query_skincare_knowledge_base` → top-**k=3** similarity search
   - Formatted chunks include source filename and page

3. **Generate**
   - Expert LLM answers from tool observation + intent-specific system prompt
   - Critic refines for conflicts before the user sees the answer

```bash
python ingest.py --reset          # rebuild vector store
python ingest.py --data_dir ./data --persist_dir ./chroma_db
```

---

## Knowledge Base / Dataset

| Item | Detail |
|------|--------|
| Location | `./data/*.pdf` |
| Count | **22** sample documents (via `generate_sample_data.py`) |
| Content | Product sheets (CeraVe, La Roche-Posay, The Ordinary, Paula’s Choice, SkinCeuticals, …), ingredient guides, routines, SPF, pregnancy-safe notes, patch-test protocol |
| Vector store | `./chroma_db` (created by ingest; gitignored) |

Regenerate samples anytime:

```bash
python generate_sample_data.py
python ingest.py --reset
```

You can also drop your own PDFs into `./data` and re-run ingest.

---

## Installation & Setup

```bash
# 1. Create and activate a virtual environment
python -m venv .venv

# Windows PowerShell
.\.venv\Scripts\Activate.ps1

# macOS / Linux
source .venv/bin/activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Configure secrets
# Copy the example and fill in keys
copy .streamlit\secrets.toml.example .streamlit\secrets.toml   # Windows
# cp .streamlit/secrets.toml.example .streamlit/secrets.toml   # macOS/Linux

# 4. Generate sample knowledge-base PDFs (or add your own to ./data)
python generate_sample_data.py

# 5. Build the vector store
python ingest.py --reset
```

---

## Environment Variables

Set in `.streamlit/secrets.toml` (preferred for Streamlit) or as environment variables / `.env`:

| Variable | Required | Source |
|----------|----------|--------|
| `GROQ_API_KEY` | Yes | [console.groq.com](https://console.groq.com) |
| `OPENROUTER_API_KEY` | Yes | [openrouter.ai/keys](https://openrouter.ai/keys) |

Example (`.streamlit/secrets.toml`):

```toml
GROQ_API_KEY = "gsk_..."
OPENROUTER_API_KEY = "sk-or-..."
```

`secrets.toml` is gitignored — never commit real keys.

---

## Running the Project

```bash
# Ensure venv is active, secrets are set, and chroma_db exists
streamlit run app.py
```

Optional CLI smoke test for the agent graph:

```bash
python -m agents
```

The app opens in the browser (default `http://localhost:8501`). Pick a skin type in the sidebar, then ask a question or use a suggestion chip.

## Live Streamlit Demo Link

🔗 **Live Streamlit App:** [https://beauty-ai-skincare.streamlit.app](https://beauty-ai-skincare.streamlit.app) *(Deploy to Streamlit Community Cloud and update this link)*

---

## Streamlit Deployment

### Streamlit Community Cloud

1. Push the repo to GitHub (without secrets or `chroma_db/` if regenerating at build time).
2. Create a new app at [share.streamlit.io](https://share.streamlit.io) pointing at `app.py`.
3. Under **App settings → Secrets**, add:

```toml
GROQ_API_KEY = "gsk_..."
OPENROUTER_API_KEY = "sk-or-..."
```

4. Ensure `data/` PDFs are in the repo (or add a setup step / script to generate + ingest on first run). For Cloud, you typically need to run ingestion in a bootstrap script or commit a pre-built store if cold-start time is an issue.
5. Theme is already set in `.streamlit/config.toml`.

### Local / Docker-style host

Any host that can run `pip install -r requirements.txt` and `streamlit run app.py` works; mount or bake `chroma_db` and secrets the same way.

---

## Project Structure

```
beauti product/
├── app.py                      # Streamlit chat UI
├── agents/                     # LangGraph multi-agent package
│   ├── __init__.py             # Public API (run_beauty_pipeline, …)
│   ├── __main__.py             # CLI smoke test (`python -m agents`)
│   ├── state.py                # Shared AgentState + constants
│   ├── llms.py                 # Groq / OpenRouter factories
│   ├── helpers.py              # JSON / message helpers
│   ├── retrieval.py            # ChromaDB + retrieval tool
│   ├── router.py               # Agent 1 — Intent Router
│   ├── rag_expert.py           # Agent 2 — RAG Expert
│   ├── safety_critic.py        # Agent 3 — Safety Critic
│   └── graph.py                # StateGraph wiring
├── ingest.py                   # PDF → chunk → embed → ChromaDB
├── generate_sample_data.py     # Creates 22 demo product / FAQ PDFs
├── requirements.txt
├── README.md
├── .gitignore
├── data/                       # Knowledge-base PDFs
│   └── *.pdf
├── chroma_db/                  # Local vector store (generated; gitignored)
└── .streamlit/
    ├── config.toml             # Theme & server settings
    ├── secrets.toml.example    # API key template
    └── secrets.toml            # Your keys (gitignored)
```

---

## Sample Queries

- “Can I use retinol with salicylic acid on oily skin?”
- “Recommend a gentle routine for sensitive, dry skin.”
- “What does niacinamide do, and can I pair it with vitamin C?”
- “Is benzoyl peroxide safe with retinol in the same week?”
- “Suggest an acne-prone morning routine with SPF.”

---

## Limitations

- **Not medical advice** — educational / demo only; no diagnosis or prescription guidance
- **Knowledge capped by PDFs** — answers depend on the 22 (or custom) documents ingested
- **Synthetic sample docs** — generated sheets approximate real products; not official brand literature
- **Top-k=3 retrieval** — may miss relevant chunks for multi-part questions
- **API dependency** — requires live Groq + OpenRouter keys; rate limits / latency apply
- **First embedding load** — HuggingFace model download/cache can be slow on first ingest/run
- **Conditional routing** — all categories currently go to the same RAG expert (hook exists for specialization)
- **English-centric** prompts and corpus

---

## Future Improvements

- Category-specific expert prompts or parallel specialist agents
- Hybrid search (BM25 + dense) and larger / re-ranked retrieval
- User-upload PDF ingestion from the Streamlit UI
- Persistent chat memory and routine planner across sessions
- Explicit citation cards linking answer spans to source pages
- Evaluation harness (faithfulness, conflict-detection accuracy)
- Offline / open-weight expert path for classrooms without paid APIs
- Multilingual support and region-specific product catalogs

---

## Contributors

| Name | Role |
|------|------|
| **Kavi35** | Project author — agents, RAG pipeline, Streamlit app |

*Built as a university Agentic AI assignment demonstrating Router, ReAct/Tool-Use, and Reflection patterns with LangGraph.*

---

## Disclaimer

Educational demo only — **not medical advice**. Patch-test new products and consult a dermatologist for clinical concerns.


<!-- Final verification touchup -->
<!-- RAG pipeline details finalized -->
<!-- Live demo link section updated -->
# skincareAI
