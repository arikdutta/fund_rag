# Fund Management RAG System

A mini Retrieval-Augmented Generation (RAG) demo built for a fund management context. It ingests fund fact sheets and research notes into a vector database and answers analyst questions grounded in retrieved text.

---

## Tech Stack

| Layer | Tool / Library |
|---|---|
| Embeddings | `sentence-transformers` — `all-MiniLM-L6-v2` (384-dim) |
| Vector Store | `faiss-cpu` — `IndexFlatIP` with cosine similarity (L2-normalized) |
| LLM Synthesis | Anthropic `claude-sonnet-4-6` via `anthropic` SDK |
| Env Config | `python-dotenv` — loads `ANTHROPIC_API_KEY` from `.env` |
| Numerics | `numpy` |
| Language | Python 3.10+ |

---

## Project Structure

```
fund_rag/
├── fund_rag.py       # RAG pipeline: chunking, vector store, answer synthesis
├── sample_data.py    # Synthetic fund corpus (FCNTX, FBGRX, FLPSX, FXAIX)
├── requirements.txt
├── .env              # ANTHROPIC_API_KEY (not committed)
└── README.md
```

---

## Setup

```bash
pip install -r requirements.txt
```

Add your Anthropic API key to `.env`:

```
ANTHROPIC_API_KEY=sk-ant-...
```

---

## Usage

```bash
python fund_rag.py                # runs the 3-question demo
python fund_rag.py --interactive  # ask your own questions
```

If `ANTHROPIC_API_KEY` is not set, the system falls back to an extractive answer (top retrieved passages) so the demo always runs.

---

## Demo Output

```
Loading embedding model 'all-MiniLM-L6-v2'...
Indexed 7 chunks (dim=384).

==============================================================================
Q: What is the expense ratio and strategy of the Contrafund?
------------------------------------------------------------------------------
Retrieved sources:
  [1] FCNTX  | fact_sheet   | sim=0.572
  [2] FCNTX  | commentary   | sim=0.558
  [3] FBGRX  | fact_sheet   | sim=0.411

Based on the available sources, the Contrafund (FCNTX) has a net expense ratio
of 0.39% [Source 1].

Regarding its strategy, the fund:
- Seeks capital appreciation by investing in companies whose value the manager
  believes is not fully recognized by the market [Source 1]
- Focuses on large-cap growth with a concentrated portfolio heavily weighted
  toward mega-cap technology and communication services names [Source 1]
- Favors companies with durable competitive advantages and strong
  free-cash-flow generation [Source 2]
- Has recently trimmed exposure to richly valued software while adding
  selectively to AI-enablement and semiconductor supply-chain leaders [Source 2]

==============================================================================
Q: Which funds have exposure to technology and AI?
------------------------------------------------------------------------------
Retrieved sources:
  [1] FBGRX  | risk_note    | sim=0.476
  [2] FCNTX  | fact_sheet   | sim=0.476
  [3] FCNTX  | commentary   | sim=0.390

Both funds have exposure to technology and AI:
- FBGRX holds AI-related positions flagged as thematic concentration risk
  if capital-expenditure cycles slow [Source 1]
- FCNTX holds semiconductor, cloud, and consumer internet companies [Source 2]
  and has added AI-enablement and semiconductor supply-chain leaders [Source 3]

==============================================================================
Q: What are the risks highlighted for the growth fund?   (filtered to fund=FBGRX)
------------------------------------------------------------------------------
Retrieved sources:
  [1] FBGRX  | risk_note    | sim=0.667
  [2] FBGRX  | fact_sheet   | sim=0.526

Risks for Fidelity Blue Chip Growth Fund (FBGRX):
1. Technology Concentration — increases sensitivity to interest-rate moves
   and valuation compression [Source 1]
2. Growth Style Risk — can underperform value during market rotations [Source 1]
3. AI Thematic Concentration — risk if capital-expenditure cycles slow [Source 1]
4. Currency Risk — exposure to foreign currency fluctuations [Source 1]
5. Single-Stock Volatility — concentration in individual positions [Source 1]
```

---

## How It Works

1. **Chunking** — documents are split into ~60-word paragraph chunks, each tagged with `fund`, `doc_type`, and `as_of` metadata.
2. **Indexing** — chunks are embedded with `all-MiniLM-L6-v2` and stored in a FAISS flat inner-product index (cosine similarity via L2 normalization).
3. **Retrieval** — the query is embedded and the top-k most similar chunks are fetched; an optional `fund` filter restricts results to a single ticker.
4. **Synthesis** — retrieved chunks are assembled into a prompt and sent to Claude, which answers citing `[Source N]` labels. Falls back to extractive output if no API key is present.
