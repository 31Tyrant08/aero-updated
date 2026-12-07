# AERO

**A**daptive **E**vidence **R**etrieval and **O**ptimization Framework for RAG.

AERO is an experimental RAG evaluation and context-selection research codebase built on `sentence-transformers`, `faiss-cpu`, and OpenAI-compatible LLM inference (verified locally via Ollama `qwen3:4b-instruct-2507-q4_K_M`). It isolates **Retrieval Gap**, **Search Gap**, and **Objective Gap** in multi-hop QA (HotpotQA).

## Project Structure

```text
AERO project/
├── data/                         # Local sample documents
├── docs/
│   ├── aeos_formulation.md       # Mathematical formulations (AEOS, Beam, Swap, Sentence, Coverage)
│   ├── PROJECT_AUDIT.md          # Phase 1 repository & baseline audit
│   ├── IMPLEMENTATION_PLAN.md    # Phase 2 experimental plan
│   └── FINAL_RESEARCH_AUDIT.md   # Step 5 research audit, reconciled tables, claims & limitations
├── experiments/
│   ├── aeos_synthetic_benchmark.py
│   ├── compare_selection.py
│   └── evaluation/               # HotpotQA benchmarks, metrics, stats, error analysis, saved outputs
├── src/
│   ├── config.py                 # Environment-based configuration
│   ├── document_loader.py        # Reads .txt files
│   ├── chunking.py               # Overlapping word-window chunking (default 80w / 20w overlap)
│   ├── embeddings.py             # sentence-transformers wrapper (all-MiniLM-L6-v2)
│   ├── vector_store.py           # FAISS IndexFlatIP + stored embedding reuse
│   ├── aeos.py                   # STANDARD_RAG, BUDGET_MATCHED, GREEDY_AEOS (AERO_AEOS)
│   ├── exact_optimizer.py        # Exponential 2^K EXACT_AEOS reference optimizer
│   ├── search_optimizers.py      # Polynomial BEAM_AEOS and SWAP_AEOS optimizers
│   ├── sentence_aeos.py          # Provenance-preserving SENTENCE_AEOS selector
│   ├── coverage_aeos.py          # Source-coverage experimental COVERAGE_AEOS selector
│   ├── evaluation_dataset.py     # JSON dataset loader preserving HotpotQA metadata
│   ├── llm.py                    # Extractive fallback and OpenAI-compatible answer generation
│   ├── rag_pipeline.py           # Shared-pool pipeline supporting STANDARD_RAG / BUDGET_MATCHED / GREEDY_AEOS / EXACT_AEOS
│   └── main.py                   # Interactive CLI entry point
├── tests/                        # 51 automated unit tests across 12 test modules
├── requirements.txt
└── README.md
```

## Setup

From the project root:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

First run caches `all-MiniLM-L6-v2`. Note that paired statistical tests in `experiments/evaluation/statistical_analysis.py` also use `scipy` and `numpy` (installed in `.venv`).

## Interactive CLI Usage

```powershell
.\.venv\Scripts\python.exe src\main.py --mode STANDARD_RAG --question "What does AERO retrieve?" --top-k 2
.\.venv\Scripts\python.exe src\main.py --mode AERO_AEOS --question "What does AERO retrieve?" --top-k 5
```

`src/main.py` exposes `STANDARD_RAG` and `AERO_AEOS` (iterative marginal-gain Greedy AEOS configured via `AERO_AEOS_MAX_WORDS=120` and `AERO_AEOS_REDUNDANCY_WEIGHT=0.25`). Full 4-method and 8-method research comparisons—including `BUDGET_MATCHED`, `EXACT_AEOS`, `BEAM_AEOS`, `SWAP_AEOS`, `SENTENCE_AEOS`, and `COVERAGE_AEOS`—are run via `experiments/evaluation/`.

## Running with Local Ollama (Qwen3)

```powershell
$env:AERO_LLM_PROVIDER = "openai"
$env:AERO_LLM_BASE_URL = "http://localhost:11434/v1"
$env:OPENAI_API_KEY = "ollama"
$env:AERO_LLM_MODEL = "qwen3:4b-instruct-2507-q4_K_M"
```

## Automated Tests & Research Documentation

Run all 51 unit tests:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

For full mathematical formulations, benchmark protocols, statistical tests, and audited findings, see:
- [docs/aeos_formulation.md](docs/aeos_formulation.md)
- [experiments/evaluation/README.md](experiments/evaluation/README.md)
- [docs/FINAL_RESEARCH_AUDIT.md](docs/FINAL_RESEARCH_AUDIT.md)
