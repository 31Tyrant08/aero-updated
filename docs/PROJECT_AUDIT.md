# AERO Repository Audit

**Audit Date:** 2026-11-29  
**Scope:** Read-only verification of current codebase, mathematical objectives, datasets, saved outputs, tests, and proposed Phase 2 features.

---

## 1. Current Pipeline, Chunking, Embeddings, and Retrieval

| Stage | Module & Symbols | Verified Implementation Details | Observations / Limitations |
| :--- | :--- | :--- | :--- |
| **Config** | [src/config.py](file:///c:/Users/desai/OneDrive/Documents/ChatGPT/AERO%20project/src/config.py) (`Settings`) | Reads `AERO_EMBEDDING_MODEL` (`all-MiniLM-L6-v2`), `AERO_LLM_PROVIDER` (`extractive`), `AERO_LLM_MODEL` (`gpt-4o-mini`), `AERO_LLM_BASE_URL`, `OPENAI_API_KEY`, `AERO_RAG_MODE` (`STANDARD_RAG`), `AERO_AEOS_MAX_WORDS` (`120`), `AERO_AEOS_REDUNDANCY_WEIGHT` (`0.25`) via `os.getenv` at class import time. | Chunking params (`chunk_size`, `overlap`) are not in `Settings`; env vars read at import time rather than instantiation. |
| **Document Loader** | [src/document_loader.py](file:///c:/Users/desai/OneDrive/Documents/ChatGPT/AERO%20project/src/document_loader.py) (`load_text_documents`) | Non-recursive `*.txt` loader returning sorted `(filename, text)` pairs. | Ignores subdirectories (`data/hotpotqa_sample/` is ignored by `src/main.py`). Evaluation uses `example.context_paragraphs` directly. |
| **Chunking** | [src/chunking.py](file:///c:/Users/desai/OneDrive/Documents/ChatGPT/AERO%20project/src/chunking.py) (`Chunk`, `split_documents`) | Fixed whitespace-word sliding window with hardcoded defaults `chunk_size=80`, `overlap=20`. | Splits sentences mid-clause across chunk boundaries (e.g., Q45 *Alfred Balk*, Q50 *English Electric Canberra*). |
| **Embeddings** | [src/embeddings.py](file:///c:/Users/desai/OneDrive/Documents/ChatGPT/AERO%20project/src/embeddings.py) (`Embedder`) | Wraps `SentenceTransformer(model_name)` with `normalize_embeddings=True`, `float32`. `all-MiniLM-L6-v2` is cached locally. | Raises `ValueError` if passed an empty list. |
| **Vector Store** | [src/vector_store.py](file:///c:/Users/desai/OneDrive/Documents/ChatGPT/AERO%20project/src/vector_store.py) (`VectorStore`, `SearchResult`) | `faiss.IndexFlatIP` (exact cosine similarity on normalized vectors). Stores `self.embeddings` and `_chunk_to_index` with `get_embeddings()`. | Single-hop dense similarity only; no lexical/BM25 or multi-hop query expansion. |
| **Pipeline** | [src/rag_pipeline.py](file:///c:/Users/desai/OneDrive/Documents/ChatGPT/AERO%20project/src/rag_pipeline.py) (`RAGPipeline`, `PipelineResult`) | Exposes `retrieve()`, `select()`, `ask_from_retrieved()`, and `ask()`. Reuses stored embeddings via `VectorStore.get_embeddings()` and handles empty retrieval safely. | Supports `STANDARD_RAG`, `BUDGET_MATCHED`, `GREEDY_AEOS`, `EXACT_AEOS`, and legacy alias `AERO_AEOS`. |
| **LLM Integration** | [src/llm.py](file:///c:/Users/desai/OneDrive/Documents/ChatGPT/AERO%20project/src/llm.py) (`generate_answer`, `build_qa_messages`) | Supports `extractive` concatenation and `openai` (`OpenAI.chat.completions.create`, `temperature=0`, optional `base_url`). Verified locally with Ollama `qwen3:4b-instruct-2507-q4_K_M` (`http://localhost:11434/v1`). | Instantiates a new `OpenAI` client per call; no retry/backoff or token-usage logging; `OPENAI_API_KEY` for cloud OpenAI is unset. |
| **CLI** | [src/main.py](file:///c:/Users/desai/OneDrive/Documents/ChatGPT/AERO%20project/src/main.py) | CLI `--mode` choices remain restricted to `("STANDARD_RAG", "AERO_AEOS")`. | Does not expose `BUDGET_MATCHED`, `GREEDY_AEOS`, or `EXACT_AEOS`. |

---

## 2. Greedy AEOS and Exact AEOS Mathematical Objectives

Both optimizers now target the **exact same pairwise set objective** under a whitespace-word budget $B$:

$$U(S) = \sum_{i \in S} r_i - \lambda \sum_{\substack{i < j \\ i, j \in S}} \max(0, \cos(e_i, e_j)) \quad \text{subject to} \quad \sum_{i \in S} \text{cost}_i \le B,\; x_i \in \{0, 1\}$$

- **Greedy AEOS** ([src/aeos.py](file:///c:/Users/desai/OneDrive/Documents/ChatGPT/AERO%20project/src/aeos.py), `select_chunks`): Iteratively selects the budget-feasible candidate maximizing positive marginal gain:
  $$\Delta U(i \mid S) = r_i - \lambda \sum_{j \in S} \max(0, \cos(e_i, e_j)) > 0$$
  Uses deterministic retrieval-order tie-breaking (`1e-9` tolerance) and records per-chunk `ChunkDiagnostic` (`selected`, `rejected_word_budget`, `rejected_non_positive_utility`).
- **Exact AEOS** ([src/exact_optimizer.py](file:///c:/Users/desai/OneDrive/Documents/ChatGPT/AERO%20project/src/exact_optimizer.py), `optimize_exact`, `evaluate_subset`): Enumerates all $2^K$ subsets, discards subsets exceeding `max_words`, and returns the highest-$U(S)$ subset with deterministic mask-order tie-breaking (`1e-9` tolerance). Complexity: $O(2^K \cdot K^2)$.
- **Doc Discrepancy:** [docs/aeos_formulation.md](file:///c:/Users/desai/OneDrive/Documents/ChatGPT/AERO%20project/docs/aeos_formulation.md) (lines 62–72) still describes the obsolete pre-repair single-pass `max`-redundancy heuristic instead of the repaired iterative total-pairwise marginal-gain algorithm.

---

## 3. Existing Four Selection Methods and Evaluation Metrics

In [experiments/evaluation/run_evaluation.py](file:///c:/Users/desai/OneDrive/Documents/ChatGPT/AERO%20project/experiments/evaluation/run_evaluation.py), `evaluate_example_modes` calls `pipeline.retrieve(example.question, top_k)` once per question and evaluates four modes over the identical Top-$K$ pool:
1. `STANDARD_RAG`: Selects all Top-$K$ retrieved chunks (`standard_rag_selection`).
2. `BUDGET_MATCHED`: Selects retrieved chunks in rank order, stopping at `max_words` (`budget_matched_selection`).
3. `GREEDY_AEOS`: Marginal-gain greedy optimizer (`select_chunks`).
4. `EXACT_AEOS`: Exact $2^K$ optimizer (`optimize_exact`).

Metrics in [experiments/evaluation/metrics.py](file:///c:/Users/desai/OneDrive/Documents/ChatGPT/AERO%20project/experiments/evaluation/metrics.py) and `run_evaluation.py`:
- **Answer QA:** `compute_exact_match`, `compute_token_f1` (SQuAD/HotpotQA-style normalization).
- **Evidence Quality:** `compute_evidence_metrics` — deduplicated sentence-level Precision, Recall, and F1 using abbreviation-aware `split_sentences` and normalized exact `title_matches` (with 50-char `qXX_*.txt` support).
- **Efficiency & Timing:** `input_word_count`, `selected_word_count`, `reduction_percentage`, `selection_latency_seconds`, `generation_latency_seconds`, `latency_seconds`.
- **Objective Diagnostics** ([experiments/evaluation/lambda_sensitivity.py](file:///c:/Users/desai/OneDrive/Documents/ChatGPT/AERO%20project/experiments/evaluation/lambda_sensitivity.py)): `utility` ($U(S)$), `selected_set_differs`, and `utility_gap`.

---

## 4. HotpotQA Dataset, Gold Annotations, and Saved Experiment Results

- **Raw Corpus:** `experiments/evaluation/hotpot_dev_distractor_v1.json` (7,405 examples, ~61 MB).
- **Sampled Benchmark:** [hotpotqa_sample_50.json](file:///c:/Users/desai/OneDrive/Documents/ChatGPT/AERO%20project/experiments/evaluation/hotpotqa_sample_50.json) — first 50 examples (`36 bridge`, `14 comparison`, **`50/50 level="hard"`**; 492 context paragraphs; 122 gold `supporting_facts` with `title`, `sent_idx`, `text`). Not stratified across difficulty levels (`easy`/`medium`/`hard`).
- **Saved Results (`experiments/evaluation/`):**

| Result File | Scope & Config | Key Verified Findings |
| :--- | :--- | :--- |
| [results.json](file:///c:/Users/desai/OneDrive/Documents/ChatGPT/AERO%20project/experiments/evaluation/results.json) | 10 synth Qs (`aero_sample_evaluation.json`), `top_k=3`, `extractive`, old schema | `STANDARD_RAG` `137.0w` vs. `AERO_AEOS` `75.4w` (`45.0%` red.). |
| [hotpotqa_results_50.json](file:///c:/Users/desai/OneDrive/Documents/ChatGPT/AERO%20project/experiments/evaluation/hotpotqa_results_50.json) | 50 Qs, `top_k=3`, `B=120`, `extractive`, pre-bugfix metrics | Legacy baseline (`AERO_AEOS` EvF1 `0.351` vs `STANDARD_RAG` `0.273`; EM `0.000`). |
| [hotpotqa_results_50_corrected.json](file:///c:/Users/desai/OneDrive/Documents/ChatGPT/AERO%20project/experiments/evaluation/hotpotqa_results_50_corrected.json) | 50 Qs, `top_k=3`, `B=120`, `extractive`, post-bugfix metrics + embedding reuse | `STANDARD_RAG` EvP/R/F1 `0.204 / 0.666 / 0.305` (`0.0105s`); `AERO_AEOS` `0.307 / 0.548 / 0.383` (`42.4%` red., `0.0102s`). |
| [hotpotqa_pilot_10_qwen3.json](file:///c:/Users/desai/OneDrive/Documents/ChatGPT/AERO%20project/experiments/evaluation/hotpotqa_pilot_10_qwen3.json) | 10 Qs, `top_k=5`, `B=160`, `λ=0.25`, `qwen3:4b-instruct-2507-q4_K_M`, 4 modes | `STANDARD_RAG` EM `0.400`/F1 `0.511`; all 3 budgeted modes EM `0.200`/F1 `0.200` (`45%–55%` red.). |
| [hotpotqa_pilot_10_qwen3_b240.json](file:///c:/Users/desai/OneDrive/Documents/ChatGPT/AERO%20project/experiments/evaluation/hotpotqa_pilot_10_qwen3_b240.json) | 10 Qs, `top_k=5`, `B=240`, `λ=0.25`, `qwen3:4b-instruct-2507-q4_K_M`, 4 modes | Budgeted Token F1 rose `0.200 -> 0.311` (`EM = 0.200`); `22.4%–23.4%` red. |
| [hotpotqa_main_50_qwen3_b240.json](file:///c:/Users/desai/OneDrive/Documents/ChatGPT/AERO%20project/experiments/evaluation/hotpotqa_main_50_qwen3_b240.json) | 50 Qs, `top_k=5`, `B=240`, `λ=0.25`, `qwen3:4b-instruct-2507-q4_K_M`, 4 modes | `STANDARD_RAG` EM `0.300`/F1 `0.411` (`284.4w`, `4.13s`); `GREEDY_AEOS` EM **`0.300`** /F1 `0.393` (`212.2w`, `24.1%` red., `3.02s`); `BUDGET_MATCHED` EM `0.280`/F1 `0.387` (EvF1 `0.269`, `2.60s`); `EXACT_AEOS` EM `0.280`/F1 `0.374` (`2.67s`). |
| [lambda_sensitivity_50.json](file:///c:/Users/desai/OneDrive/Documents/ChatGPT/AERO%20project/experiments/evaluation/lambda_sensitivity_50.json) | 50 Qs, `top_k=5`, `B=240`, selection-only, `λ ∈ {0.0, 0.1, 0.25, 0.5}` | `GREEDY` vs `EXACT` diffs: `3/50` (`0.0`), `2/50` (`0.1`), `9/50` (`0.25`), `8/50` (`0.5`). At `λ=0.5`, EvF1 peaks (`0.295`, `43.9%` red.) while EvR drops (`0.713 -> 0.623`). |
| [error_analysis.md](file:///c:/Users/desai/OneDrive/Documents/ChatGPT/AERO%20project/experiments/evaluation/error_analysis.md) | Qualitative & quantitative error taxonomy on `N=50` | Identifies 5 root causes (`C1`–`C5`), 6 Greedy-vs-Budget losses, 11 `λ=0.1->0.5` recall drops, and 9 Greedy-vs-Exact divergences. |

---

## 5. Existing Tests, Documentation, and Reproducibility Commands

- **Unit Tests (`tests/`):** 8 test files, **33 unit tests**, all passing (`0.022s`): `test_aeos.py` (4), `test_evaluation_metrics.py` (8), `test_evaluation_runner.py` (3), `test_exact_optimizer.py` (4), `test_lambda_sensitivity.py` (1), `test_llm.py` (6), `test_pipeline_modes.py` (6), `test_synthetic_benchmark.py` (1).
  - **Untested directly:** `document_loader.py`, `chunking.py`, `embeddings.py`, `evaluation_dataset.py`, `convert_hotpotqa.py`, `main.py`, and mocked `openai` response parsing in `llm.py`.
- **Documentation Status:**
  - [README.md](file:///c:/Users/desai/OneDrive/Documents/ChatGPT/AERO%20project/README.md) & [experiments/evaluation/README.md](file:///c:/Users/desai/OneDrive/Documents/ChatGPT/AERO%20project/experiments/evaluation/README.md) contain stale mid-semester claims (*"does not yet include AEOS"*, *"no answer-quality metric is implemented yet"*).
  - [requirements.txt](file:///c:/Users/desai/OneDrive/Documents/ChatGPT/AERO%20project/requirements.txt) lists only `sentence-transformers`, `faiss-cpu`, `openai` (omits `numpy` directly and `scipy` if used for statistical tests).
- **Verified Reproducibility Commands:**
  ```powershell
  # Unit tests (33 tests)
  .\.venv\Scripts\python.exe -m unittest discover -s tests -v

  # Synthetic greedy-vs-exact benchmark
  .\.venv\Scripts\python.exe experiments\aeos_synthetic_benchmark.py

  # Selection-only lambda sensitivity (50 questions)
  .\.venv\Scripts\python.exe experiments\evaluation\lambda_sensitivity.py

  # 4-mode HotpotQA evaluation (requires Ollama running)
  $env:AERO_LLM_PROVIDER="openai"; $env:AERO_LLM_BASE_URL="http://localhost:11434/v1"; $env:OPENAI_API_KEY="ollama"; $env:AERO_LLM_MODEL="qwen3:4b-instruct-2507-q4_K_M"
  .\.venv\Scripts\python.exe experiments\evaluation\run_evaluation.py --dataset experiments\evaluation\hotpotqa_sample_50.json --output experiments\evaluation\hotpotqa_main_50_qwen3_b240.json --top-k 5 --max-words 240 --redundancy-weight 0.25 --llm-provider openai
  ```

---

## 6. Feature Audit Classification Table

| Feature | Classification | Evidence in Repository |
| :--- | :--- | :--- |
| **Chunk-level AEOS (`GREEDY_AEOS`, `EXACT_AEOS`)** | **Implemented** | [src/aeos.py](file:///c:/Users/desai/OneDrive/Documents/ChatGPT/AERO%20project/src/aeos.py), [src/exact_optimizer.py](file:///c:/Users/desai/OneDrive/Documents/ChatGPT/AERO%20project/src/exact_optimizer.py) |
| **Four-method shared-pool evaluation (`STANDARD_RAG`, `BUDGET_MATCHED`, `GREEDY_AEOS`, `EXACT_AEOS`)** | **Implemented** | [src/rag_pipeline.py](file:///c:/Users/desai/OneDrive/Documents/ChatGPT/AERO%20project/src/rag_pipeline.py), [experiments/evaluation/run_evaluation.py](file:///c:/Users/desai/OneDrive/Documents/ChatGPT/AERO%20project/experiments/evaluation/run_evaluation.py) |
| **Sentence-level selection** | **Partially implemented** *(sentence-level evaluation exists; sentence-level selection is **Missing**)* | `split_sentences` & `compute_evidence_metrics` exist in [metrics.py](file:///c:/Users/desai/OneDrive/Documents/ChatGPT/AERO%20project/experiments/evaluation/metrics.py), but retrieval and selection strictly operate on 80-word overlapping chunks from [src/chunking.py](file:///c:/Users/desai/OneDrive/Documents/ChatGPT/AERO%20project/src/chunking.py). |
| **Supporting-pair recall** | **Missing** | Only fractional sentence recall (`|matched| / |G|`) exists in `metrics.py`; no binary all-facts-covered / joint supporting-pair recall metric exists. |
| **Beam Search** | **Missing** | No beam-search optimizer exists anywhere in `src/` or `experiments/`. |
| **Swap Search** | **Missing** | No local-search / swap refinement optimizer exists anywhere in `src/` or `experiments/`. |
| **Coverage-aware selection** | **Missing** | Objective contains only relevance minus pairwise cosine redundancy (`aeos_formulation.md` line 94 explicitly notes *"does not include ... evidence coverage"*). |
| **Statistical analysis** | **Missing** | No paired significance tests (McNemar, Wilcoxon, bootstrap CIs) or automated comparison scripts exist (`scipy` is installed in `.venv` but unused). |
