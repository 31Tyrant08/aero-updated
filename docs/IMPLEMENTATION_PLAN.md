# AERO Phase 2 Implementation Plan: Search Gap vs. Objective Gap

**Goal:** Deliver the smallest, scientifically controlled implementation and experimental suite needed to isolate and measure **Search Gap** (heuristic optimization error relative to $\max U(S)$) versus **Objective Gap** (mismatch between $U(S)$ and true multi-hop evidence/answer quality).

---

## 1. Core Research Framing

Our Phase 1 results ([hotpotqa_main_50_qwen3_b240.json](file:///c:/Users/desai/OneDrive/Documents/ChatGPT/AERO%20project/experiments/evaluation/hotpotqa_main_50_qwen3_b240.json), [lambda_sensitivity_50.json](file:///c:/Users/desai/OneDrive/Documents/ChatGPT/AERO%20project/experiments/evaluation/lambda_sensitivity_50.json), [error_analysis.md](file:///c:/Users/desai/OneDrive/Documents/ChatGPT/AERO%20project/experiments/evaluation/error_analysis.md)) revealed a critical dissociation:
- `GREEDY_AEOS` diverges from `EXACT_AEOS` on `9/50` questions at $\lambda=0.25$ ($\Delta U = 0.00842$), **yet `EXACT_AEOS` does not improve Evidence Recall (`0.696` vs `0.696`) or Exact Match (`0.280` vs `0.300`)**.
- Meanwhile, **both** AEOS modes lose multi-hop evidence (`C1` cross-hop similarity penalty, `C2` chunk-boundary overlap) compared with `BUDGET_MATCHED`.

To resolve whether AEOS is limited by **search** or by the **objective/granularity**, we separate the two gaps cleanly:

1. **Search Gap** (fixing the objective $U(S)$ and chunk granularity):
   $$\text{Search Gap}(\text{alg}) = U(S_{\text{exact}}) - U(S_{\text{alg}})$$
   Compare `GREEDY_AEOS` $\to$ **`BEAM_AEOS`** $\to$ **`SWAP_AEOS`** $\to$ `EXACT_AEOS` across $K \in \{5, 8, 10\}$ on utility $U(S)$, exact-match rate to $S_{\text{exact}}$, and selection runtime.

2. **Objective Gap** (fixing the search / comparing against `EXACT_AEOS` on downstream metrics):
   Evaluate whether removing chunk-boundary bloat (**Sentence-Level Selection**) and/or addressing cross-hop redundancy penalties (**Coverage-Aware Selection**) improves **Supporting-Pair Recall**, **Evidence F1**, and **LLM EM/F1** under the same word budget $B$.

---

## 2. Smallest Implementation Scope (Prioritized Steps)

### Step 1: Evaluation Metrics & Statistical Analysis Foundation (Minimal, Low Risk)
- **Supporting-Pair Recall ([experiments/evaluation/metrics.py](file:///c:/Users/desai/OneDrive/Documents/ChatGPT/AERO%20project/experiments/evaluation/metrics.py)):**
  - Add `supporting_pair_recall` (1.0 iff all unique gold supporting facts in `supporting_facts` are matched in selected context, i.e. `evidence_recall == 1.0`, plus `supporting_title_recall` checking whether all distinct gold article titles are represented).
  - Wire into `result_record` and `aggregate_runs` in `run_evaluation.py` (with backward-compatible `.get()` defaults).
- **Statistical Analysis Script (`experiments/evaluation/statistical_analysis.py`):**
  - Read persisted evaluation JSONs (without altering them) and compute:
    - Paired bootstrap 95% confidence intervals (e.g., 2,000 resamples) for EM, Token F1, Evidence F1, Supporting-Pair Recall, and $U(S)$.
    - Exact McNemar test on paired binary outcomes (`EM`, `supporting_pair_recall`).
    - Wilcoxon signed-rank test on paired continuous scores (`token_f1`, `evidence_f1`, `utility`).
- **Tests:** Unit tests for supporting-pair recall and statistical helpers.

### Step 2: Search-Gap Optimizers (`BEAM_AEOS` and `SWAP_AEOS`)
- **Implementation (`src/search_optimizers.py` or extension to [src/aeos.py](file:///c:/Users/desai/OneDrive/Documents/ChatGPT/AERO%20project/src/aeos.py)):**
  - Keep existing `select_chunks` (`GREEDY_AEOS`) and `optimize_exact` (`EXACT_AEOS`) completely unchanged.
  - **`beam_search_select(candidates, max_words, redundancy_weight, beam_width=4)`:** Maintains top-$W$ feasible subsets sorted by exact $U(S)$ at each depth up to $K$, avoiding greedy's single-path budget lock-in while remaining polynomial $O(W \cdot K^3)$.
  - **`swap_search_select(candidates, max_words, redundancy_weight)`:** Initializes from `GREEDY_AEOS` and iteratively applies the best budget-feasible improving move (1-add, 1-remove, or $(1,1)$-swap) on exact $U(S)$ until local optimality.
- **Experiment (Selection-Only Search-Gap Study, fast/zero LLM cost):**
  - Compare `GREEDY_AEOS`, `BEAM_AEOS`, `SWAP_AEOS`, and `EXACT_AEOS` at $K \in \{5, 8, 10\}$ on `hotpotqa_sample_50.json` (plus a stratified $N=150$ sample from `hotpot_dev_distractor_v1.json`) to quantify Search Gap ($\Delta U$), optimality match rate, and runtime scaling ($O(K^2)$ vs $O(2^K)$).
- **Tests:** Knapsack and pairwise-trade-off unit tests verifying Beam/Swap strictly match or beat Greedy $U(S)$ and never exceed $U(S_{\text{exact}})$ or `max_words`.

### Step 3: Objective-Gap Interventions (Sentence-Level & Coverage-Aware Selection)
- **3A. Sentence-Level Selection (`src/sentence_retrieval.py` or chunker option):**
  - Instead of 80-word overlapping chunks (`C2` boundary splits), segment documents using `split_sentences` (preserving sentence boundaries and tracking `source` title).
  - Run `STANDARD_RAG`, `BUDGET_MATCHED`, `GREEDY_AEOS`, and `EXACT_AEOS` (or `SWAP_AEOS` for larger $K$) at matched word budgets ($B=160, 240$) to measure whether sentence granularity eliminates `C2` losses and boosts Evidence Precision / Supporting-Pair Recall.
- **3B. Coverage-Aware Selection (Minimal Submodular Coverage Term):**
  - Add an experimental coverage-aware selector (`COVERAGE_AEOS`) that rewards distinct query-term / candidate-aspect coverage (e.g., saturating facility-location coverage $\sum_{k \in C} \max_{i \in S} \cos(e_k, e_i)$ or query-token coverage) instead of penalizing every pair of related supporting facts (`C1` failure mode).
  - Keep the original AEOS objective $U(S)$ intact in `src/aeos.py` and `src/exact_optimizer.py`; expose `COVERAGE_AEOS` as a distinct experimental variant so original results remain strictly comparable.
- **Tests:** Regression tests on Q1 (*Ed Wood*), Q45 (*Alfred Balk*), and Q50 (*English Electric Canberra*) confirming complementary facts are preserved.

### Step 4: Stratified Benchmark & Targeted Real-LLM Validation
- **Stratified HotpotQA Subset (`N = 150`):** Extend [convert_hotpotqa.py](file:///c:/Users/desai/OneDrive/Documents/ChatGPT/AERO%20project/experiments/evaluation/convert_hotpotqa.py) via CLI `--seed` / `--stratified` flag (saving to a **new** file, keeping `hotpotqa_sample_50.json` untouched) balanced across `bridge`/`comparison` and `easy`/`medium`/`hard` from `hotpot_dev_distractor_v1.json`.
- **LLM Verification (`qwen3:4b-instruct-2507-q4_K_M`):** Run end-to-end LLM evaluation on the top variants from Steps 2–3 (e.g. `STANDARD_RAG`, `BUDGET_MATCHED`, `GREEDY_AEOS`, `SWAP_AEOS`/`EXACT_AEOS`, `SENTENCE_AEOS`, `COVERAGE_AEOS`) with incremental checkpointing and token/latency logging, followed by statistical significance testing from Step 1.

### Step 5: Documentation & Final Verification
- Update [README.md](file:///c:/Users/desai/OneDrive/Documents/ChatGPT/AERO%20project/README.md), [docs/aeos_formulation.md](file:///c:/Users/desai/OneDrive/Documents/ChatGPT/AERO%20project/docs/aeos_formulation.md), [experiments/evaluation/README.md](file:///c:/Users/desai/OneDrive/Documents/ChatGPT/AERO%20project/experiments/evaluation/README.md), and [requirements.txt](file:///c:/Users/desai/OneDrive/Documents/ChatGPT/AERO%20project/requirements.txt).
- Add unit tests for previously uncovered base modules (`document_loader.py`, `chunking.py`, `evaluation_dataset.py`, mocked `openai` path in `llm.py`).

---

## 3. Key Risks & Mitigations

| Risk | Impact | Mitigation |
| :--- | :--- | :--- |
| **Sentence-level candidate explosion ($K$ increases 3–4x)** | Exact $2^K$ enumeration becomes intractable ($K \approx 20\text{–}30$); latency rises. | Use `BEAM_AEOS` / `SWAP_AEOS` for $K > 12$; keep $2^K$ exact evaluation scoped to $K \le 12$. |
| **Local Ollama inference time on $N=150$ × 5+ modes** | `150 × 5 = 750` calls × `~3s` $\approx 38$ min; risk of interruption losing progress. | Run selection-only ablations first (seconds); add JSONL per-question checkpoint/resume before large LLM runs. |
| **Sample bias in `hotpotqa_sample_50.json` (`50/50 hard`)** | Conclusions may not generalize across `easy`/`medium` questions. | Keep `sample_50` for continuity, add stratified `N=150` subset for main claims. |
| **Breaking existing tests or saved baselines** | Invalidates Phase 1 comparisons. | Keep `src/aeos.py` ($U(S)$ defaults `B=120, λ=0.25`) and all existing JSON files unmodified; put new variants in additive modes/files. |
