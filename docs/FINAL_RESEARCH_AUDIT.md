# AERO Final Research Audit (Steps 1–4)

**Audit Date:** 2026-11-29  
**Scope:** End-to-end verification of source mathematics, evaluation metrics, paired statistics, saved result files, reproducibility commands, defensible claims, and methodological limitations across Steps 1–4.

---

## 1. Consistency & Provenance Verification Across Saved Outputs

Every saved JSON artifact under `experiments/evaluation/` was inspected and cross-checked against current source code and dataset configurations:

| Artifact File | Dataset & Sample | Key Configuration | Verified Consistency Notes |
| :--- | :--- | :--- | :--- |
| [`hotpotqa_main_50_qwen3_b240.json`](../experiments/evaluation/hotpotqa_main_50_qwen3_b240.json) | `hotpotqa_sample_50.json` (`N=50`, 36 bridge / 14 comparison, 50/50 `hard`) | `top_k=5`, `B=240`, `λ=0.25`, `qwen3:4b-instruct-2507-q4_K_M`, `temperature=0` | `GREEDY_AEOS` and `EXACT_AEOS` evidence metrics (`0.1598 / 0.6963 / 0.2561` vs `0.1599 / 0.6963 / 0.2563`) match `lambda_sensitivity_50.json` at `λ=0.25` and `objective_gap_50.json`. |
| [`lambda_sensitivity_50.json`](../experiments/evaluation/lambda_sensitivity_50.json) | `hotpotqa_sample_50.json` (`N=50`) | Selection-only, `top_k=5`, `B=240`, `λ ∈ {0.0, 0.1, 0.25, 0.5}` | Reuses identical candidate pools; `BUDGET_MATCHED` (`207.08w`, `EvF1=0.2691`) and `λ=0.25` AEOS utilities (`1.52397` vs `1.53239`) align with Steps 2–3. |
| [`search_gap_scaling_50.json`](../experiments/evaluation/search_gap_scaling_50.json) | `hotpotqa_sample_50.json` (`N=50`) | Selection-only, `K ∈ {5, 8, 10}`, `B=240`, `λ=0.25`, `beam_width=4` | Quantifies Search Gap scaling (`ΔU`): `GREEDY` (`0.00842 -> 0.02530 -> 0.02715`), `SWAP` (`0.00540 -> 0.01912 -> 0.01916`), `BEAM` (`0.00000 -> 0.00541 -> 0.00471`). |
| [`objective_gap_50.json`](../experiments/evaluation/objective_gap_50.json) | `hotpotqa_sample_50.json` (`N=50`) | Selection-only, `top_k=5`, `B=240`, `λ=0.25`, `γ=0.25`, 6 methods | `STANDARD_RAG` (`PairRec=0.54`, `ParaRec=0.56`) vs `SENTENCE_AEOS` (`EvF1=0.3623`, `134.04w`, `PairRec=0.32`) vs `COVERAGE_AEOS` (`PairRec=0.46`, `distinct_sources=3.74`). |
| [`hotpotqa_stratified_150.json`](../experiments/evaluation/hotpotqa_stratified_150.json) | `hotpot_dev_distractor_v1.json` (`7,405` Qs) | Stratified sample (`N=150`, `seed=42`): `120 hard:bridge`, `30 hard:comparison` | Explicitly records `available_level_counts={'easy':0,'medium':0,'hard':7405}` and `unavailable_levels=['easy','medium']` without substitution. |
| [`step4_selection_150.json`](../experiments/evaluation/step4_selection_150.json) & [`step4_selection_stats_150.json`](../experiments/evaluation/step4_selection_stats_150.json) | `hotpotqa_stratified_150.json` (`N=150`) | Selection-only, 8 methods, `top_k=5`, `B=240`, `λ=0.25`, `beam_width=4`, `γ=0.25` | `BEAM_AEOS` matches `EXACT_AEOS` on `150/150` candidate pools (`set_match=1.0`, `ΔU=0.0`); Holm-Bonferroni stats (`2,000` resamples, `seed=42`). |
| [`step4_llm_150_qwen3.json`](../experiments/evaluation/step4_llm_150_qwen3.json) & [`step4_llm_stats_150.json`](../experiments/evaluation/step4_llm_stats_150.json) | `hotpotqa_stratified_150.json` (`N=150`) | Real LLM (`qwen3:4b-instruct-2507-q4_K_M`, Ollama, `temp=0`), 5 methods, `B=240` | `150/150` valid per method (`0` failures); **all shared selection metrics (`EvP`, `EvR`, `EvF1`, `PairRec`, `ParaRec`, `words`, `utility`) match `step4_selection_150.json` identically (`<= 1e-12`)**. |

*Audit finding resolved during Step 5 verification (ordered-list vs. set vs. utility optimality on [`step4_selection_150.json`](../experiments/evaluation/step4_selection_150.json), $N=150$, $K=5$):* [`select_chunks`](../src/aeos.py) records `selected_chunk_ids` in **greedy selection order**, whereas [`optimize_exact`](../src/exact_optimizer.py), [`beam_search_aeos`](../src/search_optimizers.py), and [`swap_search_aeos`](../src/search_optimizers.py) emit chunks in **ascending candidate-pool index order**. For `GREEDY_AEOS`, **74/150** questions had identical unordered subsets and identical utilities (`0.000000` difference) that differed **only** in list ordering (e.g., QID `5a71443f5542994082a3e727`: `[7, 5, 8]` vs `[7, 8, 5]`, both `util=1.420952`). Separating list order from true subset/objective optimality reconciles `59/150` vs. `133/150`:

| Method ($N=150, K=5$) | Identical Ordered ID List (`list == list`) | Identical Selected Chunk Set (`set == set`) | Utility Within `1e-9` of Exact | True Suboptimal Sets |
| :--- | :---: | :---: | :---: | :---: |
| `GREEDY_AEOS` | 59/150 (0.3933) | **133/150 (0.8867)** | **133/150 (0.8867)** | 17 |
| `SWAP_AEOS` | 146/150 (0.9733) | **146/150 (0.9733)** | **146/150 (0.9733)** | 4 |
| `BEAM_AEOS` ($W=4$) | 150/150 (1.0000) | **150/150 (1.0000)** | **150/150 (1.0000)** | 0 |

---

## 2. Verification of Mathematical Definitions & Implementations

All implemented selection formulas in `src/` were verified line-by-line:

1. **Core Objective $U(S)$ ([`src/exact_optimizer.py`](../src/exact_optimizer.py)):**
   $$U(S) = \sum_{i \in S} r_i - \lambda \sum_{\substack{i < j \\ i, j \in S}} \max\!\big(0, \cos(e_i, e_j)\big), \qquad \sum_{i \in S} \text{cost}_i \le B$$
   Zero-vector norms raise `ValueError`; embeddings are $L_2$-normalized before dot products; tie-breaking uses `1e-9` utility tolerance with smallest-bitmask priority.
2. **Greedy AEOS ([`src/aeos.py`](../src/aeos.py), `select_chunks`):** Iteratively selects the budget-feasible candidate maximizing $\Delta U(i \mid S_t) = r_i - \lambda \sum_{j \in S_t} \max(0, \cos(e_i, e_j)) > 0$, tie-breaking in retrieval order (`1e-9`). *(Stale pre-repair text in `docs/aeos_formulation.md` was corrected in Step 5.)*
3. **Exact AEOS (`optimize_exact`):** Exhaustive $2^K$ enumeration ($O(2^K \cdot K^2)$).
4. **Beam AEOS ([`src/search_optimizers.py`](../src/search_optimizers.py), `beam_search_aeos`):** Expands up to `beam_width` ($W=4$) highest-$U(S)$ feasible states per depth with positive marginal gain (`> 1e-9`), breaking ties by smallest bitmask. Complexity $O(W \cdot K^3)$.
5. **Swap AEOS ([`src/search_optimizers.py`](../src/search_optimizers.py), `swap_search_aeos`):** Initializes from `select_chunks`, applies steepest-ascent feasible 1-for-1 swaps (`delta > 1e-9`) until local convergence. Cardinality $|S|$ remains fixed after greedy initialization.
6. **Sentence AEOS ([`src/sentence_aeos.py`](../src/sentence_aeos.py)):** Expands full paragraphs of retrieved source titles (falling back to retrieved chunks only if `paragraphs_by_title` is absent), preserves `(source, sent_idx)` provenance via `split_paragraph_sentences`, embeds and $L_2$-normalizes sentences, scores against $q_{\text{unit}}$, sorts by `(-relevance, source, sent_idx)`, and optimizes $U(S)$ greedily under budget $B$.
7. **Coverage AEOS ([`src/coverage_aeos.py`](../src/coverage_aeos.py)):** Separate experimental utility adding $\gamma |G(S)|$ where $G(S) = \{\text{source}(i) : i \in S\}$ (`evaluate_coverage_subset`, `select_chunks_coverage`), without accessing gold labels.

---

## 3. Concise Benchmark Results Table

### 3.1 Step 4 Stratified Selection & Qwen3 QA Summary (`N = 150`, `top_k = 5`, `B = 240`, `λ = 0.25`, `beam_width = 4`, `γ = 0.25`)

| Method | Words (Red.%) | EvP | EvR | EvF1 | PairRec | ParaRec | Utility | Sel. (s) | Qwen3 EM | Qwen3 F1 | Gen. (s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `STANDARD_RAG` | 284.23 (0.0%) | 0.1373 | **0.7828** | 0.2305 | **0.5867** | **0.6133** | 1.4858 | 0.00003 | 0.3267 | **0.4255** | 4.42s |
| `BUDGET_MATCHED` | 207.45 (24.9%) | 0.1700 | 0.7099 | 0.2699 | 0.4800 | 0.4933 | 1.4083 | 0.00004 | **0.3467** | 0.4086 | **2.75s** |
| `GREEDY_AEOS` | 208.29 (25.1%) | 0.1692 | 0.7123 | 0.2681 | 0.4733 | 0.4933 | 1.4564 | 0.00013 | 0.3133 | 0.4056 | 3.38s |
| `EXACT_AEOS` | 208.19 (25.2%) | 0.1696 | 0.7170 | 0.2692 | 0.4800 | 0.5067 | 1.4593 | 0.00101 | *(equiv. Beam)* | *(equiv. Beam)* | — |
| `BEAM_AEOS` | 208.19 (25.2%) | 0.1696 | 0.7170 | 0.2692 | 0.4800 | 0.5067 | **1.4593** | 0.00024 | 0.3200 | 0.4099 | 2.87s |
| `SWAP_AEOS` | 207.90 (25.3%) | 0.1689 | 0.7090 | 0.2675 | 0.4667 | 0.4867 | 1.4573 | 0.00027 | — | — | — |
| `SENTENCE_AEOS` | **133.82 (52.1%)** | **0.2494** | 0.6251 | **0.3508** | 0.3333 | 0.4200 | 1.8118 *(sent.)* | 0.11356 | 0.3000 | 0.3756 | 3.57s |
| `COVERAGE_AEOS` | 210.23 (24.1%) | 0.1658 | 0.7148 | 0.2644 | 0.4800 | 0.5067 | 2.3896 *(cov.)* | 0.00019 | — | — | — |

### 3.2 Three-Way Gap Decomposition

| Gap Component | Operational Definition | Measured Empirical Magnitude in AERO |
| :--- | :--- | :--- |
| **Retrieval Gap** | Gold supporting facts missing from Top-$K$ FAISS pool before selection | **Largest absolute bottleneck:** Unconstrained Top-5 `STANDARD_RAG` recovers only `58.67%` joint supporting pairs (`52.50%` on bridge Qs, `N=150`). |
| **Search Gap** | $\Delta U = U(S_{\text{exact}}) - U(S_{\text{alg}})$ over identical pool and objective $U(S)$ | **Small and closable:** `GREEDY` gaps `0.00842 -> 0.02530 -> 0.02715` (`K=5,8,10`, `N=50`). `BEAM_AEOS` ($W=4$) closes `ΔU` to `0.00000` (`K=5`, `150/150` exact matches at 4.2x lower runtime) yet yields only `+0.0067` EM (`p_holm=1.0`). |
| **Objective Gap** | Divergence between maximizing $U(S)$ and true multi-hop support / QA accuracy | **Evidence of objective/granularity mismatch (alongside Retrieval Gap):** Within fixed `top_k=5`, `B=240` pools, even exact optimization of $U(S)$ does not surpass `BUDGET_MATCHED` on `PairRec` (`0.480` vs `0.480`), `EvF1` (`0.2692` vs `0.2699`), or Qwen3 EM (`0.3200` vs `0.3467`, `p_holm=0.8402`). Switching granularity (`SENTENCE_AEOS`) gains `EvF1` (`+0.0809`, `p_holm=7.90e-9`) while sacrificing `PairRec` (`-0.1467`, `p_holm=0.00283`) and leaving downstream QA statistically unimproved (`EM 0.3000`, `p_holm=0.8402`). Overall, the large pre-selection Retrieval Gap (`41.33%` joint pair loss) and the precision–completeness trade-off under budget $B$ outweigh the small Search Gap. |

---

## 4. Hypotheses Tested, Defensible Contributions, and Prohibited Claims

### Hypotheses Supported vs. Rejected

| Hypothesis | Verdict | Evidence |
| :--- | :---: | :--- |
| **H1 (Search Gap):** Greedy AEOS suffers meaningful approximation loss vs. $U(S_{\text{exact}})$, especially as $K$ increases, and polynomial search (`BEAM_AEOS`) can close it. | **Supported (utility/runtime)** | `GREEDY` exact-match rate drops `82% -> 64% -> 58%` (`K=5,8,10`); `BEAM_AEOS` ($W=4$) reaches `100%` (`150/150`) exact optimality at $K=5$ in `0.24ms` (4.2x faster than `EXACT_AEOS`). |
| **H2 (Search-to-QA Transfer):** Closing the Search Gap meaningfully improves multi-hop evidence recall or downstream LLM QA. | **Rejected** | `BEAM_AEOS` vs `GREEDY_AEOS` (`N=150`): `EvF1 +0.0010` (`p_holm=1.0`), `PairRec +0.0067` (`p_holm=1.0`), `EM +0.0067` (`p_holm=1.0`), `Token F1 +0.0043` (`p_holm=0.7276`). |
| **H3 (Granularity Objective Gap):** Sentence-level selection improves Evidence Precision, Evidence F1, and context compression at fixed budget $B=240$. | **Supported** | `SENTENCE_AEOS` vs `BUDGET_MATCHED` (`N=150`): `EvP +0.0795` (`p_holm=1.23e-12`), `EvF1 +0.0809` (`p_holm=7.90e-9`), `-52.1%` words (`133.82w` vs `207.45w`). |
| **H4 (Sentence Selection Multi-Hop & QA Benefit):** Higher sentence precision improves joint supporting-pair recall and LLM QA accuracy. | **Rejected** | `SENTENCE_AEOS` significantly lowers `PairRec` (`-0.1467`, `p_holm=0.00283`)—sharply on `bridge` Qs (`0.2583` vs `0.4167`)—and trends lower on Qwen3 `EM` (`0.3000` vs `0.3467`, `p_holm=0.8402`) and `F1` (`0.3756` vs `0.4086`). |
| **H5 (Source Coverage Penalty Fix):** Adding $+0.25|G(S)|$ to chunk-level greedy selection improves multi-hop support over AEOS/rank truncation. | **Not Supported / Inconclusive** | `COVERAGE_AEOS` (`γ=0.25`) produced `p_holm >= 0.2235` vs `GREEDY_AEOS` on all metrics (`N=150`) and equal `PairRec=0.4800`/`ParaRec=0.5067` to `BEAM_AEOS`. |

### Defensible Research Contributions
1. **Clean empirical separation of Retrieval, Search, and Objective Gaps** on shared Top-$K$ candidate pools using paired statistical testing and Holm-Bonferroni correction.
2. **Exact-matching polynomial search (`BEAM_AEOS`, $W=4$)** that matches exhaustive $2^K$ enumeration on `150/150` $K=5$ instances (`88%–94%` at $K=8,10$) at ~4x–30x lower runtime than exact search.
3. **Quantitative precision-vs-completeness trade-off diagnosis:** Demonstrating that pairwise cosine-similarity AEOS fails to outperform simple relevance-rank truncation (`BUDGET_MATCHED`) on hard multi-hop QA, and that isolated sentence pruning raises sentence F1 while breaking multi-hop bridge chains (`PairRec`).
4. **Multi-hop joint support metrics (`supporting_pair_recall`, `supporting_paragraph_recall`)** exposing paragraph- vs sentence-level failure modes missed by standard fractional sentence recall.

### Claims That Must NOT Be Made
- Do **not** claim AEOS improves HotpotQA Exact Match, Token F1, or supporting-pair recall over `BUDGET_MATCHED` or `STANDARD_RAG` (`p_holm >= 0.84` on EM/F1; `BUDGET_MATCHED` leads numerically in EM `0.3467` vs `0.3200`/`0.3133`).
- Do **not** claim AEOS fixes multi-hop retrieval failures caused by dense single-hop retrieval misses (`top_k=5` already loses `41.3%` of gold supporting pairs).
- Do **not** claim results generalize to `easy` or `medium` questions (0 examples in corpus).
- Do **not** claim `SENTENCE_AEOS` improves downstream QA accuracy (it shows the lowest EM `0.3000` and Token F1 `0.3756` overall, driven by bridge-hop pair loss).
- Do **not** claim cross-model LLM generality (only `qwen3:4b-instruct-2507-q4_K_M` was evaluated).

---

## 5. Methodological Limitations

1. **Hard-Only Source Dataset:** `hotpot_dev_distractor_v1.json` contains `7,405` `hard` questions and `0` `easy`/`medium` questions, so stratified sampling could balance `bridge` (`80%`) vs `comparison` (`20%`) only within `hard`.
2. **Dense Retrieval Ceiling:** Single-hop `all-MiniLM-L6-v2` FAISS retrieval at `top_k=5` caps `supporting_pair_recall` at `0.5867` (`0.5250` for bridge questions); post-retrieval selectors cannot recover unretrieved bridge documents.
3. **Text-Overlap Fact Matching at Chunk Boundaries (`experiments/evaluation/metrics.py`):** While gold annotations are keyed by `(title, sent_idx)`, 80-word fixed overlapping chunks (`chunk_size=80, overlap=20`) do not carry native paragraph sentence offsets. Consequently, `chunk_contains_sentence` checks normalized exact substring containment first, then falls back to unique word-token (`\w+`) set overlap requiring `len(sent_words) >= 3` and `len(sent_words & chunk_words) / len(sent_words) >= 0.8`. Known limitations verified in code: (a) sentences with `< 3` unique tokens cannot use the overlap fallback; (b) token-set matching ignores word order and repetition, allowing same-title lexical false positives; (c) mid-sentence truncation across 80-word chunk boundaries can push single-chunk overlap below `0.8` (false negatives; `SENTENCE_AEOS` avoids this via paragraph-level splitting); and (d) duplicate identical sentences inside one article cannot be separated by `sent_idx`.
4. **Single Quantized Local LLM:** All real-LLM comparisons (`N=50` and `N=150`) used `qwen3:4b-instruct-2507-q4_K_M` at `temperature=0`; statistical power at `N=150` leaves small EM differences (`2–4` percentage points) statistically indistinguishable.
5. **Dependencies & Tooling Note:** Repository code directly imports `numpy` in 17 files (including 7 core `src/` modules) and `scipy` in 1 script (`experiments/evaluation/statistical_analysis.py`), whereas `requirements.txt` pins only `sentence-transformers>=3.4.1,<4.0.0`, `faiss-cpu>=1.8.0`, and `openai>=1.0.0`. In the verified `.venv`, `numpy==2.2.6` and `scipy==1.15.3` are installed transitively via `faiss-cpu` (`numpy>=1.25`) and `sentence-transformers` (`scipy`, `scikit-learn`); explicit pinning is unnecessary for current reproduction but advisable for long-term packaging clarity.

---

## 6. Verification Summary

- **Full Automated Test Suite:** `.\.venv\Scripts\python.exe -m unittest discover -s tests -v` -> **51 tests passed** (`0` failures, `0` errors) covering AEOS greedy/exact/beam/swap/sentence/coverage selectors, chunk boundaries, zero gold-label leakage, supporting-pair/paragraph metrics, Holm-Bonferroni paired stats, stratified sampling metadata, and checkpoint/resume handling.
