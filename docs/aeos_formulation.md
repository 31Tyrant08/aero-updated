# AEOS Mathematical Formulation & Experimental Optimizers

This document formalizes the Adaptive Evidence Optimization and Selection (AEOS) objective, production approximation, exact reference solver, and Phase 2 experimental variants implemented across [`src/aeos.py`](../src/aeos.py), [`src/exact_optimizer.py`](../src/exact_optimizer.py), [`src/search_optimizers.py`](../src/search_optimizers.py), [`src/sentence_aeos.py`](../src/sentence_aeos.py), and [`src/coverage_aeos.py`](../src/coverage_aeos.py).

---

## 1. Candidate Evidence & Core AEOS Objective

After FAISS cosine-similarity retrieval (`IndexFlatIP` on normalized `all-MiniLM-L6-v2` embeddings), let the ordered candidate pool of $K$ items be:

$$C = \{C_1, C_2, \dots, C_K\}$$

Each candidate $C_i$ carries:
- $r_i \in \mathbb{R}$: query-candidate cosine similarity relevance score;
- $e_i \in \mathbb{R}^d$: $L_2$-normalized candidate embedding ($\|e_i\|_2 = 1$);
- $\text{cost}_i \in \mathbb{Z}_{>0}$: whitespace-delimited word count (`len(text.split())`);
- $x_i \in \{0, 1\}$: binary selection indicator ($x_i = 1 \iff i \in S$).

### Core Set Utility & Word-Budget Optimization

For any selected subset $S \subseteq C$, the exact AEOS objective ([`evaluate_subset`](../src/exact_optimizer.py)) is:

$$U(S) = \sum_{i \in S} r_i - \lambda \sum_{\substack{i < j \\ i, j \in S}} \max\!\big(0, \cos(e_i, e_j)\big)$$

subject to the hard word budget $B$ (`AERO_AEOS_MAX_WORDS`, default `120`; evaluated at `B = 240` on HotpotQA):

$$\sum_{i \in S} \text{cost}_i \le B, \qquad x_i \in \{0, 1\}$$

Here $\lambda \ge 0$ is the fixed redundancy weight (`AERO_AEOS_REDUNDANCY_WEIGHT`, default `0.25`). Only non-negative pairwise cosine similarities contribute penalty.

---

## 2. Chunk-Level Selection Algorithms on $U(S)$

### 2.1 Greedy AEOS (`GREEDY_AEOS` / production `AERO_AEOS`, `src/aeos.py`)

`select_chunks` runs an **iterative total-pairwise marginal-gain greedy** procedure initialized from $S_0 = \emptyset$:
At each iteration, for every unselected candidate $i \notin S_t$ satisfying $\text{words}(S_t) + \text{cost}_i \le B$, it computes the exact marginal gain in $U(S)$:

$$\Delta U(i \mid S_t) = r_i - \lambda \sum_{j \in S_t} \max\!\big(0, \cos(e_i, e_j)\big)$$

Only candidates with $\Delta U(i \mid S_t) > 0$ and feasible word cost remain eligible. It selects the candidate maximizing $\Delta U(i \mid S_t)$ using deterministic retrieval-order tie-breaking (`1e-9` tolerance) and stops when no feasible positive-gain candidate remains. Worst-case complexity is $O(K^2)$.

### 2.2 Exact AEOS (`EXACT_AEOS`, `src/exact_optimizer.py`)

`optimize_exact` enumerates all $2^K$ subsets via integer bitmasks, rejects infeasible subsets exceeding $B$, evaluates $U(S)$ for each feasible subset, and selects the global optimum (breaking ties within `1e-9` by lowest bitmask). Complexity is $O(2^K \cdot K^2)$; intended only for small experimental $K$ ($K \le 12$).

### 2.3 Beam AEOS (`BEAM_AEOS`, `src/search_optimizers.py`)

`beam_search_aeos` performs breadth-first beam search up to depth $K$ with configurable `beam_width` $W$ (default `4`):
- Maintains up to $W$ feasible subsets sorted by $(-U(S), \text{mask})$ at each depth.
- Expands feasible additions whose exact marginal gain exceeds `1e-9` (`marginal_gain > 1e-9`), tracking the best overall bitmask (`1e-9` tolerance, smallest mask tie-break).
- Complexity is polynomial for fixed $W$: $O(W \cdot K^3)$ similarity operations.

### 2.4 Swap AEOS (`SWAP_AEOS`, `src/search_optimizers.py`)

`swap_search_aeos` initializes $S$ from `select_chunks` (`GREEDY_AEOS`), then applies steepest-ascent **1-for-1 local swaps** $(i_{\text{out}} \in S, i_{\text{in}} \notin S)$ that preserve $\text{words}(S) - \text{cost}_{i_{\text{out}}} + \text{cost}_{i_{\text{in}}} \le B$ and strictly improve $U(S)$ ($\Delta U > 10^{-9}$, smallest resulting bitmask tie-break) until convergence. Note: it preserves cardinality $|S|$ and does not perform $(0,1)$-adds or $(2,1)$-swaps.

---

## 3. Experimental Objective & Granularity Variants

### 3.1 Sentence-Level AEOS (`SENTENCE_AEOS`, `src/sentence_aeos.py`)

Addresses chunk-boundary truncation (where fixed `chunk_size=80, overlap=20` windows split clauses or pack distractor text alongside a target fact):
- `build_sentence_candidates` retrieves unique document titles from the Top-$K$ retrieved chunks, splits full paragraphs (or retrieved chunks as fallback) via abbreviation-aware `split_paragraph_sentences`, and preserves exact `(source, sent_idx)` provenance.
- Sentence embeddings $e_s$ are $L_2$-normalized and scored against normalized query vector $q_{\text{unit}}$ ($r_s = q_{\text{unit}} \cdot e_s$), sorted deterministically by `(-relevance, source, sent_idx)`.
- `select_sentence_aeos` applies greedy AEOS selection (`select_chunks`) on those sentence candidates under the same objective $U(S)$ and word budget $B$.

### 3.2 Coverage-Aware AEOS (`COVERAGE_AEOS`, `src/coverage_aeos.py`)

Directly tests whether adding an explicit source-document diversity bonus reduces cross-hop similarity penalties on multi-hop questions:

$$U_{\text{cov}}(S) = \sum_{i \in S} r_i + \gamma \, |G(S)| - \lambda \sum_{\substack{i < j \\ i, j \in S}} \max\!\big(0, \cos(e_i, e_j)\big)$$

where $G(S) = \{\text{source}(i) : i \in S\}$ is the set of distinct article titles covered by $S$, and $\gamma \ge 0$ is `coverage_weight` (default `0.25`). At each greedy step, feasible positive-gain candidates are scored by:

$$\Delta_{\text{cov}}(i \mid S) = r_i + \gamma \, \mathbb{I}[\text{source}(i) \notin G(S)] - \lambda \sum_{j \in S} \max\!\big(0, \cos(e_i, e_j)\big)$$

This formulation is kept strictly separate from $U(S)$ and does not access any gold `supporting_facts` labels.

---

## 4. Three-Way Error Decomposition: Retrieval Gap vs. Search Gap vs. Objective Gap

Evaluating AEOS empirically requires distinguishing three separate failure modes:

1. **Retrieval Gap:** Gold supporting evidence is missing from the initial Top-$K$ FAISS candidate pool ($C$) before any selector runs. Post-retrieval selection cannot recover facts absent from $C$. On HotpotQA (`N = 150`, `top_k = 5`, `all-MiniLM-L6-v2`), unconstrained `STANDARD_RAG` achieves only `0.5867` supporting-pair recall (`0.5250` on bridge questions), capping all selectors.
2. **Search Gap:** Divergence between a heuristic optimizer and the exact global maximizer of the **same** utility function $U(S)$ over the **same** pool $C$:
   $$\text{Search Gap}(\text{alg}) = U(S_{\text{exact}}) - U(S_{\text{alg}})$$
   On HotpotQA (`K = 5, B = 240, λ = 0.25, N = 150`), `BEAM_AEOS` (`beam_width = 4`) completely eliminates the Search Gap (`150/150` exact matches, `ΔU = 0.0000`), yet yields no significant gain in evidence or LLM QA metrics (`p_holm >= 0.41`).
3. **Objective Gap:** Mismatch between maximizing $U(S)$ and maximizing true multi-hop support completeness (`supporting_pair_recall`, `supporting_paragraph_recall`) or downstream LLM answer accuracy (`EM`, `Token F1`). Because cosine similarity conflates complementary cross-hop facts sharing entities with true redundancy—and because isolated sentences drop bridge context—even exact optimization of $U(S)$ does not improve multi-hop QA over rank truncation (`BUDGET_MATCHED`).
