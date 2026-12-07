# AERO Project Figures (`docs/figures/`)

This directory holds publication-quality methodology diagrams (Chapter 3) and quantitative experimental figures (Chapter 4), saved in both **300 DPI PNG** and **vector SVG** formats.

---

## Chapter 3 Methodology Diagrams

Generated via [experiments/generate_methodology_diagrams.py](../../experiments/generate_methodology_diagrams.py) (`.\.venv\Scripts\python.exe experiments\generate_methodology_diagrams.py`). Every diagram reflects verified code and notation without unimplemented adaptive feedback claims.

| Diagram | Topic | Verified Source Files |
| :--- | :--- | :--- |
| `fig_3_1_system_architecture` (`.png` / `.svg`) | End-to-end RAG system architecture: corpus preparation (`load_text_documents`, `split_documents`), embeddings (`all-MiniLM-L6-v2`), `VectorStore` (`faiss.IndexFlatIP` + stored vector reuse), shared Top-$K$ pool, evidence selection modes, prompt formatting, and LLM/extractive generation | `src/rag_pipeline.py`, `src/document_loader.py`, `src/chunking.py`, `src/embeddings.py`, `src/vector_store.py`, `src/aeos.py`, `src/llm.py` |
| `fig_3_2_aeos_pipeline` (`.png` / `.svg`) | AEOS mathematical pipeline from query vector $q_{\text{unit}}$ and Top-$K$ retrieval $C=\{C_1,\dots,C_K\}$ through relevance/word-cost/pairwise cosine similarity $\max(0,\cos(e_i,e_j))$, constrained optimization of $U(S)$ under budget $B$, and answer generation | `docs/aeos_formulation.md`, `src/aeos.py`, `src/exact_optimizer.py`, `src/search_optimizers.py`, `src/sentence_aeos.py`, `src/coverage_aeos.py` |
| `fig_3_3_greedy_aeos` (`.png` / `.svg`) | Exact execution flowchart of `select_chunks`: embedding normalization, outer `remaining` loop, pairwise redundancy scan, budget feasibility ($\le B$), positive marginal gain ($\Delta U > 0$), `1e-9` retrieval-order tie-breaking, diagnostic logging, and stopping rules | `src/aeos.py` (`select_chunks`, `ChunkDiagnostic`, `SelectionResult`) |
| `fig_3_4_optimizer_comparison` (`.png` / `.svg`) | Conceptual comparison of Greedy (`O(K^2)`), Exact (`O(2^K K^2)`), Beam (`O(W K^3)`, $W=4$), and Swap (`1-for-1` local search) optimizers over the identical AEOS objective $U(S)$ and word budget $B$ | `src/aeos.py`, `src/exact_optimizer.py`, `src/search_optimizers.py`, `docs/FINAL_RESEARCH_AUDIT.md` |
| `fig_3_5_research_gap_taxonomy` (`.png` / `.svg`) | Three-way research gap taxonomy mapping **Retrieval Gap**, **Search Gap**, and **Objective & Granularity Gap** directly onto pipeline stages and summarizing what each benchmark experiment isolates | `docs/IMPLEMENTATION_PLAN.md`, `docs/aeos_formulation.md`, `docs/FINAL_RESEARCH_AUDIT.md` |

---

## Chapter 4 Experimental Figures

Generated via [experiments/generate_research_figures.py](../../experiments/generate_research_figures.py) (`.\.venv\Scripts\python.exe experiments\generate_research_figures.py`).

| Figure | Description | Source Result JSON |
| :--- | :--- | :--- |
| `fig_4_1_qa_performance` (`.png` / `.svg`) | Downstream Qwen3-4B Exact Match and Token F1 (`N=150`) with mean selected words | `experiments/evaluation/step4_llm_150_qwen3.json` |
| `fig_4_2_evidence_performance` (`.png` / `.svg`) | Sentence-level Precision/Recall/F1 and joint Supporting-Pair/Paragraph Recall across 8 methods (`N=150`) | `experiments/evaluation/step4_selection_150.json` |
| `fig_4_3_search_optimizer_scaling` (`.png` / `.svg`) | Exact-set match rate, utility gap $\Delta U$, and log-scale latency for $K=5,8,10$ (`N=50`) | `experiments/evaluation/search_gap_scaling_50.json` |
| `fig_4_4_lambda_sensitivity` (`.png` / `.svg`) | Evidence P/R/F1 and context reduction vs. $\lambda \in \{0, 0.1, 0.25, 0.5\}$ with Budget-Matched baselines (`N=50`) | `experiments/evaluation/lambda_sensitivity_50.json` |
| `fig_4_5_objective_tradeoff` (`.png` / `.svg`) | Context reduction (%) vs. Supporting-Pair Recall scatter plot annotated with Evidence F1 (`N=150`) | `experiments/evaluation/step4_selection_150.json` |
| `fig_4_6_question_type_performance` (`.png` / `.svg`) | Bridge ($n=120$) vs. Comparison ($n=30$) EM, Token F1, and Supporting-Pair Recall under Qwen3-4B | `experiments/evaluation/step4_llm_150_qwen3.json` |
