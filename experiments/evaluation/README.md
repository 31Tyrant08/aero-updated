# Evaluation Benchmark & Analysis Suite

This directory contains the local smoke dataset, HotpotQA evaluation sets, evidence/QA metrics, statistical analysis tooling, selection-only ablations, and real-LLM evaluation outputs.

---

## 1. Datasets

1. **`aero_sample_evaluation.json`**: 10 synthetic single-document smoke-test questions derived from `data/sample_aero.txt`. Useful for validating interfaces (`inspect_dataset.py`), not for research conclusions.
2. **`hotpot_dev_distractor_v1.json`**: Full HotpotQA distractor dev split (`7,405` examples). **Corpus composition note:** every example in this file carries `level = "hard"` (`easy = 0`, `medium = 0`), with `5,918` `bridge` and `1,487` `comparison` questions.
3. **`hotpotqa_sample_50.json`**: First 50 HotpotQA dev examples (`36 bridge`, `14 comparison`, `50/50 hard`, `122` supporting facts). Used in Phase 1 (`hotpotqa_main_50_qwen3_b240.json`, `lambda_sensitivity_50.json`) and Steps 2–3 (`search_gap_scaling_50.json`, `objective_gap_50.json`).
4. **`hotpotqa_stratified_150.json`**: Reproducible stratified sample (`seed = 42`, `120 hard:bridge`, `30 hard:comparison`) created by `convert_hotpotqa.py --stratified --num-examples 150 --seed 42`. Missing difficulty levels (`easy`, `medium`) are explicitly recorded in metadata (`unavailable_levels: ["easy", "medium"]`) without silent substitution.

---

## 2. Implemented Evaluation Metrics (`metrics.py`)

- **Answer Quality:**
  - `compute_exact_match` (`exact_match`): SQuAD/HotpotQA normalized string equality.
  - `compute_token_f1` (`token_f1`): Normalized unigram F1 overlap.
- **Evidence Quality (`supporting_facts` post-hoc only; zero label leakage):**
  - **Sentence-level Precision / Recall / F1 (`compute_evidence_metrics`):** Deduplicated matched supporting sentences relative to all selected sentences and total gold supporting facts.
  - **`supporting_pair_recall` (`compute_supporting_pair_recall`):** Strict binary joint recall (`1.0` iff **every** unique gold `(title, sent_idx)` fact is matched in the selected context).
  - **`supporting_paragraph_recall` (`compute_supporting_paragraph_recall`):** Strict binary paragraph-level joint support (`1.0` iff **every** distinct gold supporting title has at least one matched supporting fact in the selected context).
- **Matching Method & Known Limitation:** Retrieved chunks do not carry original paragraph `sent_idx` offsets, so `supporting_pair_recall` and `supporting_paragraph_recall` match each gold fact via normalized `title_matches(source, title)` and `chunk_contains_sentence(sentence, gold_text)` (exact substring or $\ge 80\%$ token-set overlap after `split_sentences`). Fixed-window 80-word chunk boundary truncation can reduce single-chunk overlap below $80\%$ and cause false negatives; `SENTENCE_AEOS` eliminates mid-sentence truncation by splitting full paragraphs first.

---

## 3. Statistical Analysis (`statistical_analysis.py`)

Aligns two or more modes strictly on identical `example_id`s (ignoring missing/non-finite LLM values safely) and computes:
- **Paired Bootstrap 95% Confidence Intervals** (`n_resamples = 2000`, `seed = 42`) for `evidence_precision`, `evidence_recall`, `evidence_f1`, `supporting_pair_recall`, `supporting_paragraph_recall`, `exact_match`, and `token_f1`, plus Cohen's $d_z$.
- **Exact Two-Sided McNemar's Test** for paired binary metrics (`exact_match`, `supporting_pair_recall`, `supporting_paragraph_recall`).
- **Wilcoxon Signed-Rank Test** (`zero_method="wilcox"`) for paired continuous metrics (`token_f1`, `evidence_*`, `selected_word_count`, `utility`), reporting `W`, exact/asymptotic p-value, and matched-pairs rank-biserial correlation `r`.
- **Holm-Bonferroni Correction** (`holm_bonferroni`, `analyze_multiple_pairs`) applied per metric family (`mcnemar`, `wilcoxon`) across multi-method comparisons.

---

## 4. Reproducibility Commands

Run all commands from the project root using `.venv`:

```powershell
# 0. Inspect smoke dataset
.\.venv\Scripts\python.exe experiments\evaluation\inspect_dataset.py

# 1. Regenerate stratified 150-question benchmark
.\.venv\Scripts\python.exe experiments\evaluation\convert_hotpotqa.py --stratified --num-examples 150 --seed 42 --output experiments\evaluation\hotpotqa_stratified_150.json

# 2. Step 1 statistical comparison on saved 50-question Qwen3 run
.\.venv\Scripts\python.exe experiments\evaluation\statistical_analysis.py --results experiments\evaluation\hotpotqa_main_50_qwen3_b240.json --dataset experiments\evaluation\hotpotqa_sample_50.json --mode-a GREEDY_AEOS --mode-b BUDGET_MATCHED

# 3. Step 2 Search-Gap scaling (K = 5, 8, 10; N = 50; selection-only)
.\.venv\Scripts\python.exe experiments\evaluation\search_gap_scaling.py --dataset experiments\evaluation\hotpotqa_sample_50.json --output experiments\evaluation\search_gap_scaling_50.json

# 4. Step 3 Objective-Gap interventions (N = 50; selection-only)
.\.venv\Scripts\python.exe experiments\evaluation\objective_gap_eval.py --dataset experiments\evaluation\hotpotqa_sample_50.json --output experiments\evaluation\objective_gap_50.json

# 5. Step 4 8-method selection-only benchmark + Holm stats (N = 150)
.\.venv\Scripts\python.exe experiments\evaluation\step4_selection_eval.py --dataset experiments\evaluation\hotpotqa_stratified_150.json --output experiments\evaluation\step4_selection_150.json --stats-output experiments\evaluation\step4_selection_stats_150.json --top-k 5 --max-words 240 --redundancy-weight 0.25 --beam-width 4 --coverage-weight 0.25

# 6. Step 4 targeted real-LLM evaluation + Holm stats (N = 150, requires Ollama Qwen3)
$env:AERO_LLM_PROVIDER="openai"; $env:AERO_LLM_BASE_URL="http://localhost:11434/v1"; $env:OPENAI_API_KEY="ollama"; $env:AERO_LLM_MODEL="qwen3:4b-instruct-2507-q4_K_M"
.\.venv\Scripts\python.exe experiments\evaluation\step4_llm_eval.py --dataset experiments\evaluation\hotpotqa_stratified_150.json --output experiments\evaluation\step4_llm_150_qwen3.json --stats-output experiments\evaluation\step4_llm_stats_150.json --checkpoint experiments\evaluation\step4_llm_checkpoint_150.jsonl --top-k 5 --max-words 240 --redundancy-weight 0.25 --beam-width 4 --seed 42
```

For the full verified ledger of all experiment files, numbers, hypothesis verdicts, and methodological limitations, see [`docs/FINAL_RESEARCH_AUDIT.md`](../../docs/FINAL_RESEARCH_AUDIT.md).
