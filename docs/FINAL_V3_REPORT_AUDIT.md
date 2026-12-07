# Final V3 Report Audit: `AERO_Project_Black_Book_With_Figures_v3.docx`

**Audit Date:** 2026-12-07  
**Source Report (Unmodified):** `AERO_Project_Black_Book_With_Figures_v2.docx` (`5,014,571` bytes, `56` physical pages)  
**Revised Report:** `AERO_Project_Black_Book_With_Figures_v3.docx` (`5,023,440` bytes)  
**Authoritative Verification Sources:** `docs/FINAL_RESEARCH_AUDIT.md`, `docs/TECHNICAL_REPORT_AUDIT.md`, `experiments/evaluation/*.json`, `src/config.py`, `src/document_loader.py`, `src/main.py`, `src/search_optimizers.py`, `src/coverage_aeos.py`, and Microsoft Word COM repagination.

---

## 1. Document Statistics (Verified via Microsoft Word COM)

| Metric | Value in `v3` |
| :--- | :--- |
| **Physical Page Count** | **58 pages** (printed footer pages **3–60** via `<w:pgNumType w:start="3"/>`) |
| **Word Count** | **13,040 words** |
| **Total Tables** | **17** (`3` front-matter: `INDEX`, `LIST OF FIGURES`, `LIST OF TABLES`; `14` numbered body tables: `Table 1.1`–`Table B.1`) |
| **Embedded Figures** | **11** (`Figure 3.1`–`Figure 3.5`, `Figure 4.1`–`Figure 4.6`) |
| **Dynamic Page References** | `78` `INDEX` entries + `11` `LIST OF FIGURES` entries + `14` `LIST OF TABLES` entries — **all repaginated and verified numeric (`0` unresolved `"?"`)** |

---

## 2. Summary of Corrections Applied in `v3`

### 2.1 Numerical Corrections (Verified Against Saved JSONs)
- **Table 4.4 (`N=50`, `objective_gap_50.json`, Sec 4.4, printed p. 37):** Corrected `Exact AEOS` `Reduction %` from `25.0` to **`24.9`** (`24.9377%`).
- **Table 4.2 (`N=150`, `step4_selection_150.json`, Sec 4.2, printed p. 33):** Preserved `Exact AEOS` and `Beam AEOS` `Reduction %` at **`25.22`** (`25.2192%`). Added **`Utility`** and **`Sel. (s)`** (selection latency, notably `0.11356s` for `Sentence AEOS`), with an explicit table note distinguishing selection latency from LLM generation latency (Table 4.5) and clarifying that `Sentence AEOS` (`1.8118*`) and `Coverage AEOS` (`2.3896†`, base `1.4479`) are on different scales from base $U(S)$.
- **Table 4.6 (`N=150`, Sec 4.6, printed p. 40):** Added missing **`Comp. PairRec`** (`n=30`) column from `step4_selection_150.json` / `step4_llm_150_qwen3.json`: Standard `0.8333`, Budget `0.7333`, Greedy `0.8000`, Beam `0.7667`, Sentence `0.6333`.
- **Section 3.9 (printed p. 30):** Corrected paragraph count description to **`1,492` total paragraphs** (`149` questions with `2 gold + 8 distractor` paragraphs; `1` question with `2 gold + 0 distractor` paragraphs).

### 2.2 `N=50` vs. `N=150` Disambiguation
- Explicitly labeled **`Table 4.3`** and **`Table 4.4`** as `(N=50, hotpotqa_sample_50.json)` in captions and prose (Sections 4.3 and 4.4).
- Clarified transitions between the earlier `N=50` diagnostic studies and the `N=150` stratified benchmark (`seed=42`, `120` bridge + `30` comparison), stating why they are never pooled.
- Summarized the Phase 1 `N=50` real-LLM study (`hotpotqa_main_50_qwen3_b240.json`) in Section 4.5: Standard RAG `EM=0.30` (`F1=0.4105`), Budget-Matched `EM=0.28` (`F1=0.3865`), Greedy AEOS `EM=0.30` (`F1=0.3932`), Exact AEOS `EM=0.28` (`F1=0.3741`).

### 2.3 Statistical Analysis (`Table 4.7`, Sec 4.4 & 4.7, printed p. 42)
- Added **`Table 4.7: Paired Statistical Comparisons (N=150, Seed 42, 2,000 Bootstrap Resamples)`** *(numbered `4.7` to preserve sequential `Table 4.1`–`4.7` mapping alongside `Table 4.6: Stratified Results by Question Type`)*.
- Reported exact verified mean differences, 95% bootstrap CIs, test names (Wilcoxon / McNemar), raw p-values, Holm-adjusted p-values, effect sizes (`d_z` / `r`), and family sizes (`m`) from `step4_selection_stats_150.json` and `step4_llm_stats_150.json`.
- Explicitly discussed the statistically significant `N=150` `Sentence AEOS` `PairRec` decline:
  - Selection-only: vs. Greedy `-0.1400` (`p_holm = 0.005325`), vs. Budget `-0.1467` (`p_holm = 0.002832`).
  - Real-LLM stats: vs. Greedy `-0.1400` (`p_holm = 0.002130`), vs. Budget `-0.1467` (`p_holm = 0.001416`).
- Framed the scientific implication as a precision–completeness trade-off rather than a universal improvement.

### 2.4 Front-Matter & Captions (`INDEX` & `LIST OF TABLES`)
- Added numbered captions and Word bookmarks to all **14 body tables** (`Table 1.1`, `Table 2.1`, `Table 3.1`–`3.4`, `Table 4.1`–`4.7`, `Table B.1`), placing Dataset Composition as `Table 3.3` in Section 3.9.
- Rebuilt `LIST OF TABLES` (`printed p. 10`) with a `Page` column using `PAGEREF` fields and removed all 5 nonexistent table entries.
- Rebuilt `INDEX` (`printed pp. 6–8`) from all `78` actual `Heading1`/`Heading2`/`Heading3` headings (including `1.7–1.9`, `2.6–2.8`, `3.10–3.13`, `4.8–4.10`, `5.5`, `References`, and `Appendices A–L`) with `PAGEREF` fields.
- Repaginated and updated all fields in Microsoft Word COM; all page references verified numeric.

### 2.5 Methodology, Configuration, References & Implementation
- **Sec 3.4 & 4.1:** Distinguished codebase defaults (`B = 120`, CLI `top_k = 3`) from HotpotQA experimental settings (`B = 240`, `top_k = 5`).
- **Sec 3.6.4–3.6.5:** Documented `1e-9` tolerance, smallest-bitmask tie-breaking, and Swap AEOS fixed cardinality `|S|`.
- **Sec 3.7.2 & 4.1:** Restored `i<j, i,j∈S` in $U_{\text{cov}}(S)$, noted greedy maximization, and clarified that `γ = 0.25` applies solely to `COVERAGE_AEOS`.
- **Table 4.3:** Renamed `"Optimal rate"` to `"Exact-set match rate"`.
- **Sec 2.2 & 3.3:** Integrated references `[6]`, `[7]`, and `[8]` in body text.
- **Sec 3.2:** Documented the post-benchmark CLI ingestion capabilities (`--data-dir`, UTF-8 `.txt` + page-by-page `.pdf` via `pypdf` with `"filename.pdf (p. N)"` provenance, skipping corrupt/encrypted/blank files) and limitations (no OCR for scanned PDFs, raw page-level text extraction, non-recursive scan).
- **Appendix L:** Removed completed diagram, table-regeneration, and citation reminders; retained institutional pre-binding checks.

---

## 3. Items Not Independently Verifiable / Remaining Institutional Checks
- Institutional front-matter (group names, roll numbers, PRNs, guide designation, certificate pages, and hardbound cover printing) remains outside codebase verification and is retained in Appendix L.
- `AERO_Project_Black_Book_With_Figures_v2.docx`, all `src/` modules, `tests/`, and `experiments/evaluation/*.json` files were **not** modified.

---

## 4. Submission-Readiness Assessment
**Ready for final institutional review and printing.** All `5` Major issues and `13` Minor issues from `TECHNICAL_REPORT_AUDIT.md` have been resolved, all `PAGEREF` fields in `INDEX`, `LIST OF FIGURES`, and `LIST OF TABLES` have been repaginated by Microsoft Word, and all numerical/statistical tables match the saved JSON artifacts.
