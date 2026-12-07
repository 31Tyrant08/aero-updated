# AERO Error Analysis (`N = 50`, HotpotQA Development Sample)

This analysis examines failure modes and trade-offs observed in:
- [hotpotqa_main_50_qwen3_b240.json](file:///c:/Users/desai/OneDrive/Documents/ChatGPT/AERO%20project/experiments/evaluation/hotpotqa_main_50_qwen3_b240.json) (`top_k = 5`, `B = 240`, `λ = 0.25`, `qwen3:4b-instruct-2507-q4_K_M`)
- [lambda_sensitivity_50.json](file:///c:/Users/desai/OneDrive/Documents/ChatGPT/AERO%20project/experiments/evaluation/lambda_sensitivity_50.json) (`top_k = 5`, `B = 240`, `λ ∈ {0.0, 0.1, 0.25, 0.5}`, selection-only)

---

## Executive Taxonomy of Causes

| Cause Code | Mechanism | Primary Impact |
| :--- | :--- | :--- |
| **C1: Cross-Hop Entity/Topic Similarity Penalty** | Two distinct multi-hop articles share names, roles, or domain terms, inflating $\cos(e_i, e_j) \in [0.58, 0.81]$ so AEOS penalizes the second hop. | Gold supporting chunk is rejected or outranked by an off-topic low-similarity distractor. |
| **C2: Intra-Article Chunk-Overlap Penalty** | Fixed 80-word / 20-overlap chunking splits a supporting fact across two adjacent chunks ($\cos \in [0.44, 0.78]$); high $\lambda$ prunes the complementary half. | Loses the half of the article containing the answer entity or hop link. |
| **C3: Distractor-Induced Redundancy Crowding** | An early high-ranked distractor shares semantics with a lower-ranked gold chunk (e.g., same nationality/profession/film), compounding its redundancy penalty. | Gold chunk becomes non-positive in marginal utility or loses to an unrelated distractor. |
| **C4: Greedy Myopia vs. Knapsack / Pairwise Packing** | Greedy picks the highest immediate marginal-gain chunk first, missing either (a) a multi-chunk packing under $B=240$ or (b) a globally lower-redundancy subset. | `GREEDY_AEOS` and `EXACT_AEOS` select different sets (`9/50` at $\lambda=0.25$, `8/50` at $\lambda=0.5$). |
| **C5: Utility–Evidence Misalignment** | Uncalibrated FAISS scores + embedding redundancy reward low-similarity or short chunks that maximize $U(S)$ without containing gold facts. | `EXACT_AEOS` achieves higher $U(S)$ but occasionally lower Evidence Recall/F1 than `GREEDY_AEOS`. |

---

## 1. Questions Where `GREEDY_AEOS` Loses Gold Evidence vs. `BUDGET_MATCHED` (`B = 240`, `λ = 0.25`)

Across the 50 questions, `GREEDY_AEOS` lost gold evidence recall compared with `BUDGET_MATCHED` on **6 questions** (while gaining recall on 4 others: `Q13`, `Q22`, `Q31`, `Q34`).

| Q# | `example_id` | `BUDGET_MATCHED` | `GREEDY_AEOS` | Lost Gold Chunk(s) | EvR (`BM -> Greedy`) | Cause | Concise Explanation |
| :---: | :--- | :--- | :--- | :---: | :---: | :---: | :--- |
| **Q1** | `5a8b57f25542995d1e6f1371` | `[12, 1, 7, 4, 9]` (219w) | `[12, 1, 4, 9]` (199w) | `7` (*Ed Wood*, 20w) | `0.500 -> 0.000` | **C1, C3** | Chunk `7` fits within budget (`199 + 20 ≤ 240`) but has high similarity to already-selected *Conrad Brooks* (`12`, $\cos=0.669$) and *Ed Wood (film)* (`1`, $\cos=0.609$), driving marginal gain $\le 0$. |
| **Q15** | `5ab6d09255429954757d337d` | `[5, 12, 13, 6]` (223w) | `[5, 6, 12, 1]` (195w) | `13` (*Alex Ferguson*, 47w) | `0.333 -> 0.000` | **C1, C3** | Early-selected Man Utd manager distractors *Ernest Mangnall* (`5`) and *Matt Busby* (`12`) overlap strongly with *Alex Ferguson* (`13`, $\cos=0.621, 0.795$), causing `GREEDY_AEOS` to prefer lower-overlap *Joshua Parlby* (`1`, 19w). |
| **Q24** | `5ae2070a5542994d89d5b313` | `[1, 11, 13, 10]` (195w) | `[1, 13, 11, 14]` (231w) | `10` (*Badly Drawn Boy*, 25w) | `1.000 -> 0.500` | **C3, C4** | After selecting *Wolf Alice* (`1`) and Badly Drawn Boy album chunks (`13`, `11`), gold bio `10` has $\cos=0.650$ with `11` and $0.641$ with `13`, so `GREEDY_AEOS` picks unrelated band chunk `14` (*Under an Hour*, 61w). (`EXACT_AEOS` keeps `10`.) |
| **Q25** | `5ae22b8d554299234fd0440f` | `[10, 2, 9, 3]` (211w) | `[10, 9, 2, 8]` (201w) | `3` (*Peter Schmeichel*, 68w) | `1.000 -> 0.667` | **C1, C3** | Gold `3` overlaps both *Kasper Schmeichel* (`10`, $\cos=0.639$) and distractor *Kasper Hvidt* (`2`, $\cos=0.580$), so `GREEDY_AEOS` selects *IFFHS World's Best Goalkeeper* (`8`) instead (which also overlaps `3` at $\cos=0.734$). |
| **Q29** | `5a828c8355429966c78a6a50` | `[11, 7, 8]` (235w) | `[11, 7, 12, 16]` (234w) | `8` (*Kaiser Ventures*, 80w) | `1.000 -> 0.333` | **C1, C3** | After *Henry J. Kaiser* (`11`) and *Kaiser Shipyards* (`7`), gold `8` (*Kaiser Ventures*, 80w) has $\cos=0.778$ with `11` and $0.807$ with `7`, so `GREEDY_AEOS` swaps in shorter, less redundant `12` (`46w`) and `16` (`33w`). |
| **Q44** | `5ab2d3df554299194fa9352c` | `[19, 3, 15]` (214w) | `[19, 3, 8]` (231w) | `15` (*Battle of Adwa*, 63w) | `1.000 -> 0.500` | **C1** | Gold `15` overlaps both *Giuseppe Arimondi* (`19`, $\cos=0.643$) and *First Italo-Ethiopian War* (`3`, $\cos=0.712$), so `GREEDY_AEOS` picks *Outline of Ethiopia* (`8`, $\cos=0.535, 0.630$) and loses the Ethiopia sovereignty fact (F1 drops `0.667 -> 0.286`). |

---

## 2. Questions Where Increasing $\lambda$ (`0.1 -> 0.5`) Reduces Evidence Recall

In [lambda_sensitivity_50.json](file:///c:/Users/desai/OneDrive/Documents/ChatGPT/AERO%20project/experiments/evaluation/lambda_sensitivity_50.json), average Evidence Recall falls from `0.713 -> 0.623` (`GREEDY_AEOS`) and `0.700 -> 0.626` (`EXACT_AEOS`). **11 questions** lose recall under `GREEDY_AEOS` and **11** under `EXACT_AEOS` (**9 shared**: `Q1, Q12, Q25, Q29, Q30, Q31, Q36, Q37, Q45`; `GREEDY`-only: `Q42, Q50`; `EXACT`-only: `Q34, Q49`).

| Q# | `example_id` | Mode(s) Affected | Selection `λ = 0.1 -> λ = 0.5` | Dropped Gold Chunk(s) | EvR Change | Cause | Explanation |
| :---: | :--- | :--- | :--- | :---: | :---: | :---: | :--- |
| **Q1** | `5a8b57f25542995d1e6f1371` | Greedy & Exact | `[12, 1, 7, 4, 9]` $\to$ `[12, 4, 9]` | `1`, `7` | `0.500 -> 0.000` | **C1, C3** | $\lambda=0.5$ prunes both *Ed Wood (film)* (`1`) and *Ed Wood* (`7`, $\cos=0.669$ with `12`), leaving 130w. |
| **Q12** | `5a877e5d5542993e715abf7d` | Greedy & Exact | `[7, 14, 6, 8]` $\to$ `[7, 8, 10]` | `14` | `1.000 -> 0.667` | **C1** | *The Family Man* (`14`, $\cos=0.601$ with `7`) is pruned at $\lambda=0.5$ in favor of lower-overlap `10`. |
| **Q25** | `5ae22b8d554299234fd0440f` | Greedy & Exact | `[10, 2, 9, 3]` $\to$ `[10, 9, 8]` | `3` | `1.000 -> 0.667` | **C1, C3** | *Peter Schmeichel* (`3`, $\cos=0.639$ with `10`, $0.734$ with `8`) is replaced by `8` (`143w`). |
| **Q29** | `5a828c8355429966c78a6a50` | Greedy (Exact `0.333->0.000`) | G: `[11, 7, 8]` $\to$ `[11, 7, 12]`<br>E: `[11, 7, 12, 16]` $\to$ `[7, 12, 16]` | `8` (G), `11` (E) | `1.000 -> 0.333` (G)<br>`0.333 -> 0.000` (E) | **C1** | High similarity ($\cos \approx 0.78\text{–}0.81$) among *Henry J. Kaiser* (`11`), *Kaiser Shipyards* (`7`), and *Kaiser Ventures* (`8`) causes heavy pruning. |
| **Q30** | `5a8a3e745542996c9b8d5e70` | Greedy & Exact | `[2, 7, 15, 16, 14]` $\to$ `[2, 7, 14]` | `15`, `16` | `1.000 -> 0.500` | **C1** | *Arena of Khazan* (`15`) and *Tunnels & Trolls: Crusaders of Khazan* (`16`) share $\cos=0.699$ and $\cos=0.616/0.573$ with `2`, so both drop at $\lambda=0.5$. |
| **Q31** | `5ac23ff0554299636651994d` | Greedy & Exact | `[15, 16, 8, 6]` $\to$ `[15, 16, 6]` | `8` | `1.000 -> 0.500` | **C1** | *Poison (American band)* (`8`, $\cos=0.459$ with `15`, $0.567$ with `16`) becomes negative marginal gain (`139w`). |
| **Q34** | `5abc0a5d5542993f40c73c64` | Exact only | `[18, 3, 16]` $\to$ `[18, 4, 1]` | `16` | `1.000 -> 0.500` | **C5** | Exact picks `[18, 4, 1]` ($U=1.1339$) over Greedy's `[18, 16, 4]` ($U=1.1172$), dropping *In the Realm of the Hackers* (`16`). |
| **Q36** | `5abf63f15542997ec76fd3ea` | Greedy & Exact | `[3, 15, 14, 7, 16]` $\to$ G:`[3, 14, 15]` / E:`[3, 15, 14]` | `7`, `16` | `1.000 -> 0.500` | **C1** | *Lavr Kornilov* (`7`, $\cos=0.762$ with `15`, $0.610$ with `3`) and *Russian Civil War* (`16`) are rejected early (`88w` total). |
| **Q37** | `5a8ef2a75542995a26add583` | Greedy & Exact | `[17, 12, 10, 2]` $\to$ `[17, 12, 2]` | `10` | `1.000 -> 0.500` | **C1** | *Carlo Rovelli* (`10`, $\cos=0.589$ with `17`, $0.453$ with `12`, $0.455$ with `2`) loses positive marginal gain at $\lambda=0.5$. |
| **Q42** | `5a74106b55429979e288289e` | Greedy only | `[2, 5, 9, 7]` $\to$ `[2, 5, 1, 9]` | `7` | `1.000 -> 0.500` | **C4** | At step 3, Greedy selects `1` (*Lead programmer*) before `7` (*Tata Consultancy Services*), leaving `7` blocked or penalized (`EXACT_AEOS` keeps `[2, 5, 9, 7]`). |
| **Q45** | `5a760ab65542994ccc918697` | Greedy & Exact | `[30, 2, 21, 31]` $\to$ `[30, 2, 21]` | `31` | `0.667 -> 0.333` | **C2** | `30` and `31` are adjacent overlapping chunks of *Alfred Balk* ($\cos=0.443$); $\lambda=0.5$ drops `31`, which contains *"Nelson Rockefeller"*. |
| **Q49** | `5a8e068b5542995085b37384` | Exact only | `[14, 5, 6, 3]` $\to$ `[14, 6, 3]` | `5` | `1.000 -> 0.500` | **C1, C5** | Exact replaces *Silene* (`5`) with *Silene stenophylla* (`6`) to maximize $U(S)$ (`1.2161` vs `1.1771`), losing `5`. |
| **Q50** | `5abbf698554299114383a0b5` | Greedy only | `[6, 4, 5]` $\to$ `[6, 4, 9]` | `5` | `0.500 -> 0.000` | **C2** | `6` and `5` are adjacent overlapping chunks of *English Electric Canberra* ($\cos=0.775$); Greedy keeps tail `6` and swaps head `5` for distractor `9`. |

---

## 3. Cases Where Semantically Similar Chunks Contain Complementary Facts

AEOS treats positive embedding cosine similarity as redundancy, which breaks down in two distinct multi-hop patterns:

1. **Same-Article Boundary Splitting (Cause C2):**
   - **Q45 (`5a760ab65542994ccc918697`, *Alfred Balk*):** `Chunk 30` ends mid-sentence at *"served as secretary of New York Governor"*, while overlapping `Chunk 31` ($\cos=0.443$) supplies *"Nelson Rockefeller's Committee on the Employment of Minority Groups in the News Media..."*. Pruning `31` at $\lambda=0.5$ removes the bridge entity.
   - **Q50 (`5abbf698554299114383a0b5`, *English Electric Canberra*):** `Chunk 6` (tail, *"making use of newly developed jet propulsion..."*) and `Chunk 5` (head, *"The English Electric Canberra is a British first-generation jet-powered medium bomber..."*) overlap heavily ($\cos=0.775$). Pruning `5` at $\lambda=0.5$ removes the defining sentence needed for the question.

2. **Multi-Hop Bridging & Entity-Sharing Pairs (Cause C1):**
   - **Q29 (`5a828c8355429966c78a6a50`):** *Henry J. Kaiser* (`11`) states his shipbuilding epithet; *Kaiser Ventures* (`8`, $\cos=0.778$) states that he founded the company. Both are required, yet their shared `"Kaiser"` / `"shipbuilding"` vocabulary triggers redundancy pruning at $\lambda \ge 0.25$.
   - **Q25 (`5ae22b8d554299234fd0440f`):** *Kasper Schmeichel* (`10`) links Kasper to his father, and *Peter Schmeichel* (`3`, $\cos=0.639$) gives the 1992 IFFHS award.
   - **Q44 (`5ab2d3df554299194fa9352c`):** *Giuseppe Arimondi* (`19`) gives the battle name (Adwa), while *Battle of Adwa* (`15`, $\cos=0.643$ with `19`, $0.712$ with `3`) gives the outcome (*sovereignty*).
   - **Q30 (`5a8a3e745542996c9b8d5e70`):** *Arena of Khazan* (`15`) and *Tunnels & Trolls: Crusaders of Khazan* (`16`, $\cos=0.699$) provide the two complementary book links.
   - **Q1 (`5a8b57f25542995d1e6f1371`) & Q15 (`5ab6d09255429954757d337d`):** Gold biographies (*Ed Wood* `7`, *Alex Ferguson* `13`) share high similarity ($\cos \in [0.61, 0.80]$) with top-ranked related-film or same-club distractors (`1`/`12` in Q1; `5`/`12` in Q15).

---

## 4. Cases Where `GREEDY_AEOS` and `EXACT_AEOS` Select Different Evidence Sets

In [lambda_sensitivity_50.json](file:///c:/Users/desai/OneDrive/Documents/ChatGPT/AERO%20project/experiments/evaluation/lambda_sensitivity_50.json), Greedy and Exact differ on **3/50** ($\lambda=0.0$), **2/50** ($\lambda=0.1$), **9/50** ($\lambda=0.25$), and **8/50** ($\lambda=0.5$). At the main configuration ($\lambda=0.25$, $B=240$), all 9 divergences fall into three structural patterns:

| Q# | `example_id` | `GREEDY_AEOS` ($U$) | `EXACT_AEOS` ($U$) | $\Delta U$ | EvR (`G` vs `E`) | Cause & Mechanism |
| :---: | :--- | :--- | :--- | :---: | :---: | :--- |
| **Q5** | `5a8e3ea95542995a26add48d` | `[18, 16, 5]` (231w, `1.2916`) | `[18, 17, 5, 3]` (223w, `1.4303`) | `+0.1387` | `0.500` vs `0.500` | **C4 (Knapsack):** Greedy takes 80w `16` early, blocking `[17 (27w), 3 (45w)]` pair. |
| **Q10** | `5a8db19d5542994ba4e3dd00` | `[9, 1, 8, 3]` (204w, `1.0411`) | `[9, 8, 3, 2]` (204w, `1.0443`) | `+0.0032` | `0.500` vs `0.500` | **C4 (Pairwise):** Exact swaps `1` (`80w`) for `2` (`80w`), slightly reducing pairwise redundancy. |
| **Q14** | `5ab56e32554299637185c594` | `[7, 5, 11]` (221w, `1.4001`) | `[7, 5, 4, 12]` (237w, `1.5316`) | `+0.1315` | `1.000` vs `1.000` | **C4 (Knapsack):** Greedy takes 80w `11`, whereas Exact packs `[4 (72w), 12 (24w)]`. |
| **Q21** | `5ae7a8175542993210983ed8` | `[12, 7, 14, 8]` (184w, `1.7381`) | `[12, 7, 8, 2]` (216w, `1.7412`) | `+0.0031` | `1.000` vs `1.000` | **C4, C5:** Exact swaps `14` (`48w`) for higher-scoring `2` (`80w`); in LLM eval, Greedy answered `"Pedro Rodríguez"` (EM=1) while Exact answered `"Eduardo Troconis"` (EM=0). |
| **Q24** | `5ae2070a5542994d89d5b313` | `[1, 13, 11, 14]` (231w, `0.8427`) | `[1, 13, 10, 14]` (176w, `0.8689`) | `+0.0262` | `0.500` vs **`1.000`** | **C4:** Greedy picks 80w `11` before `10` (`25w`), losing the *Badly Drawn Boy* gold chunk; Exact recovers `10`. |
| **Q26** | `5a722b8655429971e9dc9329` | `[12, 10, 11, 9]` (205w, `1.4724`) | `[12, 10, 1, 9]` (185w, `1.4898`) | `+0.0174` | `0.500` vs `0.500` | **C4:** Greedy takes 60w `11`; Exact swaps for less-redundant 40w `1` (*Nancy Sinatra*). |
| **Q32** | `5ae4a3265542995ad6573de5` | `[2, 1, 6, 5]` (237w, `1.3750`) | `[2, 1, 13, 5]` (227w, `1.4604`) | `+0.0854` | **`1.000`** vs `0.500` | **C5:** Exact replaces gold *Buck-Tick* (`6`, 80w) with *Skyscraper National Park* (`13`, 70w) for lower redundancy; Greedy gets EM=1.0 (`"Fujioka, Gunma"`), Exact gets `"Unknown"`. |
| **Q33** | `5ae0361155429925eb1afc2c` | `[13, 5, 1, 2]` (233w, `1.6199`) | `[13, 10, 1, 2]` (224w, `1.6281`) | `+0.0082` | `0.500` vs `0.500` | **C4:** Greedy picks `5` (`75w`); Exact swaps for `10` (`66w`) with slightly lower pairwise penalty. |
| **Q40** | `5a7571135542992d0ec05f98` | `[17, 4, 7, 6]` (181w, `1.5979`) | `[17, 6, 4, 8]` (138w, `1.6055`) | `+0.0076` | `0.500` vs `0.500` | **C4:** Exact replaces 80w `7` with 37w `8` (`+0.0076` $U$, `-43w`); in LLM eval, Exact gets EM=1.0 (`"New York City"`), Greedy gets `"Columbia"`. |

*(Additional divergences at $\lambda = 0.0, 0.1, 0.5$: `Q22` at $\lambda=0.0$ [knapsack: `[11, 7, 6]` vs `[11, 7, 17, 2]`], `Q29` at $\lambda=0.0, 0.1, 0.5$, `Q13` at $\lambda=0.1$, and `Q3`, `Q34`, `Q42`, `Q49`, `Q50` at $\lambda=0.5$.)*

---

## Summary Takeaways

1. **Why fixed embedding-similarity pruning hurts multi-hop recall:** `C1` (entity/topic similarity across distinct hop articles) and `C2` (adjacent 80-word overlapping chunks of the same article) account for **all 6** `GREEDY_AEOS` losses vs. `BUDGET_MATCHED` at $\lambda=0.25$ and nearly all `λ = 0.1 -> 0.5` recall drops.
2. **Greedy vs. Exact gap is real but small in $U(S)$:** At $\lambda=0.25$, `GREEDY_AEOS` matches `EXACT_AEOS` on `41/50` questions (`82%`) with average utility gap `0.00842`. Where they differ, `EXACT_AEOS` can improve packing (`Q24`, `Q40`) or inadvertently drop a higher-similarity gold hop (`Q32`, `Q34`, `Q49`) because cosine diversity is not directly aligned with multi-hop evidence necessity.
