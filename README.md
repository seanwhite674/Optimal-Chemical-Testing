# Adaptive Sequential Testing with Local Chemical Context for Hazard Identification

> Repository for my dissertation completed as part of my M.Sc. in Mathematical Modelling and Scientific Computing at the University of Oxford, in which I received a **Distinction**.

📄 **[Read the full thesis (PDF)](https://seanwhite674.github.io/docs/optimal-chemical-testing-thesis.pdf)**

Assessing whether a new chemical is hazardous cannot rely on direct human testing, so safety teams combine costly laboratory assays (New Approach Methodologies, NAMs) using fixed decision checklists such as OECD Guideline 497. This project replaces those rigid rules with a probabilistic sequential framework that adapts to each individual chemical — deciding **which lab test to run next**, **when there is enough evidence to stop**, and **which uncertain cases to flag for human review**. Evaluated on $N = 167$ skin-sensitisation chemicals under leak-free nested leave-one-out cross-validation, the model outperforms regulatory baselines in both accuracy and safety while running fewer than two tests per chemical on average.

---

## At a Glance

| Capability | Baseline | This Framework | Headline Result |
|---|---|---|---|
| **Adaptive testing** | Fixed OECD rules (`2-of-3`, `KE3/1`) | Local-context read-across (`1.70` avg. tests) | **85.0% accuracy** vs. 79.6% best OECD; **6 false negatives** vs. 22–35 |
| **Targeted review** | Binary label only (no uncertainty) | Stopping-belief entropy ranking | Reviewing top **30%** most uncertain leaves only **4 errors** unflagged (**AUC = 0.845**) |
| **Look-ahead planning** | Greedy 1-step information gain | Exact Bellman dynamic programming | **85.6% accuracy** (`0.094` Brier); shifts first test choice for **56.3%** of chemicals |

---

## Visual Walkthrough

### 1. Local Chemical Context: Plausibility vs. Reliability

Traditional read-across trusts a similar historical chemical's lab tests equally across the board. Our model separates **analogue plausibility** (how close a historical chemical is to the candidate, $w_i^{(k)}$) from **test reliability** (how consistently that chemical's neighbours agree on assay $t$, $a_{i,t}^{(k)}$), scaled by effective neighbourhood support $\nu_i^{(k)}$ and an activity-cliff tolerance $g_\eta$:

$$
\rho_{i,t}^{(k)} = \rho_0 \, \nu_i^{(k)} \, g_\eta\!\bigl(2 a_{i,t}^{(k)} - 1\bigr).
$$

When a similar chemical gives a locally unusual test result, that specific assay is down-weighted without discarding the chemical as a useful neighbour.

![Toy local transfer diagram](assets/toy_local_transfer.png)

> Synthetic example (`notebooks/toy_example.ipynb`): analogues $i_1$ and $i_2$ are equally plausible neighbours of candidate $\ast$, yet their local neighbourhoods disagree on NAM A (down-weighted) and agree on NAM B (kept). As a result, the global and local models choose different first tests.

### 2. Making Use of Richer Chemical Information

We compare three levels of prior chemical knowledge — no chemistry (NAM-only), molecular fingerprints, and full endpoint-specific alerts — across Global, NAM-level, and Local transfer models.

![Chemical information ladder interaction](assets/chemical_info_interaction.png)

> Only the local transfer model improves monotonically as richer chemical information is added (Brier score `0.122 → 0.111 → 0.100`), while sharply cutting the average number of tests needed (`2.99 → 2.14 → 1.70`).

### 3. Uncertainty-Based Selective Review

Unlike fixed pass/fail checklists, a probabilistic belief tells you when the model stopped *uncertain* — making it easy to send the riskiest predictions for follow-up review when budgets are limited.

![Uncertainty review curve](assets/uncertainty_review.png)

> Ranking chemicals by stopping uncertainty $H(\mathrm{Bern}(p_k))$: reviewing the **30% most uncertain predictions** under the local model leaves only **4 errors** outside the review set (compared with 9 for Global and 14 for NAM-level).

![Stopping entropy distribution](assets/stopping_entropy.png)

> Errors consistently carry higher stopping uncertainty than correct predictions under the local model, achieving the strongest error separation (**AUC = 0.845** vs. `0.793` Global and `0.662` NAM-level).

### 4. Greedy Testing vs. Exact Look-Ahead Planning

A greedy (myopic) policy always picks the single test with the largest immediate expected information gain. An exact Bellman dynamic programming policy looks ahead over the full remaining decision tree — sometimes choosing a less dramatic first test that leads to more informative follow-up states.

![Myopic vs Bellman comparison on Chemical 33](assets/myopic_vs_bellman.png)

> On an ambiguous chemical, greedy testing picks NAM2 for its immediate jump, even though every branch still needs further tests. Exact look-ahead picks NAM3 because its most likely outcome reaches a confident stopping state directly.

---

## Repository Structure

```text
.
├── src/            # Core read-across models, Bellman DP solver, nested LOO CV & diagnostics
├── notebooks/      # Synthetic demo + curated figure scripts (outputs stripped)
├── assets/         # Rendered thesis figures used in this README
├── docs/           # Compiled thesis PDF
├── results/        # Privacy-safe aggregate nested-LOO metrics (summary.json)
├── Thesis/         # Full Oxford M.Sc. thesis LaTeX source & full benchmark tables
└── requirements.txt
```

---

## Quickstart & Data Note

The skin-sensitisation dataset (`Lhasa_data.xlsx`, `Lhasa_data_groups.xlsx`) is proprietary data from **Lhasa Limited** and is excluded from this repository, along with all per-chemical experiment outputs.

- **Try the self-contained synthetic demo (no data needed):** open [`notebooks/toy_example.ipynb`](notebooks/toy_example.ipynb).
- **Install dependencies:**
  ```bash
  pip install -r requirements.txt
  ```
- **Re-run experiments** (with local data placed at repo root): see `src/verify.py`, `src/run_nested.py`, and `src/run_bellman_nested.py`.
- **Metrics & full write-up:** aggregate numbers are in [`results/summary.json`](results/summary.json), and the complete Oxford M.Sc. thesis is in [`Thesis/main.tex`](Thesis/main.tex).
