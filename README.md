# Adaptive Sequential Testing with Local Chemical Context for Hazard Identification

**Seán White** — M.Sc. in Mathematical Modelling and Scientific Computing, University of Oxford (Distinction, 70%) · PhD in Machine Learning, Imperial College London

A **Bayesian sequential experimental design** and **non-parametric local transfer** framework for binary hazard identification under costly, imperfect observations. Applied to chemical skin sensitisation ($N = 167$ chemicals, three in vitro/in chemico assays), the model replaces fixed regulatory decision trees with an adaptive posterior over historical analogues that decides **which test to acquire next**, **how strongly each analogue's outcome transfers**, and **when to stop or escalate for review**.

---

## Key Contributions

- **Separating analogue plausibility from local transferability.** Extends case-guided Bayesian read-across by assigning each historical analogue both a posterior plausibility weight $w_i^{(k)}$ and an analogue- and assay-specific transfer strength $\rho_{i,t}^{(k)}$ derived from effective-sample-size-scaled ($n_{\mathrm{eff}}$) local neighbourhood concordance.
- **Myopic vs. exact non-myopic sequential planning.** Compares one-step expected KL information gain (with a KL stopping rule) against **exact finite-horizon Bellman dynamic programming** using an entropy terminal reward and matched state-dependent acquisition cost, proving exact one-step equivalence.
- **Uncertainty-aware selective review.** Uses the stopping-belief binary entropy $H(\mathrm{Bern}(p_k))$ to rank ambiguous predictions for post-classification escalation — a capability deterministic rule-based approaches lack.
- **Leak-free nested leave-one-out validation.** Evaluates every model and policy with **nested LOO cross-validation** ($167$ outer folds $\times$ inner LOO hyperparameter tuning with strict analogue-library isolation), explicitly quantifying grid-search selection optimism.

---

## Headline Results

All read-across metrics are **pooled out-of-fold** under nested leave-one-out CV ($N = 167$, binary endpoint, three available assays: DPRA, KeratinoSens, h-CLAT; minimum 1 assay acquired).

### Overall Performance — Endpoint Prior (Myopic Policy)

| Group | Method | Accuracy | Avg. Assays | FP | FN | Brier ↓ | Cross-Entropy ↓ |
|---|---|---:|---:|---:|---:|---:|---:|
| Read-across | Global ($\rho$) | 0.832 | 1.671 | 21 | 7 | 0.120 | 0.391 |
| Read-across | NAM-level ($\rho_t$) | 0.808 | 1.563 | 22 | 10 | 0.151 | 0.671 |
| Read-across | **Local** ($\rho_{i,t}^{(k)}$, $n_{\mathrm{eff}}$-scaled) | **0.850** | 1.695 | 19 | **6** | **0.100** | **0.327** |
| OECD defined | 2-of-3 rule | 0.760 | 2.327 | **5** | 35 | — | — |
| OECD defined | KE3/1 rule | 0.796 | **1.407** | 12 | 22 | — | — |

- Compared with the best OECD defined approach (KE3/1, `0.796` accuracy), the local transfer model gains **+5.4 percentage points** in accuracy while reducing false negatives from `22` to `6` and requiring fewer than `2` assays per chemical on average.
- Although NAM-level ($\rho_t$) and Local ($\rho_{i,t}^{(k)}$) tune the same number of transfer hyperparameters, only the local context formulation outperforms the global baseline — confirming the gain comes from **structural inductive bias**, not extra capacity.

### Myopic EIG vs. Exact Bellman DP (Local Transfer Model)

| Policy | Accuracy | Avg. Assays | FP | FN | Brier ↓ | Cross-Entropy ↓ |
|---|---:|---:|---:|---:|---:|---:|
| Myopic (1-step EIG + KL stop) | 0.850 | **1.695** | 19 | **6** | 0.100 | 0.327 |
| **Non-myopic (exact Bellman DP)** | **0.856** | 2.180 | **15** | 9 | **0.094** | **0.308** |

- Exact look-ahead yields a modest aggregate gain (`+0.006` accuracy, `-0.006` Brier, `-0.019` cross-entropy), yet shifts the **initial assay choice for 56.3% of chemicals** by valuing successor states where subsequent outcomes transfer more reliably.

---

## Methodology

### 1. Probabilistic Read-Across Belief Model

Let $H \in \lbrace 1,\dots,N \rbrace$ be a latent historical analogue with descriptor vector $\mathbf{b}_i$, observed assay profile $\mathbf{y}_i \in \lbrace 0,1 \rbrace^{\lvert\mathcal{T}\rvert}$, and binary hazard label $z_i \in \lbrace 0,1 \rbrace$. Given a candidate $\mathbf{b}^\ast$ and a non-negative chemical compatibility kernel $\mathcal{K}_{\mathrm{chem}}$ (combining Tanimoto fingerprint distance with structural-alert and mechanistic indicators), the prior analogue distribution is

$$
w_i^{(0)} = \mathbb{P}(H = i \mid s_0) = \frac{\mathcal{K}_{\mathrm{chem}}(\mathbf{b}^\ast, \mathbf{b}_i)}{\sum_{j=1}^{N} \mathcal{K}_{\mathrm{chem}}(\mathbf{b}^\ast, \mathbf{b}_j)}, \qquad p_0 = \mathbb{P}(Z^\ast = 1 \mid s_0) = \sum_{i=1}^{N} w_i^{(0)} z_i.
$$

When assay $t \in \mathcal{U}_k$ is observed with outcome $y_t^\ast \in \lbrace 0,1 \rbrace$, analogue weights update via Bayes' rule using a Bernoulli transfer likelihood parameterised by transfer strength $\rho$:

$$
\mathbb{P}(Y_t^\ast = y \mid H = i, t, s_k) = \frac{\exp\!\left(-\frac{\rho}{2}(y - y_{i,t})^2\right)}{\sum_{\bar{y} \in \lbrace 0,1 \rbrace} \exp\!\left(-\frac{\rho}{2}(\bar{y} - y_{i,t})^2\right)}.
$$

### 2. Local Chemical Context & Support-Scaled Transfer ($\rho_{i,t}^{(k)}$)

Rather than sharing a global $\rho$ across all analogues, each analogue $i$ defines a local neighbourhood $\boldsymbol{\kappa}_i^{(k)}$ over $j \neq i$, seeded from $\mathcal{K}_{\mathrm{chem}}(\mathbf{b}_i, \mathbf{b}_j)$ and sharpened on the *selected* assays (independent of the candidate's realised outcome):

$$
\kappa_{i,j}^{(k+1)} \propto \kappa_{i,j}^{(k)} \exp\!\left(-\lambda_P (y_{i,t} - y_{j,t})^2\right).
$$

For each unobserved assay $t$, weighted local concordance, effective-sample-size support ($\tau = 5$), and activity-cliff tolerance $g_\eta(x) = x$ for $x \ge 0$ and $\eta x$ for $x < 0$ combine to yield:

$$
a_{i,t}^{(k)} = \sum_{j \neq i} \kappa_{i,j}^{(k)} \mathbf{1}\lbrace y_{j,t} = y_{i,t} \rbrace, \qquad \nu_i^{(k)} = \frac{n_{\mathrm{eff},i}^{(k)} - 1}{n_{\mathrm{eff},i}^{(k)} - 1 + \tau}, \qquad n_{\mathrm{eff},i}^{(k)} = \frac{1}{\sum_{j \neq i} \bigl(\kappa_{i,j}^{(k)}\bigr)^2},
$$

$$
\rho_{i,t}^{(k)} = \rho_0 \, \nu_i^{(k)} \, g_\eta\!\bigl(2 a_{i,t}^{(k)} - 1\bigr).
$$

This down-weights locally atypical ("activity-cliff") assay responses without discarding the underlying analogue as a plausible chemical neighbour.

### 3. Adaptive Acquisition: Myopic EIG vs. Exact Bellman DP

- **Myopic policy:** Selects $t^\ast = \arg\max_{t \in \mathcal{U}_k} \mathrm{EIG}(t \mid s_k)$ where $\mathrm{EIG}$ is expected Bernoulli KL divergence between posterior and prior toxicity belief, stopping when $\max_t \mathrm{EIG}(t \mid s_k) < D_{\mathrm{KL}}(\mathrm{Bern}(q_\gamma) \,\Vert\, \mathrm{Bern}(p_k))$ with $q_\gamma = \theta + \gamma(p_k - \theta)$ ($\gamma = 0.85, \theta = 0.5$).
- **Non-myopic policy:** Solves the exact finite-horizon Bellman recursion over the remaining assay subsets with terminal reward $R(s_k, \mathrm{Stop}) = -H(Z^\ast \mid s_k)$ and state-dependent acquisition cost $R(s_k, t) = -D_{\mathrm{KL}}(\mathrm{Bern}(q_\gamma) \,\Vert\, \mathrm{Bern}(p_k))$. Truncating the recursion at depth 1 recovers the myopic KL stopping rule exactly.

### 4. Nested Leave-One-Out Evaluation

For each outer fold ($K = 167$), hyperparameters are tuned strictly on the remaining $166$ training chemicals via inner LOO whose analogue library excludes both the inner candidate and the held-out chemical ($165$ analogues). Selection optimism (pooled nested Brier minus full-panel LOO-tuned Brier) is `+0.008` for the local greedy model (`1,440` settings) and `+0.005` for the local Bellman model (`1,440` settings).

---

## Visual Results

### Separating Analogue Plausibility from Local Transferability

![Toy local transfer diagram](assets/toy_local_transfer.png)

> Synthetic illustration (`notebooks/toy_example.ipynb`): analogues $i_1$ and $i_2$ are equally plausible neighbours of candidate $\ast$, yet local neighbourhoods reveal opposite concordance on NAM A (activity cliff, down-weighted) versus NAM B (consistent, retained). The global and local models therefore select different first assays.

### Interaction Between Chemical Information and Model Structure

![Chemical information ladder interaction](assets/chemical_info_interaction.png)

> Effect of progressively adding candidate-specific chemical information (NAM-only → Fingerprint → Endpoint) under nested LOO CV. The local transfer model is the **only** formulation whose Brier score improves monotonically (`0.122 → 0.111 → 0.100`) while sharply reducing testing burden (`2.99 → 2.14 → 1.70` assays).

### Uncertainty-Based Selective Review

![Uncertainty review curve](assets/uncertainty_review.png)

> Ranking predictions by stopping-belief entropy $H(\mathrm{Bern}(p_k))$ for post-classification review. Flagging the **30% most uncertain predictions** under the local model leaves only **4 errors** outside the review set (vs. 9 for Global and 14 for NAM-level).

![Stopping entropy distribution](assets/stopping_entropy.png)

> Stopping-belief entropy by outcome class (TP, TN, FP, FN) and Mann-Whitney AUC measuring error separation. Local transfer achieves the strongest separation (**AUC = 0.845**) vs. Global (`0.793`) and NAM-level (`0.662`).

### Myopic vs. Non-Myopic Look-Ahead on an Ambiguous Case

![Myopic vs Bellman comparison on Chemical 33](assets/myopic_vs_bellman.png)

> Case study comparing one-step EIG (left) against exact Bellman look-ahead $V(s_1^{(t,y)})$ and action values (right) for an ambiguous chemical. Although NAM2 maximizes immediate EIG, its successor states still require further testing; exact DP prefers NAM3 because its likely outcome leads directly to a high-value stopping state.

---

## Repository Structure

```text
.
├── src/
│   ├── case_based.py           # Fingerprints, Tanimoto similarity, Bernoulli KL, stopping rules
│   ├── data.py                 # Isolated spreadsheet I/O and Context dataclass
│   ├── models.py               # Read-across belief models (global, NAM-level, local)
│   ├── full_chem.py            # Support-scaled (n_eff) local transfer link
│   ├── fingerprint_only.py     # Fingerprint-only ablation prior
│   ├── bellman.py              # Exact finite-horizon Bellman DP solver
│   ├── bellman_myopic.py       # One-step lookahead comparator (equivalence checks)
│   ├── grids.py                # Hyperparameter search grids
│   ├── nested.py               # Policy-agnostic nested LOO CV engine
│   ├── bellman_nested.py       # Nested LOO CV engine for Bellman DP
│   ├── run_nested.py           # Parallel CLI runner (greedy nested LOO)
│   ├── run_bellman_nested.py   # Parallel CLI runner (Bellman nested LOO)
│   ├── tuned.py                # Reference tuned settings & verification harness
│   ├── verify.py               # Mathematical & invariance self-checks
│   ├── diagnostics.py          # Replay traces, OECD 2-of-3, entropy & review helpers
│   └── thesis_style.py         # Publication plotting style
├── notebooks/
│   ├── toy_example.ipynb                # Self-contained synthetic demonstration
│   ├── effect_of_local_transfer.ipynb   # Local vs global/NAM-level figure scripts
│   ├── full_chem_thesis_figures.ipynb   # Endpoint-prior nested-LOO figure scripts
│   ├── chemical_info_comparison.ipynb   # Information-ladder comparison scripts
│   └── myopic_vs_nonmyopic.ipynb        # Myopic vs Bellman DP comparison scripts
├── assets/                     # Rendered PNG figures used in this README
├── results/
│   └── summary.json            # Privacy-safe aggregate nested-LOO metrics
├── Thesis/                     # Full Oxford M.Sc. thesis LaTeX source & vector figures
└── requirements.txt
```

---

## Reproducibility & Data Confidentiality

The skin-sensitisation benchmark dataset (`Lhasa_data.xlsx`, `Lhasa_data_groups.xlsx`) is proprietary industry-partner data provided by **Lhasa Limited** and is **excluded** from this repository, along with all binary/per-chemical experiment outputs (`.pkl`, `.npz`, `.npy`, `.csv`) and notebook cell outputs.

- **Self-contained synthetic demo (no data required):** open and run `notebooks/toy_example.ipynb`.
- **Setup:**
  ```bash
  pip install -r requirements.txt
  ```
- **Re-running nested LOO experiments (with local Lhasa data at repo root):**
  ```bash
  # Self-checks & mathematical invariants
  python src/verify.py

  # Greedy local transfer model (167 outer LOO folds x 1,440 inner settings)
  python src/run_nested.py --grid full --eta-scale neff_full --tau 5 --workers 32 --threads 1 --resume

  # Exact Bellman DP with entropy reward & matched state-dependent KL cost
  python src/run_bellman_nested.py --loo --grid wide --models rho_it \
      --eta-scale neff_full --tau 5 --reward entropy --workers 32 --threads 1 --resume
  ```
- **Aggregate metrics:** All headline numbers reported above are stored in [`results/summary.json`](results/summary.json).
- **Full thesis:** The complete LaTeX source is in [`Thesis/`](Thesis/) (entry point [`Thesis/main.tex`](Thesis/main.tex)).
