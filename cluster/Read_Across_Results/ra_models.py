"""
ra_models.py -- the shared engine for the read-across prior comparison (thesis section 1.1).

Section 1.1 asks ONE question: what does a chemically-informed read-across prior buy over a uniform
one? So both models run the SAME sequential engine with the SAME scalar reliability rho, and the ONLY
thing that differs is the prior over the latent analogue index:

  uniform      w0_i ~ 1/N                          rho_t = RHO  (tuned)
  chem_prior   w0_i ~ exp(-lf d_i + lc phi_i)      rho_t = RHO  (tuned)

Because rho is a tuned scalar in both, nothing in this folder needs the rho rules of the later
models (neighbourhood consistency, per-class, per-analogue) -- and there is no Youden J anywhere.

Hidden state is a latent analogue index H in {1..N}, one per historical chemical. The case-agreement
likelihood for a candidate assay t is

  P(Y_t* = 1 | H = i) = sigma(rho/2)      if y_{i,t} = 1
                      = 1 - sigma(rho/2)  otherwise

weights update by Bayes on the observed outcome, and the toxicity belief is read off as

  P(Z* = 1 | s_k) = sum_i z_i w_i^k .

Assays are chosen greedily by expected-KL information gain and stopped by the KL rule; tuning is
leave-one-out Brier ascending, accuracy descending.

This folder is self-contained: it imports only `src_case_based` from the repo root (the shared
fingerprint / Tanimoto / KL primitives) and reaches into no sibling folder. `verify(ctx)` asserts that
it reproduces the published leave-one-out numbers of `Case_Guided_Results` for both models, so the
port is checkable rather than assumed.
"""
import os, sys, json
import numpy as np
import pandas as pd
from dataclasses import dataclass, replace, asdict, fields

# the repo root holds the data and the shared primitives
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
from src_case_based import (parse_fingerprint, tanimoto, kl_bernoulli,
                           stopping_threshold, load_mechanism_groups)

TEST_COLS = ["NAM1", "NAM2", "NAM3"]   # the three assays
Z_COL     = "Animal"                    # toxicity label z
FP_COL    = "Fingerprint"               # binary molecular fingerprint x


# ==================================================================================================
# Hyperparameters
# ==================================================================================================
@dataclass(frozen=True)
class Params:
    LAMBDA_F:  float = 5.0    # prior: weight on fingerprint (Tanimoto) distance      [chem_prior only]
    LAMBDA_C:  float = 4.0    # prior: strength of the mechanistic boost              [chem_prior only]
    ALPHA:     float = 0.1    # prior: shared-mechanism weight relative to same-alert [chem_prior only]
    N_MIN:     int   = 6      # prior: min alert-group size for the full same-alert boost
    RHO:       float = 2.0    # scalar case-agreement reliability (both models)
    GAMMA:     float = 0.85   # KL stopping rule (1.0 = run every assay; < 1 stops earlier)
    THETA:     float = 0.5    # decision threshold for the toxicity call
    MIN_TESTS: int   = 1      # run at least this many assays before stopping can fire


# ==================================================================================================
# Data / context
# ==================================================================================================
@dataclass
class Context:
    data: pd.DataFrame
    fingerprints: np.ndarray
    alerts: list
    class_sets: list
    N: int
    z_full: np.ndarray        # hard toxicity labels z_i
    Tdist: np.ndarray         # N x N Tanimoto distance d_ij = 1 - T(x_i, x_j)
    same_alert: np.ndarray    # N x N bool: same alert number
    shared_cls: np.ndarray    # N x N bool: share >= 1 mechanism token
    alert_size: np.ndarray    # per row: number of chemicals bearing that alert (incl. self)
    Y: dict                   # {assay: int array of 0/1 outcomes over all rows}


def load_context(data_path=None, groups_path=None, sheet="Masked data", groups_sheet="default_1"):
    data_path   = data_path   or os.path.join(ROOT, "Lhasa_data.xlsx")
    groups_path = groups_path or os.path.join(ROOT, "Lhasa_data_groups.xlsx")

    raw  = pd.read_excel(data_path, sheet_name=sheet)
    data = raw.dropna(subset=TEST_COLS + [Z_COL]).reset_index(drop=True)
    fingerprints = np.array([parse_fingerprint(s) for s in data[FP_COL]])
    N = len(data)

    alerts, class_sets = load_mechanism_groups(groups_path, data["ID"].tolist(), sheet_name=groups_sheet)
    z_full = np.array([int(data.loc[i, Z_COL]) for i in range(N)])

    Tdist = np.array([[1 - tanimoto(fingerprints[i], fingerprints[j]) for j in range(N)]
                      for i in range(N)])
    same_alert = np.zeros((N, N), dtype=bool)
    shared_cls = np.zeros((N, N), dtype=bool)
    for i in range(N):
        ai = alerts[i]
        for j in range(N):
            same_alert[i, j] = (ai is not None) and (alerts[j] == ai)
            shared_cls[i, j] = bool(class_sets[i] & class_sets[j])
    alert_size = same_alert.sum(1)
    Y = {t: data[t].to_numpy().astype(int) for t in TEST_COLS}
    return Context(data, fingerprints, alerts, class_sets, N, z_full,
                   Tdist, same_alert, shared_cls, alert_size, Y)


# ==================================================================================================
# Case-agreement likelihood: P(Y_t* = 1 | H = i) for every historical chemical
# ==================================================================================================
def sigma(y_vec, rho):
    s = 1.0 / (1.0 + np.exp(-rho / 2.0))
    return np.where(y_vec == 1, s, 1.0 - s)


# ==================================================================================================
# The two priors -- normalised weights w0 over the historical rows `hist` (candidate excluded)
# ==================================================================================================
def prior_uniform(ctx, cand, hist, P):
    """w0_i = 1/|hist|. Note it does not read `cand` at all -- which is the whole point of section
    1.1's mechanism argument (see ra_prior_compare.selection_dependence)."""
    w = np.ones(len(hist))
    return w / w.sum()


def prior_tanimoto_mech(ctx, cand, hist, P):
    """w0_i ~ exp(-lf d_i + lc phi_i), with phi the n_min-gated hierarchical-backoff boost:
         phi = 1      same alert AND that alert has >= N_MIN members
             = ALPHA  shares a broader mechanism (incl. same alert but < N_MIN)
             = 0      otherwise
    """
    same   = ctx.same_alert[cand, hist]
    shared = ctx.shared_cls[cand, hist]
    strong = same & (ctx.alert_size[cand] >= P.N_MIN)
    mech   = same | shared
    phi    = strong + P.ALPHA * (mech & ~strong)
    w = np.exp(-P.LAMBDA_F * ctx.Tdist[cand, hist] + P.LAMBDA_C * phi)
    return w / w.sum()


# ==================================================================================================
# Model registry
# ==================================================================================================
@dataclass(frozen=True)
class ModelSpec:
    name: str
    prior: object            # prior(ctx, cand, hist, P) -> w0
    tune: tuple              # the hyperparameters this model grid-searches

# A nested ladder of priors. All three chemical priors are the SAME function -- the reductions are
# obtained by zeroing a parameter, not by writing new code:
#
#   LAMBDA_C = 0  ->  the mechanistic boost vanishes entirely: w0_i ~ exp(-lf d_i), pure structure
#   ALPHA    = 0  ->  phi in {0, 1}: the n_min-gated same-alert boost only, no broader-mechanism tier
#
# so each rung adds exactly one tunable parameter, and the question for each is whether it earns that
# parameter once the selection bias of the larger search is charged for (see ra_holdout).
MODELS = {
    "uniform":         ModelSpec("uniform",         prior_uniform,       ("RHO",)),
    "tanimoto":        ModelSpec("tanimoto",        prior_tanimoto_mech, ("LAMBDA_F", "RHO")),
    "tanimoto_alert":  ModelSpec("tanimoto_alert",  prior_tanimoto_mech,
                                 ("LAMBDA_F", "LAMBDA_C", "RHO")),
    "chem_prior":      ModelSpec("chem_prior",      prior_tanimoto_mech,
                                 ("LAMBDA_F", "LAMBDA_C", "ALPHA", "RHO")),
}

# the parameters each rung holds at zero (its base_P must set these, or it is not that model)
FIXED = {"uniform":        {},
         "tanimoto":       {"LAMBDA_C": 0.0, "ALPHA": 0.0},
         "tanimoto_alert": {"ALPHA": 0.0},
         "chem_prior":     {}}


def base_params(model, **kw):
    """`Params` for a rung of the ladder, with that rung's zeroed parameters applied."""
    return Params(**{**FIXED[model], **kw})


# ==================================================================================================
# The engine: greedy max expected-KL assay choice + KL stopping
# ==================================================================================================
def gains_at(w, z_hist, remaining, Yloc, P):
    """Expected-KL information gain of each remaining assay at the given weights.

      P(Y_t = 1 | s_k) = sum_i w_i L_i ,   IG_t = sum_v P(Y_t = v) D_KL( p(v) || p_k )

    Module level so the diagnostics compute IG the same way the rollout does."""
    p_k = float(w @ z_hist)
    g = {}
    for t in remaining:
        l1 = sigma(Yloc[t], P.RHO); l0 = 1.0 - l1
        P1 = float(l1 @ w); P0 = float(l0 @ w)                    # P(Y_t=1), P(Y_t=0); sum to 1
        r1 = w * l1; r0 = w * l0
        s1, s0 = r1.sum(), r0.sum()
        pz1 = float(r1 @ z_hist) / s1 if s1 > 0 else p_k
        pz0 = float(r0 @ z_hist) / s0 if s0 > 0 else p_k
        g[t] = P1 * kl_bernoulli(pz1, p_k) + P0 * kl_bernoulli(pz0, p_k)
    return g, p_k


def rollout(ctx, cand, hist, w0, z_hist, P, gamma, min_tests, force_all=False):
    """One candidate, start to finish: pick the highest-IG assay, stop if it cannot clear the KL
    threshold, otherwise observe the real outcome and reweight."""
    Yloc = {t: ctx.Y[t][hist] for t in TEST_COLS}
    w = w0.copy()
    remaining, n = list(TEST_COLS), 0
    tests_run, outs = {}, []
    traj = [float(w @ z_hist)]; traj_w = [w.copy()]
    while remaining:
        g, p_k = gains_at(w, z_hist, remaining, Yloc, P)
        best = max(remaining, key=lambda t: g[t])
        if not force_all and n >= min_tests and g[best] < stopping_threshold(p_k, gamma, P.THETA):
            break
        v = int(ctx.Y[best][cand])                                # observe the real outcome
        l1 = sigma(Yloc[best], P.RHO)
        w = w * (l1 if v == 1 else (1.0 - l1))
        s = w.sum()
        assert s > 0.0, f"analogue weight annihilated by {best}={v} (candidate {cand})"
        w = w / s
        remaining.remove(best); n += 1
        tests_run[best] = v; outs.append(v)
        traj.append(float(w @ z_hist)); traj_w.append(w.copy())
    return {"post": float(w @ z_hist), "n_tests": n, "w_final": w,
            "tests_run": tests_run, "outs": outs, "traj": traj, "traj_w": traj_w,
            "eig0": max(gains_at(w0, z_hist, list(TEST_COLS), Yloc, P)[0].values())}


# ==================================================================================================
# Leave-one-out + Brier-first grid search
# ==================================================================================================
def leave_one_out(ctx, spec, P, collect=False):
    """Every chemical held out in turn, scored against the other N-1. `collect=True` also runs the
    forced-all rollout and returns the full diagnostics Bundle."""
    N = ctx.N
    post_stop = np.empty(N); n_tests = np.empty(N, dtype=int)
    if collect:
        prior_p = np.empty(N); post_all = np.empty(N)
        ESS = np.empty(N); ess_stop = np.empty(N); ess_all = np.empty(N)
        maxw = np.empty(N); eig0 = np.empty(N)
        w0_list, tests_run, traj_all, traj_out = [], {}, {}, {}
    for i in range(N):
        h = np.array([j for j in range(N) if j != i])
        z_hist = ctx.z_full[h].astype(float)
        w0 = spec.prior(ctx, i, h, P)
        rs = rollout(ctx, i, h, w0, z_hist, P, P.GAMMA, P.MIN_TESTS)
        post_stop[i] = rs["post"]; n_tests[i] = rs["n_tests"]
        if collect:
            ra = rollout(ctx, i, h, w0, z_hist, P, 1.0, 0, force_all=True)
            prior_p[i] = float(w0 @ z_hist); post_all[i] = ra["post"]
            ESS[i] = 1.0 / float(np.sum(w0 ** 2)); maxw[i] = float(w0.max())
            ess_stop[i] = 1.0 / float(np.sum(rs["w_final"] ** 2))
            ess_all[i]  = 1.0 / float(np.sum(ra["w_final"] ** 2))
            eig0[i] = rs["eig0"]
            w0_list.append(w0); tests_run[i] = rs["tests_run"]
            traj_all[i] = ra["traj"]; traj_out[i] = ra["outs"]
    if not collect:
        return post_stop, n_tests
    return Bundle(spec.name, ctx.z_full.copy(), P, prior_p, post_stop, post_all, n_tests,
                  ESS, ess_stop, ess_all, maxw, eig0, w0_list, tests_run, traj_all, traj_out, ctx=ctx)


def grid_search(ctx, spec, grids, base_P, verbose=True):
    """Grid over spec.tune. Rank by leave-one-out Brier ASC, accuracy DESC."""
    keys = list(grids.keys())
    def combos(ks):
        if not ks:
            yield {}; return
        for v in grids[ks[0]]:
            for rest in combos(ks[1:]):
                yield {ks[0]: v, **rest}
    rows = []; z = ctx.z_full
    for setting in combos(keys):
        P = replace(base_P, **setting)
        post, nt = leave_one_out(ctx, spec, P)
        pred = (post >= P.THETA).astype(int)
        rows.append({**setting, "brier": float(np.mean((post - z) ** 2)),
                     "accuracy": float(np.mean(pred == z)), "avg_tests": float(nt.mean())})
    res = pd.DataFrame(rows).sort_values(["brier", "accuracy"], ascending=[True, False]).reset_index(drop=True)
    best = res.iloc[0]
    best_P = replace(base_P, **{k: (int(best[k]) if k == "N_MIN" else float(best[k])) for k in keys})
    if verbose:
        print(f"[{spec.name}] grid: {len(res)} settings, ranked by Brier then accuracy "
              f"(gamma={base_P.GAMMA}, theta={base_P.THETA})\n")
        print(res.head(10).round(4).to_string(index=False))
        print(f"\nbest: {best[keys].to_dict()}  ->  Brier {best.brier:.4f}, "
              f"accuracy {best.accuracy:.3f}, avg_tests {best.avg_tests:.2f}")
    return res, best_P


# ==================================================================================================
# Bundle + compact save/load
# ==================================================================================================
@dataclass
class Bundle:
    name: str
    z_true: np.ndarray
    P: Params
    prior_p: np.ndarray
    post_stop: np.ndarray
    post_all: np.ndarray
    n_tests: np.ndarray
    ESS: np.ndarray
    ess_stop: np.ndarray
    ess_all: np.ndarray
    maxw: np.ndarray
    eig0: np.ndarray
    w0_list: object
    tests_run: dict
    traj_all: dict
    traj_out: dict
    ctx: object = None
    data_df: object = None

    @property
    def N(self): return len(self.z_true)
    @property
    def pred(self): return (self.post_stop >= self.P.THETA).astype(int)
    @property
    def cat(self):
        z, pr = self.z_true, self.pred
        return np.where((pr == 1) & (z == 1), "TP",
               np.where((pr == 0) & (z == 0), "TN",
               np.where((pr == 1) & (z == 0), "FP", "FN")))
    @property
    def has_weights(self): return self.w0_list is not None


RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")

def save_bundle(b, path=None):
    os.makedirs(RESULTS_DIR, exist_ok=True)
    path = path or os.path.join(RESULTS_DIR, b.name + ".json")
    payload = {"name": b.name, "P": asdict(b.P), "z_true": b.z_true.tolist(),
               "prior_p": b.prior_p.tolist(), "post_stop": b.post_stop.tolist(),
               "post_all": b.post_all.tolist(), "n_tests": b.n_tests.tolist()}
    with open(path, "w") as f:
        json.dump(payload, f)
    return path

def load_bundle(name):
    with open(os.path.join(RESULTS_DIR, name + ".json")) as f:
        d = json.load(f)
    valid = {f.name for f in fields(Params)}
    P = Params(**{k: v for k, v in d["P"].items() if k in valid})
    arr = lambda k: np.array(d[k])
    return Bundle(d["name"], arr("z_true"), P, arr("prior_p"), arr("post_stop"),
                  arr("post_all"), arr("n_tests"), *(np.full(len(d["z_true"]), np.nan),) * 5,
                  None, {}, {}, {})


# ==================================================================================================
# The tuned settings, and the self-checks that this folder is a faithful port
# ==================================================================================================
# `uniform` and `chem_prior` are the grids notebooks 01 and 02 of Case_Guided_Results run, unchanged,
# so those two rungs reproduce the published numbers. The two reduced rungs use the SAME axis values
# for the parameters they keep -- the only difference is that an axis is dropped, so the comparison of
# selection bias across the ladder is about the number of free parameters and nothing else.
GRIDS = {
    "uniform":        {"RHO": [0.5, 1, 2, 4, 6, 8, 12]},
    "tanimoto":       {"LAMBDA_F": [2, 5, 10, 15, 20], "RHO": [1, 2, 4, 6, 8]},
    "tanimoto_alert": {"LAMBDA_F": [2, 5, 10, 15, 20], "LAMBDA_C": [1, 2, 4, 8, 12],
                       "RHO": [1, 2, 4, 6, 8]},
    "chem_prior":     {"LAMBDA_F": [2, 5, 10, 15, 20], "LAMBDA_C": [1, 2, 4, 8, 12],
                       "ALPHA": [0.1, 0.3, 0.5, 1.0], "RHO": [1, 2, 4, 6, 8]},
}
N_FREE = {m: len(MODELS[m].tune) for m in MODELS}      # free parameters per rung: 1, 2, 3, 4
TUNED = {                                     # published winners, for the port check
    "uniform":    Params(N_MIN=6, RHO=6.0),
    "chem_prior": Params(N_MIN=6, LAMBDA_F=5.0, LAMBDA_C=4.0, ALPHA=0.1, RHO=4.0),
}
PUBLISHED = {                                 # Case_Guided_Results/README.md, tuned leave-one-out
    "uniform":    {"brier": 0.1115, "accuracy": 0.862, "avg_tests": 1.81, "FP": 20, "FN": 3},
    "chem_prior": {"brier": 0.1030, "accuracy": 0.862, "avg_tests": 1.67, "FP": 18, "FN": 5},
}


def verify(ctx, tol=5e-4):
    """Assert the engine, the priors and the stopping rule behave, and that both models reproduce the
    published leave-one-out numbers -- so section 1.1 is not quietly reporting a different model from
    the rest of the thesis."""
    z = ctx.z_full

    # 1. the uniform prior is flat and does not depend on the candidate
    for c in (0, 27, 93, ctx.N - 1):
        h = np.array([j for j in range(ctx.N) if j != c])
        w = prior_uniform(ctx, c, h, TUNED["uniform"])
        assert np.allclose(w, 1.0 / len(h)) and abs(w.sum() - 1) < 1e-12

    # 2. the chemical prior normalises, and its top analogue is genuinely close or same-alert
    for c in (0, 27, 93):
        h = np.array([j for j in range(ctx.N) if j != c])
        w = prior_tanimoto_mech(ctx, c, h, TUNED["chem_prior"])
        assert abs(w.sum() - 1) < 1e-12 and (w > 0).all()
        top = h[int(w.argmax())]
        assert ctx.same_alert[c, top] or ctx.Tdist[c, top] < ctx.Tdist[c, h].mean()

    # 3. the likelihood stays strictly inside (0,1) and the predictive sums to 1
    for c in (0, 27):
        h = np.array([j for j in range(ctx.N) if j != c])
        w0 = prior_tanimoto_mech(ctx, c, h, TUNED["chem_prior"])
        for t in TEST_COLS:
            l1 = sigma(ctx.Y[t][h], TUNED["chem_prior"].RHO)
            assert ((l1 > 0) & (l1 < 1)).all()
            assert abs(float(l1 @ w0) + float((1 - l1) @ w0) - 1.0) < 1e-12

    # 4. GAMMA = 1 must run every assay; force_all must agree with it
    for c in (0, 27, 93):
        h = np.array([j for j in range(ctx.N) if j != c])
        zh = ctx.z_full[h].astype(float)
        P  = replace(TUNED["chem_prior"], GAMMA=1.0, MIN_TESTS=0)
        w0 = prior_tanimoto_mech(ctx, c, h, P)
        a = rollout(ctx, c, h, w0, zh, P, 1.0, 0)
        b = rollout(ctx, c, h, w0, zh, P, 1.0, 0, force_all=True)
        assert a["n_tests"] == len(TEST_COLS) and abs(a["post"] - b["post"]) < 1e-12

    # 5. the two published models reproduce the published leave-one-out numbers. The reduced rungs of
    #    the ladder have no published counterpart, so they are checked structurally instead (6).
    for name in PUBLISHED:
        spec = MODELS[name]
        P = TUNED[name]
        post, nt = leave_one_out(ctx, spec, P)
        pred = (post >= P.THETA).astype(int)
        got = {"brier": float(np.mean((post - z) ** 2)), "accuracy": float(np.mean(pred == z)),
               "avg_tests": float(nt.mean()), "FP": int(((pred == 1) & (z == 0)).sum()),
               "FN": int(((pred == 0) & (z == 1)).sum())}
        want = PUBLISHED[name]
        # the published table is rounded, so each field is checked at its own printed precision
        for k, prec in (("brier", tol), ("accuracy", tol), ("avg_tests", 5e-3)):
            assert abs(got[k] - want[k]) < prec, (name, k, got[k], want[k])
        for k in ("FP", "FN"):
            assert got[k] == want[k], (name, k, got[k], want[k])
        print(f"  [{name:11}] Brier {got['brier']:.4f}  accuracy {got['accuracy']:.3f}  "
              f"FP {got['FP']}  FN {got['FN']}  avg tests {got['avg_tests']:.2f}   "
              f"= published ✓")

    # 6. the ladder is genuinely nested: zeroing a parameter must reproduce the reduced prior exactly
    for c in (0, 27, 93):
        h = np.array([j for j in range(ctx.N) if j != c])
        # LAMBDA_C = 0 removes the mechanism term entirely -> pure Tanimoto
        Pt = base_params("tanimoto", LAMBDA_F=5.0, RHO=4.0)
        assert Pt.LAMBDA_C == 0.0 and Pt.ALPHA == 0.0
        w_pure = np.exp(-5.0 * ctx.Tdist[c, h]); w_pure /= w_pure.sum()
        assert np.abs(prior_tanimoto_mech(ctx, c, h, Pt) - w_pure).max() < 1e-12
        # ALPHA = 0 leaves phi in {0, 1}: the n_min-gated same-alert boost only
        Pa = base_params("tanimoto_alert", LAMBDA_F=5.0, LAMBDA_C=4.0, RHO=4.0)
        strong = ctx.same_alert[c, h] & (ctx.alert_size[c] >= Pa.N_MIN)
        w_alert = np.exp(-5.0 * ctx.Tdist[c, h] + 4.0 * strong); w_alert /= w_alert.sum()
        assert np.abs(prior_tanimoto_mech(ctx, c, h, Pa) - w_alert).max() < 1e-12
        # and the full prior must differ from both (otherwise the extra tier does nothing at all)
        Pf = base_params("chem_prior", LAMBDA_F=5.0, LAMBDA_C=4.0, ALPHA=0.1, RHO=4.0)
        assert np.abs(prior_tanimoto_mech(ctx, c, h, Pf) - w_alert).max() > 1e-6

    print("ra_models: priors, likelihood, stopping rule, the nested prior ladder, and both tuned\n"
          "           models reproduce Case_Guided_Results ✓")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    verify(load_context())
