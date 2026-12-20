"""
Shared model + evaluation code for the case-guided / alert-guided test-selection study.

Four methods are compared, all sharing ONE sequential engine (a prior over historical analogues,
a target label vector, an assay reliability, and the KL-stopping rollout); only the PRIOR and the
TARGET differ between them:

    uniform          w_i ~ 1                                         target z  (base-rate baseline)
    tanimoto         w_i ~ exp(-lf d_i)                              target z
    tanimoto_mech    w_i ~ exp(-lf d_i + lc phi_i), phi n_min-gated  target z
    alert_hier       w_i ~ exp(-lf d_i) * alert-boost               target t (group-smoothed)

Reliability is fixed throughout, rho_eff_t = RHO0 * rho_t.
The existing root notebooks and `src_case_based.py` are left untouched; this module re-uses the
primitives from `src_case_based`. Originally written for Case_Guided_Tests/ (archived); it now
lives under Bellman_tests/, the only remaining consumer.
"""
import os, sys, json
import numpy as np
import pandas as pd
from collections import defaultdict
from dataclasses import dataclass, replace, asdict

# repo root is the parent of this file's folder -- import primitives and locate the data there
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
from src_case_based import (parse_fingerprint, tanimoto, assay_likelihood, kl_bernoulli,
                            stopping_threshold, load_mechanism_groups, youden_rho,
                            run_sequence, select_best_test)

TEST_COLS = ["NAM1", "NAM2", "NAM3"]   # assays a
Z_COL     = "Animal"                    # toxicity label z
FP_COL    = "Fingerprint"               # binary molecular fingerprint x


# ----------------------------------------------------------------------------------------------
# Hyperparameters (superset over all models; each model uses the subset it needs)
# ----------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Params:
    LAMBDA_F:     float = 10.0   # prior: weight on fingerprint (Tanimoto) distance
    LAMBDA_C:     float = 4.0    # prior (mech): strength of the mechanistic boost
    ALPHA:        float = 0.5    # prior (mech): shared-mechanism weight relative to same-alert
    N_MIN:        int   = 10     # prior (mech): min alert-group size for the full same-alert boost
    BETA:         float = 3.0    # prior (hier): multiplicative same-alert boost (beta > 1)
    KAPPA_BOOST:  float = 2.0    # hier: size-shrinkage on the same-alert prior boost phi
    KAPPA_THETA:  float = 2.0    # hier: empirical-Bayes shrinkage of the group toxicity theta_g
    RHO0:         float = 1.0    # global assay-reliability scale: rho_eff_t = RHO0 * rho_t
    A0_DECAY:     float = 1.0    # power-prior tempering: prior exponent a0(n) = A0_DECAY ** n (1.0 = off)
    KAPPA_CONF:   float = 0.0    # conflict-adaptive reliability: rho *= (1 + KAPPA_CONF * |v - ybar|) (0 = off)
    GAMMA:        float = 0.85   # KL stopping rule: 1.0 = run every test; <1 stops earlier
    THETA:        float = 0.5    # decision threshold for the toxicity call
    MIN_TESTS:    int   = 1      # always run at least this many assays before stopping can fire


# ----------------------------------------------------------------------------------------------
# Data / context: everything the models read, plus the parameter-independent primitives
# (pairwise Tanimoto distances, alert / mechanism masks) precomputed once.
# ----------------------------------------------------------------------------------------------
@dataclass
class Context:
    data: pd.DataFrame
    fingerprints: np.ndarray
    alerts: list
    class_sets: list
    N: int
    RHO: dict                 # per-test Youden reliability rho_t
    z_full: np.ndarray        # hard toxicity labels, aligned to data rows
    Tdist: np.ndarray         # N x N Tanimoto distance d_ij = 1 - T(x_i, x_j)
    same_alert: np.ndarray    # N x N bool: same alert number
    shared_cls: np.ndarray    # N x N bool: share >=1 mechanism class token
    alert_size: np.ndarray    # per row: number of chemicals bearing that alert (incl. self)
    Y: dict                   # {test: int array of 0/1 outcomes over all rows}


def load_context(data_path=None, groups_path=None, sheet="Masked data",
                 groups_sheet="default_1"):
    data_path   = data_path   or os.path.join(ROOT, "Lhasa_data.xlsx")
    groups_path = groups_path or os.path.join(ROOT, "Lhasa_data_groups.xlsx")

    raw  = pd.read_excel(data_path, sheet_name=sheet)
    data = raw.dropna(subset=TEST_COLS + [Z_COL]).reset_index(drop=True)
    fingerprints = np.array([parse_fingerprint(s) for s in data[FP_COL]])
    N = len(data)

    alerts, class_sets = load_mechanism_groups(groups_path, data["ID"].tolist(),
                                               sheet_name=groups_sheet)
    RHO = youden_rho(data, TEST_COLS, Z_COL)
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
    return Context(data, fingerprints, alerts, class_sets, N, RHO, z_full,
                   Tdist, same_alert, shared_cls, alert_size, Y)


# ----------------------------------------------------------------------------------------------
# Priors -- each returns normalised weights w over the historical rows `hist` (a np.ndarray of
# row indices, cand excluded). Written transparently on the precomputed primitives.
# ----------------------------------------------------------------------------------------------
def prior_uniform(ctx, cand, hist, P):
    # w_i ~ 1  -> base-rate prior (no similarity / mechanism information)
    w = np.ones(len(hist))
    return w / w.sum()


def prior_tanimoto(ctx, cand, hist, P):
    # w_i ~ exp(-lambda_f d_i)
    w = np.exp(-P.LAMBDA_F * ctx.Tdist[cand, hist])
    return w / w.sum()


def prior_tanimoto_mech(ctx, cand, hist, P):
    # w_i ~ exp(-lambda_f d_i + lambda_c phi_i), with the n_min-gated hierarchical-backoff phi:
    #   phi_i = 1      same alert AND that alert has >= N_MIN members
    #         = ALPHA  shares broader mechanism (incl. same alert but < N_MIN members)
    #         = 0      otherwise
    same   = ctx.same_alert[cand, hist]
    shared = ctx.shared_cls[cand, hist]
    strong = same & (ctx.alert_size[cand] >= P.N_MIN)          # same alert AND big enough -> phi = 1
    mech   = same | shared                                     # shares broader mechanism at any level
    phi    = strong + P.ALPHA * (mech & ~strong)              # phi_i (1 / ALPHA / 0)
    w = np.exp(-P.LAMBDA_F * ctx.Tdist[cand, hist] + P.LAMBDA_C * phi)
    return w / w.sum()


def prior_alert_hier(ctx, cand, hist, P):
    # w_i ~ exp(-lambda_f d_i) * phi,  phi = 1 + (BETA-1) * n_g*/(n_g* + KAPPA_BOOST) if same alert else 1
    # n_g* = candidate's alert-group size in the HISTORICAL set (leave-one-out). KAPPA_BOOST controls how
    # quickly the boost approaches BETA with group size (small -> full boost even for tiny groups).
    same    = ctx.same_alert[cand, hist]
    n_gstar = int(same.sum())
    boost   = 1.0 + (P.BETA - 1.0) * n_gstar / (n_gstar + P.KAPPA_BOOST)
    w = np.exp(-P.LAMBDA_F * ctx.Tdist[cand, hist]) * np.where(same, boost, 1.0)
    return w / w.sum()


# ----------------------------------------------------------------------------------------------
# Targets -- the label vector the belief reads off (P(z=1) = w . target)
# ----------------------------------------------------------------------------------------------
def target_hard(ctx, hist, P):
    # hard labels z_i
    return ctx.z_full[hist].astype(float)


def target_smoothed(ctx, hist, P):
    # group-smoothed toxicity t_k = theta_{g(i)}:
    #   theta_g = r_g phat_g + (1-r_g) p0,  r_g = n_g/(n_g+KAPPA_THETA) * c_g,  c_g = max(n+,n-)/n_g
    # chemicals with no alert each form their own singleton group.
    z_hist = ctx.z_full[hist]
    p0 = float(z_hist.mean())
    groups = defaultdict(list)
    for k, i in enumerate(hist):
        a = ctx.alerts[i]
        gid = ("alert", a) if a is not None else ("solo", int(i))
        groups[gid].append(k)
    t = np.empty(len(hist))
    for members in groups.values():
        zz = z_hist[members]; n_g = len(members); n_pos = int(zz.sum()); n_neg = n_g - n_pos
        c_g = max(n_pos, n_neg) / n_g
        r_g = (n_g / (n_g + P.KAPPA_THETA)) * c_g
        t[members] = r_g * (n_pos / n_g) + (1 - r_g) * p0
    return t


# ----------------------------------------------------------------------------------------------
# Prior tempering schedules -- anneal(n, P) returns the exponent a0 applied to the initial weights
# at step n (number of tests run so far). Used to gradually discount the prior as assays accumulate.
# ----------------------------------------------------------------------------------------------
def anneal_geometric(n, P):
    # a0(n) = A0_DECAY ** n : full prior at n=0, geometrically discounted per test run.
    # A0_DECAY = 1 recovers the un-tempered model.
    return P.A0_DECAY ** n


def reliability_conflict(base_rho, ybar, v, P):
    # Conflict-adaptive reliability: trust an assay MORE when its outcome v conflicts with the
    # current analogue prediction ybar = sum_i w_i y_i. Since w is coupled to toxicity, a negative
    # result against a toxic-leaning belief is amplified, so consistent negative evidence can pull
    # the belief down while a lone conflicting result cannot. KAPPA_CONF = 0 recovers fixed rho.
    # NB heuristic (up-weighting surprising data is not coherent Bayes); judged empirically.
    return base_rho * (1.0 + P.KAPPA_CONF * abs(v - ybar))


# ----------------------------------------------------------------------------------------------
# Model registry: a method = (prior, target, tunable params, optional prior-temper + reliability hooks)
# ----------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class ModelSpec:
    name: str
    prior: object            # prior_fn(ctx, cand, hist, P) -> w
    target: object           # target_fn(ctx, hist, P) -> label vector
    tune: tuple              # Params fields swept in the grid
    anneal: object = None    # optional anneal(n, P) -> prior exponent a0; None = no tempering
    reliability: object = None  # optional reliability(base_rho, ybar, v, P) -> rho; None = fixed rho

MODELS = {
    "uniform":        ModelSpec("uniform",        prior_uniform,       target_hard,     ("RHO0",)),
    "tanimoto":       ModelSpec("tanimoto",       prior_tanimoto,      target_hard,     ("LAMBDA_F", "RHO0")),
    "tanimoto_mech":  ModelSpec("tanimoto_mech",  prior_tanimoto_mech, target_hard,
                                ("LAMBDA_F", "LAMBDA_C", "ALPHA", "RHO0")),
    "alert_hier":     ModelSpec("alert_hier",     prior_alert_hier,    target_smoothed,
                                ("LAMBDA_F", "BETA", "KAPPA_BOOST", "KAPPA_THETA", "RHO0")),
    # tanimoto_mech prior with the initial weights raised to a0(n) = A0_DECAY**n, so the prior's
    # influence fades as tests accumulate (power-prior tempering). A0_DECAY=1 == tanimoto_mech.
    "tan_mech_power": ModelSpec("tan_mech_power", prior_tanimoto_mech, target_hard,
                                ("LAMBDA_F", "LAMBDA_C", "ALPHA", "RHO0", "A0_DECAY"),
                                anneal=anneal_geometric),
    # tanimoto_mech prior with conflict-adaptive reliability: an assay is trusted more when it
    # conflicts with the current belief, so consistent negative evidence can overturn a sticky
    # base-rate prior per case. KAPPA_CONF=0 == tanimoto_mech.
    "tan_mech_conf":  ModelSpec("tan_mech_conf",  prior_tanimoto_mech, target_hard,
                                ("LAMBDA_F", "LAMBDA_C", "ALPHA", "RHO0", "KAPPA_CONF"),
                                reliability=reliability_conflict),
}


# ----------------------------------------------------------------------------------------------
# The one sequential engine. Given a candidate's prior weights and target vector, greedily pick
# the highest expected-KL test, update, and stop by the KL rule. Fixed reliability rho_eff = RHO0*rho_t.
# Returns a full bundle so the same call serves the grid and the diagnostics.
# ----------------------------------------------------------------------------------------------
def _sigma(y_vec, rho):
    # P(y_t = 1 | case) for each historical case  (= assay_likelihood(1, y, rho) in closed form)
    s = 1.0 / (1.0 + np.exp(-rho / 2.0))
    return np.where(y_vec == 1, s, 1.0 - s)


def rollout(ctx, cand, hist, w0, target, P, gamma, min_tests, anneal=None, reliability=None):
    # The belief state at step n is w ~ (w0 ** a0(n)) * cum, where cum is the product of the
    # likelihoods of the tests run so far and a0(n) is the prior-tempering exponent (1.0 if no
    # annealing -> the plain multiplicative update). Recomputing from w0 each step lets the prior's
    # weight change with n. An optional reliability hook makes rho depend on the conflict between the
    # outcome and the current weighted prediction. With anneal=None and reliability=None this is
    # byte-for-byte the fixed-reliability un-tempered engine.
    Y = {t: ctx.Y[t][hist] for t in TEST_COLS}
    cum = np.ones(len(hist))                                            # prod of run-test likelihoods
    def a0(n):  return anneal(n, P) if anneal is not None else 1.0
    def temper(raw, e):  return raw if e == 1.0 else (raw ** e)         # exact when no tempering
    def weights(n):
        raw = temper(w0, a0(n)) * cum
        return raw / raw.sum()
    def likelihoods(tc, w):
        # L_i(1), L_i(0) for test tc; reliability may depend on the conflict between the outcome and
        # the weighted prediction ybar = w . y_t. With no hook, rho is fixed and L_i(0) = 1 - L_i(1).
        y = Y[tc]; base = P.RHO0 * ctx.RHO[tc]
        if reliability is None:
            l1 = _sigma(y, base); return l1, 1.0 - l1
        ybar = float(y @ w)
        l1 = _sigma(y, reliability(base, ybar, 1, P))
        l0 = 1.0 - _sigma(y, reliability(base, ybar, 0, P))
        return l1, l0
    remaining, n = list(TEST_COLS), 0
    w = weights(n)
    traj   = [float(w @ target)]        # belief at each step (0 tests, then after each test)
    traj_w = [w.copy()]
    outs, tests_run = [], {}
    while remaining:
        p_k = float(w @ target); an = a0(n + 1); gains = {}            # an: exponent after one more test
        for tc in remaining:
            l1, l0 = likelihoods(tc, w)
            P1 = float(l1 @ w); P0 = float(l0 @ w); Z = P1 + P0        # Z = 1 with fixed rho; else renormalise
            r1 = temper(w0, an) * cum * l1; r0 = temper(w0, an) * cum * l0
            s1r, s0r = float(r1.sum()), float(r0.sum())
            pz1 = float((r1 @ target) / s1r) if s1r > 0 else p_k
            pz0 = float((r0 @ target) / s0r) if s0r > 0 else p_k
            gains[tc] = (P1 / Z) * kl_bernoulli(pz1, p_k) + (P0 / Z) * kl_bernoulli(pz0, p_k)
        best = max(remaining, key=lambda tc: gains[tc])
        if n >= min_tests and gains[best] < stopping_threshold(p_k, gamma, P.THETA):
            break
        v = int(ctx.Y[best][cand])                                     # observe the real outcome
        l1b, l0b = likelihoods(best, w)
        cum = cum * (l1b if v == 1 else l0b)
        remaining.remove(best); n += 1
        w = weights(n)
        tests_run[best] = v; outs.append(v)
        traj.append(float(w @ target)); traj_w.append(w.copy())
    return {"post": float(w @ target), "n_tests": n, "w_final": w,
            "tests_run": tests_run, "outs": outs, "traj": traj, "traj_w": traj_w}


def verify_engine(ctx, spec, P, rows=(0, 5, 37, 90, 166)):
    # the engine must reproduce src_case_based.run_sequence exactly
    rho_eff = {t: P.RHO0 * ctx.RHO[t] for t in TEST_COLS}
    for i in rows:
        hist = [j for j in range(ctx.N) if j != i]
        h = np.array(hist)
        target = spec.target(ctx, h, P)
        w0 = spec.prior(ctx, i, h, P)
        pf = lambda xs, fp, hh, _w0=w0: _w0                        # engine already has the weights
        outc = {t: int(ctx.data.loc[i, t]) for t in TEST_COLS}
        tr, wf, _ = run_sequence(ctx.fingerprints[i], outc, ctx.fingerprints, hist, ctx.data,
                                 target, rho_eff, prior_fn=pf, gamma=P.GAMMA, theta=P.THETA,
                                 min_tests=P.MIN_TESTS)
        ref, nref = float(wf @ target), len(tr)
        r = rollout(ctx, i, h, w0, target, P, P.GAMMA, P.MIN_TESTS,
                    anneal=spec.anneal, reliability=spec.reliability)
        assert abs(ref - r["post"]) < 1e-9 and nref == r["n_tests"], (i, ref, r["post"], nref, r["n_tests"])
    return True


# ----------------------------------------------------------------------------------------------
# Leave-one-out evaluation + Brier-first grid search
# ----------------------------------------------------------------------------------------------
def leave_one_out(ctx, spec, P, collect=False):
    """Run every chemical held out. If collect=False return (post_stop, n_tests) arrays only
    (fast path for the grid). If collect=True also return the diagnostics bundle."""
    N = ctx.N
    post_stop = np.empty(N); n_tests = np.empty(N, dtype=int)
    if collect:
        prior_p = np.empty(N); post_all = np.empty(N)
        ESS = np.empty(N); ess_stop = np.empty(N); ess_all = np.empty(N)
        maxw = np.empty(N); eig0 = np.empty(N)
        w0_list, tests_run, traj_all, traj_out = [], {}, {}, {}
    for i in range(N):
        h = np.array([j for j in range(N) if j != i])
        target = spec.target(ctx, h, P)
        w0 = spec.prior(ctx, i, h, P)
        rs = rollout(ctx, i, h, w0, target, P, P.GAMMA, P.MIN_TESTS,
                     anneal=spec.anneal, reliability=spec.reliability)
        post_stop[i] = rs["post"]; n_tests[i] = rs["n_tests"]
        if collect:
            ra = rollout(ctx, i, h, w0, target, P, 1.0, 0,
                         anneal=spec.anneal, reliability=spec.reliability)   # forced all tests
            prior_p[i] = float(w0 @ target); post_all[i] = ra["post"]
            ESS[i] = 1.0 / float(np.sum(w0 ** 2)); maxw[i] = float(w0.max())
            ess_stop[i] = 1.0 / float(np.sum(rs["w_final"] ** 2))
            ess_all[i]  = 1.0 / float(np.sum(ra["w_final"] ** 2))
            _, g0 = select_best_test(list(TEST_COLS), list(h), ctx.data, target, w0,
                                     {t: P.RHO0 * ctx.RHO[t] for t in TEST_COLS})
            eig0[i] = max(g0.values())
            w0_list.append(w0); tests_run[i] = rs["tests_run"]
            traj_all[i] = ra["traj"]; traj_out[i] = ra["outs"]
    if not collect:
        return post_stop, n_tests
    return Bundle(spec.name, ctx.z_full.copy(), P, prior_p, post_stop, post_all, n_tests,
                  ESS, ess_stop, ess_all, maxw, eig0, w0_list, tests_run, traj_all, traj_out,
                  ctx=ctx)


def grid_search(ctx, spec, grids, base_P, verbose=True):
    """Grid over spec.tune. Rank by leave-one-out stopping-regime Brier ASC, accuracy DESC
    (ties in Brier broken by accuracy). Returns (results_df, best_Params)."""
    keys = list(grids.keys())
    def combos(ks):
        if not ks:
            yield {}
            return
        for v in grids[ks[0]]:
            for rest in combos(ks[1:]):
                yield {ks[0]: v, **rest}
    rows = []
    z = ctx.z_full
    for setting in combos(keys):
        P = replace(base_P, **setting)
        post, nt = leave_one_out(ctx, spec, P)
        pred = (post >= P.THETA).astype(int)
        rows.append({**setting,
                     "brier": float(np.mean((post - z) ** 2)),
                     "accuracy": float(np.mean(pred == z)),
                     "avg_tests": float(nt.mean())})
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


# ----------------------------------------------------------------------------------------------
# Bundle: the standard leave-one-out result object all diagnostics read from.
# ----------------------------------------------------------------------------------------------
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


# ----------------------------------------------------------------------------------------------
# Compact save / load, so the comparison notebook reads cached tuned results instead of re-running
# every grid. Only the belief arrays each method produces are stored (enough for every summary and
# calibration plot); the heavy analogue-weight fields are not persisted.
# ----------------------------------------------------------------------------------------------
RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")

def save_bundle(b, path=None):
    os.makedirs(RESULTS_DIR, exist_ok=True)
    path = path or os.path.join(RESULTS_DIR, b.name + ".json")
    payload = {"name": b.name, "P": asdict(b.P),
               "z_true": b.z_true.tolist(), "prior_p": b.prior_p.tolist(),
               "post_stop": b.post_stop.tolist(), "post_all": b.post_all.tolist(),
               "n_tests": b.n_tests.tolist()}
    with open(path, "w") as f:
        json.dump(payload, f)
    return path

def load_bundle(name):
    from dataclasses import fields
    with open(os.path.join(RESULTS_DIR, name + ".json")) as f:
        d = json.load(f)
    valid = {f.name for f in fields(Params)}                 # tolerate caches from older Params schemas
    P = Params(**{k: v for k, v in d["P"].items() if k in valid})
    arr = lambda k: np.array(d[k])
    return Bundle(d["name"], arr("z_true"), P, arr("prior_p"), arr("post_stop"),
                  arr("post_all"), arr("n_tests"), *(np.full(len(d["z_true"]), np.nan),) * 5,
                  None, {}, {}, {})
