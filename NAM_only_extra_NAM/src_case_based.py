import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def parse_fingerprint(s):
    # the fingerprint cell stores one bit per line (Excel escapes the line break as _x000D_)
    bits = [c for c in str(s).replace("_x000D_", "").split("\n") if c.strip() in ("0", "1")]
    return np.array([int(b) for b in bits])

def tanimoto(f_star, f_i):
    # T(A,B) = |A and B| / (|A| + |B| - |A and B|)
    inter = int(np.sum((f_star == 1) & (f_i == 1)))
    a_star = int(np.sum(f_star == 1))
    a_i = int(np.sum(f_i == 1))
    return inter / (a_star + a_i - inter)

def assay_likelihood(v, y_ia, rho):
    # P(y_t = v | Z=i, t), normalised over the two outcomes v in {0,1}.
    # rho = rho_t = LAMBDA_A / SIGMA2_A is the per-test reliability (see youden_rho).
    g0 = np.exp(-rho / 2 * (0 - y_ia) ** 2)
    g1 = np.exp(-rho / 2 * (1 - y_ia) ** 2)
    gv = np.exp(-rho / 2 * (v - y_ia) ** 2)
    return gv / (g0 + g1)

def update_on_test(test, v, hist_idx, data , z, w, rho):
    # returns P(y_t=v | s_0), the posterior weights, and the updated toxicity belief.
    # rho is the reliability rho_t of this test.
    y = [int(data.loc[i, test]) for i in hist_idx]                 # y_{i,t}
    like = np.array([assay_likelihood(v, y[k], rho) for k in range(len(hist_idx))])
    P_yv = like@w      # P(y_t=v | s_0)
    w_post = np.array([like[k] * w[k] / P_yv for k in range(len(hist_idx))])  # \hat w_i'
    P_z1 =   w_post@z  # P(z=1 | s_0, y_t)
    return P_yv, w_post, P_z1, like

def kl_bernoulli(p, q, eps=1e-12):
    # D_KL( Bernoulli(p) || Bernoulli(q) )
    p = min(max(p, eps), 1 - eps)
    q = min(max(q, eps), 1 - eps)
    return p * np.log(p / q) + (1 - p) * np.log((1 - p) / (1 - q))


def information_gain(test, prior, hist_idx, data , z, w, rho):
    # expected KL info gain of running `test`; rho is the reliability rho_t of this test
    P_y0, _, P_z1_0, _ = update_on_test(test, 0,  hist_idx, data , z, w, rho)
    P_y1, _, P_z1_1, _ = update_on_test(test, 1,  hist_idx, data , z, w, rho)
    return P_y0 * kl_bernoulli(P_z1_0, prior) + P_y1 * kl_bernoulli(P_z1_1, prior)


def stopping_threshold(p_k, gamma, theta=0.5):
    # minimum expected information gain required to keep testing (KL stopping rule):
    #   q_target = theta + gamma (p_k - theta),  threshold = D_KL(Bern(q_target) || Bern(p_k))
    # gamma in [0,1]: gamma=1 -> threshold 0 (never stop early); gamma=0 -> target = theta (stop soonest)
    q_target = theta + gamma * (p_k - theta)
    return kl_bernoulli(q_target, p_k)


def load_mechanism_groups(path, data_ids, sheet_name=0,
                          id_col="Unique concatenate*(ID)",
                          alert_col="Alert number",
                          label_cols=("Hapten", "pre-hapten", "pro-hapten")):
    # Read the expert alert-group spreadsheet and align it to `data_ids` -- the ID column of the
    # working dataset, one entry per fingerprint position. Returns two position-aligned lists:
    #   alerts     : alert number (int) or None per position
    #   class_sets : frozenset of mechanism tokens per position (empty if none)
    # The three hapten-type columns are collapsed into one mechanism label (type ignored);
    # compound labels like "MA, free radical generator" become a set of tokens.
    raw_groups = pd.read_excel(path, sheet_name=sheet_name)
    label = raw_groups[list(label_cols)].bfill(axis=1).iloc[:, 0]   # first populated type column

    alert_of, class_of = {}, {}
    for ids, alert, lab in zip(raw_groups[id_col], raw_groups[alert_col], label):
        if pd.isna(ids):
            continue
        alert_num = None if pd.isna(alert) else int(alert)
        tokens = frozenset() if pd.isna(lab) else \
            frozenset(t.strip() for t in str(lab).split(",") if t.strip())
        for i in str(ids).split(","):                              # IDs are comma-separated
            cid = int(i.strip())
            alert_of[cid] = alert_num
            class_of[cid] = tokens

    alerts     = [alert_of.get(cid) for cid in data_ids]           # missing ID -> None
    class_sets = [class_of.get(cid, frozenset()) for cid in data_ids]
    return alerts, class_sets


def youden_rho(df, test_cols, a_col, eps=1e-6, const=None):
    # per-test reliability rho_t from Youden's J index:
    #   J_t = sensitivity_t + specificity_t - 1,   m_t = (1 + J_t) / 2,   rho_t = 2 * logit(m_t)
    # df holds 0/1 test outcomes and the 0/1 target a_col. Returns {test: rho_t}.
    # const not None -> skip the data and return rho_t = const for every test
    #   (e.g. const=1 for a uniform-reliability baseline).
    if const is not None:
        return {t: float(const) for t in test_cols}
    pos, neg = df[df[a_col] == 1], df[df[a_col] == 0]
    rho = {}
    for t in test_cols:
        se = pos[t].mean()                          # sensitivity = P(t=1 | A=1)
        sp = 1 - neg[t].mean()                      # specificity = P(t=0 | A=0)
        J = se + sp - 1
        m = min(max((1 + J) / 2, eps), 1 - eps)     # match probability, clipped to stay finite
        rho[t] = 2 * np.log(m / (1 - m))
    return rho


def select_best_test(remaining, hist_idx, data, z, w, rho):
    # a* = argmax_a IG(a) over the not-yet-run tests; ties go to the first test in `remaining`
    # rho is a dict {test: rho_t} of per-test reliabilities
    prior = w @ z                                   # P(z=1 | s_t)
    gains = {a: information_gain(a, prior, hist_idx, data, z, w, rho[a])
             for a in remaining}
    best = max(remaining, key=lambda a: gains[a])
    return best, gains


def run_sequence(x_star, outcomes, fingerprints, hist_idx, data, z, rho, prior_fn,
                 gamma=1.0, theta=0.5, min_tests=0):
    #   0 known tests -> prior belief; then repeatedly pick the best remaining test,
    #   observe its result, and update the belief, until no tests remain OR the KL stopping rule fires.
    # outcomes = {test: 0/1} for the experiment chemical -- taken from `data` for a held-out
    #   row, or typed in by hand for a hypothetical chemical.
    # rho = {test: rho_t} per-test reliabilities (see youden_rho).
    # prior_fn(x_star, fingerprints, hist_idx) -> initial weights; required (no default prior).
    #   Bind any hyperparameters/data at the call site (lambda / partial / factory).
    # Stopping rule: continue only if max_t EIG(t) >= D_KL(Bern(q_target) || Bern(p_k)).
    #   gamma=1 -> threshold 0, run every test (default); smaller gamma stops earlier.
    # min_tests: run at least this many tests before the stopping rule can fire (operating
    #   constraint -- e.g. min_tests=1 never makes a 0-test, purely read-across call).
    weights = []
    w = prior_fn(x_star, fingerprints, hist_idx)   # 0 known tests
    weights.append(w)
    known, remaining, trace = {}, list(outcomes.keys()), []

    while remaining:
        best, gains = select_best_test(remaining, hist_idx, data, z, w, rho)
        p_k = float(w @ z)                                   # current belief P(z=1 | s_k)
        if len(known) >= min_tests and gains[best] < stopping_threshold(p_k, gamma, theta):
            break                                            # best test can't reach the target -> stop
        v = int(outcomes[best]) # observed result of the chosen test
        _, w, _, _ = update_on_test(best, v, hist_idx, data, z, w, rho[best])
        weights.append(w)
        known[best] = v
        remaining.remove(best)
        trace.append({"step": len(known), "chose": best, "info_gain": gains[best],
                      "outcome": v, "P(z=1)": float(w @ z), "known": dict(known)})
    return trace, w , weights
