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

def assay_likelihood(v, y_ia, LAMBDA_A, SIGMA2_A):
    # P(y_a = v | Z=i, a), Gaussian kernel normalised over the two outcomes v in {0,1}
    g0 = np.exp(-LAMBDA_A / 2 * (0 - y_ia) ** 2 / SIGMA2_A)
    g1 = np.exp(-LAMBDA_A / 2 * (1 - y_ia) ** 2 / SIGMA2_A)
    gv = np.exp(-LAMBDA_A / 2 * (v - y_ia) ** 2 / SIGMA2_A)
    return gv / (g0 + g1)

def update_on_test(test, v, hist_idx, data , z, w, LAMBDA_A, SIGMA2_A):
    # returns P(y_a=v | s_0), the posterior weights, and the updated toxicity belief
    y = [int(data.loc[i, test]) for i in hist_idx]                 # y_{i,a}
    like = np.array([assay_likelihood(v, y[k], LAMBDA_A, SIGMA2_A) for k in range(len(hist_idx))])
    P_yv = like@w      # P(y_a=v | s_0)
    w_post = np.array([like[k] * w[k] / P_yv for k in range(len(hist_idx))])  # \hat w_i'
    P_z1 =   w_post@z  # P(z=1 | s_0, y_a)
    return P_yv, w_post, P_z1, like

def kl_bernoulli(p, q, eps=1e-12):
    # D_KL( Bernoulli(p) || Bernoulli(q) )
    p = min(max(p, eps), 1 - eps)
    q = min(max(q, eps), 1 - eps)
    return p * np.log(p / q) + (1 - p) * np.log((1 - p) / (1 - q))


def information_gain(test, prior, hist_idx, data , z, w, LAMBDA_A, SIGMA2_A):
    P_y0, _, P_z1_0, _ = update_on_test(test, 0,  hist_idx, data , z, w, LAMBDA_A, SIGMA2_A)
    P_y1, _, P_z1_1, _ = update_on_test(test, 1,  hist_idx, data , z, w, LAMBDA_A, SIGMA2_A)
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


def select_best_test(remaining, hist_idx, data, z, w, LAMBDA_A, SIGMA2_A):
    # a* = argmax_a IG(a) over the not-yet-run tests; ties go to the first test in `remaining`
    prior = w @ z                                   # P(z=1 | s_t)
    gains = {a: information_gain(a, prior, hist_idx, data, z, w, LAMBDA_A, SIGMA2_A)
             for a in remaining}
    best = max(remaining, key=lambda a: gains[a])
    return best, gains


def run_sequence(x_star, outcomes, fingerprints, hist_idx, data, z, LAMBDA_A, SIGMA2_A, prior_fn,
                 gamma=1.0, theta=0.5):
    #   0 known tests -> prior belief; then repeatedly pick the best remaining test,
    #   observe its result, and update the belief, until no tests remain OR the KL stopping rule fires.
    # outcomes = {test: 0/1} for the experiment chemical -- taken from `data` for a held-out
    #   row, or typed in by hand for a hypothetical chemical.
    # prior_fn(x_star, fingerprints, hist_idx) -> initial weights; required (no default prior).
    #   Bind any hyperparameters/data at the call site (lambda / partial / factory).
    # Stopping rule: continue only if max_t EIG(t) >= D_KL(Bern(q_target) || Bern(p_k)).
    #   gamma=1 -> threshold 0, run every test (default); smaller gamma stops earlier.
    weights = []
    w = prior_fn(x_star, fingerprints, hist_idx)   # 0 known tests
    weights.append(w)
    known, remaining, trace = {}, list(outcomes.keys()), []

    while remaining:
        best, gains = select_best_test(remaining, hist_idx, data, z, w, LAMBDA_A, SIGMA2_A)
        p_k = float(w @ z)                                   # current belief P(z=1 | s_k)
        if gains[best] < stopping_threshold(p_k, gamma, theta):
            break                                            # best test can't reach the target -> stop
        v = int(outcomes[best]) # observed result of the chosen test
        _, w, _, _ = update_on_test(best, v, hist_idx, data, z, w, LAMBDA_A, SIGMA2_A)
        weights.append(w)
        known[best] = v
        remaining.remove(best)
        trace.append({"step": len(known), "chose": best, "info_gain": gains[best],
                      "outcome": v, "P(z=1)": float(w @ z), "known": dict(known)})
    return trace, w , weights
