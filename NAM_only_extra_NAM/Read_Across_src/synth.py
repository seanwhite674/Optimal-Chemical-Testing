"""
synth.py -- the synthetic fourth assay.

THE RULE, in full:

    pair_i  = [(NAM1,NAM2), (NAM2,NAM3), (NAM1,NAM3)][i % 3]

    NAM4_i  = the pair's common value, where that pair AGREES
            = a coin flip,             where it DISAGREES

No fitted parameters, no chemistry, no seed dependence in the pair assignment. `i % 3` is arbitrary
but fixed, which is the honest thing for a constructed panel.

WHY THIS RULE AND NOT A NOISE MODEL. The property the experiment needs is that NAM4's informativeness
VARIES ACROSS CASES -- that is the only thing rho_{i,t} can exploit and rho_t cannot. Here that comes
out of the rule rather than being imposed on it. On the real panel:

    P(NAM4 = z)                                   0.772     (NAM1 0.707, NAM2 0.784, NAM3 0.731)
      where the assigned pair AGREES    n = 112   0.902     near-deterministic
      where it DISAGREES                n =  55   0.509     pure noise, as it must be -- those rows
                                                            ARE a coin flip by construction

0.772 sits inside the range of the real assays, which matters: an ORACLE assay would simply be run
first by every policy and would test nothing about the transfer parameterisation.

The model is never told the assignment. Analogues sharing a candidate's pair agree with it on NAM4
systematically rather than by chance, so kappa^(k) sharpening on observed-NAM agreement enriches the
neighbourhood for them. rho_t must apply one NAM4 strength to every case.

FOUR MODES, and the two controls are the point:

  off     no NAM4 at all, |T| = 3. The REPRODUCTION GATE: the bundle must recover tuned.py exactly,
          which is what proves generalising Params to RHO4 changed no arithmetic.
  mixed   the rule above. The claim.
  fixed   the same rule with (NAM1,NAM2) for EVERY row. More information, but not case-varying --
          so rho_t should capture it too. This is what separates "rho_{i,t} gained because the panel
          got bigger" from "rho_{i,t} gained because informativeness varies by case".
  perm    `mixed`, then shuffled across rows. Same marginal rate, alignment destroyed. No model
          should gain.

`noise` (default 0) flips NAM4 with that probability, for an optional dose-response appendix. At
noise = 0.5 the column is independent of everything and `mixed` degenerates to `perm`.

    python synth.py        run the self-checks and print the table above
"""
import os
import sys

import numpy as np
import pandas as pd
from dataclasses import dataclass

BASE_COLS = ["NAM1", "NAM2", "NAM3"]          # the real assays; the only ones in the spreadsheet
NAM4      = "NAM4"
MODES     = ("off", "mixed", "fixed", "perm")

# the three pairs, cycled over rows by `i % 3`
PAIRS = [("NAM1", "NAM2"), ("NAM2", "NAM3"), ("NAM1", "NAM3")]

# `perm` must shuffle the SAME column `mixed` builds, so the permutation draws from its own stream
_PERM_STREAM = 10_000


@dataclass(frozen=True)
class Config:
    mode:  str   = "off"
    noise: float = 0.0
    seed:  int   = 0


def _from_env():
    """Read the configuration the driver exported before importing `data`.

    Environment rather than arguments because `data.load_context` is called from `verify.py`,
    `models.py` and `tuned.py` as well as from the driver, and none of those parse a command line."""
    mode = os.environ.get("NAM4_MODE", "off").strip().lower()
    assert mode in MODES, f"NAM4_MODE={mode!r} not one of {MODES}"
    noise = float(os.environ.get("NAM4_NOISE", "0"))
    assert 0.0 <= noise <= 1.0, f"NAM4_NOISE={noise} outside [0, 1]"
    return Config(mode=mode, noise=noise, seed=int(os.environ.get("NAM4_SEED", "0")))


CONFIG = _from_env()


def pair_index(N, mode):
    """Which of PAIRS each row uses. `mixed` and `perm` cycle -- `perm` IS the mixed column, shuffled,
    so it must be built the same way. `fixed` uses PAIRS[0] for every row."""
    if mode in ("mixed", "perm"):
        return np.arange(N) % 3
    return np.zeros(N, dtype=int)


def build(Y, z, cfg=None):
    """The NAM4 column. `Y` is {NAM: int array over all rows}, `z` the hard labels.

    `z` is read only where the assigned pair AGREES -- and there the pair already carries the signal,
    so this is a consensus rule rather than a label leak. Where the pair disagrees the column is a
    coin flip and reads nothing at all."""
    cfg = cfg or CONFIG
    assert cfg.mode != "off", "build() called with mode 'off'"
    N = len(z)
    rng = np.random.default_rng(cfg.seed)
    idx = pair_index(N, cfg.mode)

    a = np.array([Y[PAIRS[p][0]][i] for i, p in enumerate(idx)])
    b = np.array([Y[PAIRS[p][1]][i] for i, p in enumerate(idx)])

    coin = rng.integers(0, 2, N)                       # drawn for every row, used where a != b
    col  = np.where(a == b, a, coin).astype(int)

    if cfg.noise > 0:
        col = np.where(rng.random(N) < cfg.noise, 1 - col, col)

    if cfg.mode == "perm":
        col = col[np.random.default_rng(cfg.seed + _PERM_STREAM).permutation(N)]
    return col, (a == b)


def augment(data, z, cfg=None):
    """Append NAM4 to the panel in place, or do nothing under mode 'off'. Returns a description dict
    that the driver writes into meta.json, so a run's output records the panel it was fitted on."""
    cfg = cfg or CONFIG
    if cfg.mode == "off":
        return {"mode": "off", "n_tests": len(BASE_COLS)}
    Y = {t: data[t].to_numpy().astype(int) for t in BASE_COLS}
    col, agreed = build(Y, z, cfg)
    data[NAM4] = col
    return describe(col, z, agreed, cfg)


def describe(col, z, agreed, cfg=None):
    cfg = cfg or CONFIG
    return {"mode": cfg.mode, "noise": cfg.noise, "seed": cfg.seed,
            "n_tests": len(BASE_COLS) + 1,
            "acc_vs_z":       round(float(np.mean(col == z)), 4),
            "rate_1":         round(float(col.mean()), 4),
            "n_pair_agreed":  int(agreed.sum()),
            "acc_pair_agreed":  round(float(np.mean(col[agreed] == z[agreed])), 4),
            "acc_pair_differed": round(float(np.mean(col[~agreed] == z[~agreed])), 4)}


# ==================================================================================================
# Self-checks
# ==================================================================================================
def _panel():
    """The same rows `data.load_context` keeps: dropna on the three real assays and the label."""
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    raw = pd.read_excel(os.path.join(root, "Lhasa_data.xlsx"), sheet_name="Masked data")
    d = raw.dropna(subset=BASE_COLS + ["Animal"]).reset_index(drop=True)
    Y = {t: d[t].to_numpy().astype(int) for t in BASE_COLS}
    return Y, d["Animal"].to_numpy().astype(int)


def verify():
    Y, z = _panel()
    N = len(z)
    print(f"N = {N}, base rate z = 1: {z.mean():.3f}")
    print("  real assays vs z: " + "  ".join(f"{t} {np.mean(Y[t] == z):.3f}" for t in BASE_COLS))

    # 1. the pinned numbers -- the rule's headline property, and the table the write-up quotes
    col, agreed = build(Y, z, Config(mode="mixed"))
    d = describe(col, z, agreed, Config(mode="mixed"))
    assert d["acc_vs_z"] == 0.7725, d
    assert d["n_pair_agreed"] == 112 and d["acc_pair_agreed"] == 0.9018, d
    assert d["acc_pair_differed"] == 0.5091, d
    print(f"\n  mixed  P(NAM4 = z) = {d['acc_vs_z']:.4f}   in range with the real assays")
    print(f"           pair agrees   n = {d['n_pair_agreed']:3d}   {d['acc_pair_agreed']:.4f}")
    print(f"           pair differs  n = {N - d['n_pair_agreed']:3d}   "
          f"{d['acc_pair_differed']:.4f}")

    # 2. HETEROGENEITY is what the experiment turns on, so assert the gap rather than trusting it
    assert d["acc_pair_agreed"] - d["acc_pair_differed"] > 0.3, "mixed is not heterogeneous"

    # 3. `fixed` uses one pair for every row -- same rule, no case-to-case variation in WHICH assays
    #    NAM4 is built from. It is still heterogeneous (that pair agrees for some rows and not
    #    others); what it removes is the variation ACROSS cases in the pair itself.
    colf, agf = build(Y, z, Config(mode="fixed"))
    assert (pair_index(N, "fixed") == 0).all()
    assert not np.array_equal(colf, col), "fixed and mixed must differ"
    df = describe(colf, z, agf, Config(mode="fixed"))
    print(f"  fixed  P(NAM4 = z) = {df['acc_vs_z']:.4f}   pair (NAM1,NAM2) for every row, "
          f"agrees n = {df['n_pair_agreed']}")

    # 4. `perm` keeps the marginal rate EXACTLY (it is a permutation) and destroys alignment
    colp, _ = build(Y, z, Config(mode="perm"))
    assert colp.sum() == col.sum(), "perm changed the marginal rate"
    assert sorted(colp) == sorted(col), "perm is not a permutation of mixed"
    accp = float(np.mean(colp == z))
    assert accp < d["acc_vs_z"] - 0.1, (accp, d["acc_vs_z"])
    print(f"  perm   P(NAM4 = z) = {accp:.4f}   same multiset as mixed, alignment destroyed")

    # 5. noise = 0.5 destroys the signal even under `mixed`; noise = 0 is the identity
    c0, _ = build(Y, z, Config(mode="mixed", noise=0.0))
    assert np.array_equal(c0, col), "noise = 0 is not the identity"
    c5, _ = build(Y, z, Config(mode="mixed", noise=0.5))
    assert abs(float(np.mean(c5 == z)) - 0.5) < 0.12, "noise = 0.5 did not flatten the column"
    print(f"  noise  0.0 -> {np.mean(c0 == z):.4f}   0.5 -> {np.mean(c5 == z):.4f}")

    # 6. the seed moves only the coin flips, so rows where the pair AGREED are untouched
    c_s1, ag1 = build(Y, z, Config(mode="mixed", seed=1))
    assert np.array_equal(ag1, agreed), "the seed must not move the pair assignment"
    assert np.array_equal(c_s1[agreed], col[agreed]), "the seed moved a pair-agreed row"
    assert not np.array_equal(c_s1, col), "the seed changed nothing at all"

    # 7. `off` adds no column, so TEST_COLS stays at three and the bundle can reproduce tuned.py
    frame = pd.DataFrame({t: Y[t] for t in BASE_COLS})
    assert augment(frame, z, Config(mode="off")) == {"mode": "off", "n_tests": 3}
    assert NAM4 not in frame.columns
    assert augment(frame, z, Config(mode="mixed"))["n_tests"] == 4
    assert np.array_equal(frame[NAM4].to_numpy(), col)

    print("\nsynth: the rule is heterogeneous, `fixed`/`perm`/`noise` behave, `off` is inert ✓")


if __name__ == "__main__":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    verify()
