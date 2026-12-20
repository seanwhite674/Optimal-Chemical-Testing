"""
grids.py -- the search grid for the full-chemical rho_{i,t} study.

THIS FILE OWNS ALMOST NOTHING. The model, and with it the grid, is defined once in `full_chem.py` and
imported here, so the two cannot disagree and the bundle contains no statement about what the model is.

  FULL  `full_chem.GRIDS`: the chemical row of `models.GRIDS` with the ETA axis widened from 3 values
        to 5. 4 x 3 x 2 x 3 x 4 x 5 = 1440 settings.

        ETA is widened because it means something different now. Under ETA_SCALE = "neff" it is a
        CEILING -- the slope a contradicted anchor gets only if its neighbourhood is effectively
        infinite -- and every anchor sits strictly below it, at the panel median about 0.78 of it. So
        the same nominal ETA buys LESS inversion than it did under the constant link, and the axis has
        to reach further to cover the same behaviour.

  TINY  2 settings, a deterministic smoke gate rather than a search.

The other five axes are NOT widened. They carry the same meaning as in `Read_Across_Results/`, and
holding them fixed is what lets the two runs be compared on the link alone.

NEITHER TAU NOR ETA_SCALE IS AN AXIS, and `verify()` refuses any grid that makes one. Both are stated
up front rather than fitted -- which is why `run_nested.py` takes them as `--tau` and `--eta-scale`,
one declared value each per run, and writes both into the output directory name. That is what keeps
"no new hyperparameter" literally true across all three links.

    ETA_SCALE   scale   eta       s = (n_eff - 1)/(n_eff - 1 + TAU)
    ---------   -----   -------   ----------------------------------------------------------------
    const       1       ETA       the write-up's model
    neff        1       ETA * s   s discounts CONTRADICTIONS only
    neff_full   s       ETA       s discounts the WHOLE transfer

    TAU = 1   s = 1 - 1/n_eff exactly    n_eff of 2/5/9/40 keeps .50 / .80 / .89 / .975
    TAU = 5   the default                the same anchors keep .17 / .44 / .62 / .89

THE SAME 1440 SETTINGS SERVE ALL THREE LINKS, deliberately. Holding the grid fixed is what makes them
comparable on the link alone -- a link that searched a different box would be charged different
optimism and the difference could not be attributed.

ETA = 1 IS EXCLUDED, and how strongly depends on the link. Under `neff`, eta_i = ETA * s_i with
s_i < 1 strictly, so the degenerate point is unreachable for any ETA <= 1 -- a structural guarantee.
Under `const` and `neff_full`, eta_i = ETA exactly, so the only thing keeping the link away from the
boundary is this axis stopping at 0.9. `full_chem.verify_fc` check 4 asserts whichever of the two
applies rather than claiming the stronger one throughout.
"""
import os, sys

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from full_chem import GRIDS as FULL, BANNED, MODEL

MODELS = (MODEL,)

# 2 settings: enough to exercise both branches of the link (ETA = 0 is pure muting, ETA = 0.9 is not)
# without being a search.
TINY = {MODEL: {"LAMBDA_F": [5], "LAMBDA_C": [8], "ALPHA": [0.1],
                "LAMBDA_P": [0.5], "RHO0": [12], "ETA": [0, 0.9]}}

CHOICES = {"full": FULL, "tiny": TINY}


def n_settings(grid):
    n = 1
    for v in grid.values():
        n *= len(v)
    return n


def verify():
    """No grid may free a stated constant, every grid must free ETA, and FULL must still be the
    chemical row on the five axes it inherits."""
    import models as X
    for name, G in CHOICES.items():
        for m in MODELS:
            bad = [k for k in G[m] if k in BANNED]
            assert not bad, f"{name}/{m} frees {bad}, which is a stated constant of this model"
            assert "ETA" in G[m], f"{name}/{m} does not free ETA"
    chem = X.GRIDS[(MODEL, "chem_prior")]
    for k, v in chem.items():
        if k == "ETA":
            continue
        assert FULL[MODEL][k] == v, f"FULL/{k} has drifted from the chemical row: {FULL[MODEL][k]} != {v}"
    assert set(FULL[MODEL]) == set(chem), "FULL does not have the chemical row's axes"
    assert len(FULL[MODEL]["ETA"]) > len(chem["ETA"]), "the ETA axis was not widened"
    print("grids: FULL is the chemical row on all five inherited axes, with ETA widened "
          f"{len(chem['ETA'])} -> {len(FULL[MODEL]['ETA'])};\n"
          f"       no grid frees {BANNED} ✓")
    for name in ("full", "tiny"):
        print(f"  {name:5} " + "   ".join(f"{m} {n_settings(CHOICES[name][m]):5d}" for m in MODELS)
              + f"   ETA {CHOICES[name][MODEL]['ETA']}")


if __name__ == "__main__":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    verify()
