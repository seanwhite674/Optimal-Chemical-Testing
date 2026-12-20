"""
data.py -- the historical dataset D_0 and everything derived from it.

This is the only module that touches the spreadsheet. `models.py` is then purely the method of
Chapter "Models", with no I/O in it.

  D_0 = {(y_i, z_i)}_{i=1..N}      y_i in {0,1}^|T|, z_i in {0,1}

`Context` carries D_0 plus the three chemical-similarity ingredients that K_chem needs: the Tanimoto
distance matrix d_ij and the two mechanism indicators. Lifted unchanged from `ra_models.py` so the
loaded panel is bit-identical to the one the existing results were computed on.
"""
import os, sys
import numpy as np
import pandas as pd
from dataclasses import dataclass

# the repo root holds the data and the shared primitives
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
from src_case_based import parse_fingerprint, tanimoto, load_mechanism_groups
import synth

# BASE_COLS are the assays that exist in the spreadsheet; TEST_COLS is the NAM set T the model sees.
# They differ only when a synthetic NAM4 is switched on -- see synth.py for the rule and the modes.
# The dropna below MUST use BASE_COLS: NAM4 is constructed after the rows are chosen, so asking
# pandas to drop on it would raise KeyError.
BASE_COLS = list(synth.BASE_COLS)
TEST_COLS = BASE_COLS + ([synth.NAM4] if synth.CONFIG.mode != "off" else [])
Z_COL     = "Animal"                    # toxicity label z
FP_COL    = "Fingerprint"               # binary molecular fingerprint, the descriptor vector b


@dataclass
class Context:
    data: pd.DataFrame
    fingerprints: np.ndarray
    alerts: list
    class_sets: list
    N: int
    z_full: np.ndarray        # hard toxicity labels z_i
    Tdist: np.ndarray         # N x N Tanimoto distance d_ij = 1 - T(b_i, b_j)
    same_alert: np.ndarray    # N x N bool: same alert number
    shared_cls: np.ndarray    # N x N bool: share >= 1 mechanism token
    alert_size: np.ndarray    # per row: number of chemicals bearing that alert (incl. self)
    Y: dict                   # {NAM: int array of 0/1 outcomes y_{i,t} over all rows}
    nam4: dict                # synth.augment's description of the panel; goes into meta.json


def load_context(data_path=None, groups_path=None, sheet="Masked data", groups_sheet="default_1"):
    data_path   = data_path   or os.path.join(ROOT, "Lhasa_data.xlsx")
    groups_path = groups_path or os.path.join(ROOT, "Lhasa_data_groups.xlsx")

    raw  = pd.read_excel(data_path, sheet_name=sheet)
    data = raw.dropna(subset=BASE_COLS + [Z_COL]).reset_index(drop=True)
    fingerprints = np.array([parse_fingerprint(s) for s in data[FP_COL]])
    N = len(data)

    alerts, class_sets = load_mechanism_groups(groups_path, data["ID"].tolist(),
                                               sheet_name=groups_sheet)
    z_full = np.array([int(data.loc[i, Z_COL]) for i in range(N)])

    # the synthetic assay, appended once the real rows are fixed. Under mode "off" this is a no-op
    # and TEST_COLS is the three real assays, which is what the reproduction gate needs.
    nam4 = synth.augment(data, z_full)
    assert list(data.columns[-1:]) == [synth.NAM4] or synth.CONFIG.mode == "off"
    assert all(t in data.columns for t in TEST_COLS), (TEST_COLS, list(data.columns))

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
                   Tdist, same_alert, shared_cls, alert_size, Y, nam4)
