"""
verify_vendor.py -- prove the vendored copies are the files they claim to be.

This bundle carries its own copy of the engine so it can run on a cluster with nothing else present.
That is a FIFTH copy of `models.py` and `data.py` in the repository (after `Read_Across_src/`,
`bellman_cluster/`, `NAM_only_cluster/` and `Fingerprint_only_cluster/`), and duplicated code drifts
silently. This turns drift into a loud failure, in two ways:

  ALWAYS   each vendored file is hashed and compared against the SHA256 pinned in VENDOR.json. Works
           anywhere, including on the cluster where the originals do not exist. Catches a file edited
           in place after the bundle was assembled.

  ON THE   when the original is reachable -- i.e. the bundle still sits inside the repository -- the
  LAPTOP   copy is also compared byte-for-byte against it. Catches the case where the ORIGINAL moved
           on and the bundle was never refreshed, which the hash pin alone cannot see.

`full_chem.py` is vendored like the rest. THE MODEL IS DEFINED ONCE, in the global `Read_Across_src/`,
and this bundle imports it -- the base Params, the grid, the eight structural checks and the scores the
run asserts against all come from there. Nothing about the model is written here, so there is nothing
here that can disagree with the repository.

The files this bundle shares with `NAM_only_cluster/` and `Fingerprint_only_cluster/` carry IDENTICAL
hashes, which is the proof the three studies differ in the prior and the link, not in the engine.

Files written for this bundle (grids.py, nested.py, run_nested.py) are not vendored and are not
pinned: they have no upstream.

    python verify_vendor.py            check
    python verify_vendor.py --update   re-pin after deliberately refreshing a copy
"""
import hashlib
import json
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO = os.path.dirname(_HERE)
PINS = os.path.join(_HERE, "VENDOR.json")

# vendored path (relative to this file)  ->  origin (relative to the repository root)
VENDORED = {
    "Lhasa_data.xlsx":              "Lhasa_data.xlsx",
    "Lhasa_data_groups.xlsx":       "Lhasa_data_groups.xlsx",
    "src_case_based.py":            "src_case_based.py",
    "Read_Across_src/data.py":      "Read_Across_src/data.py",
    "Read_Across_src/models.py":    "Read_Across_src/models.py",
    "Read_Across_src/verify.py":    "Read_Across_src/verify.py",
    "Read_Across_src/tuned.py":     "Read_Across_src/tuned.py",
    # the model itself -- see the note above on why it is vendored rather than written here
    "Read_Across_src/full_chem.py": "Read_Across_src/full_chem.py",
}

# NOT vendored, deliberately: bellman.py, because this bundle fixes --policy to greedy and never
# imports it; and fingerprint_only.py, which is a different study.


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def update():
    pins = {}
    for rel, origin in VENDORED.items():
        src = os.path.join(_REPO, origin)
        assert os.path.exists(src), f"origin missing, cannot pin: {src}"
        dst = os.path.join(_HERE, rel)
        assert os.path.exists(dst), f"vendored copy missing: {dst}"
        d = sha256(dst)
        assert d == sha256(src), f"{rel} differs from its origin {origin}; re-copy before pinning"
        pins[rel] = {"sha256": d, "origin": origin, "bytes": os.path.getsize(dst)}
    with open(PINS, "w", encoding="utf-8") as f:
        json.dump(pins, f, indent=2, sort_keys=True)
    print(f"pinned {len(pins)} files -> {os.path.basename(PINS)}")
    for rel, p in sorted(pins.items()):
        print(f"  {rel:30} {p['sha256'][:16]}  {p['bytes']:>8,} B   <- {p['origin']}")


def check():
    assert os.path.exists(PINS), f"{PINS} missing; run with --update"
    pins = json.load(open(PINS, encoding="utf-8"))
    assert set(pins) == set(VENDORED), (
        f"VENDOR.json lists {sorted(set(pins) ^ set(VENDORED))} differently from this script")

    bad, drifted, n_origin = [], [], 0
    for rel, p in sorted(pins.items()):
        dst = os.path.join(_HERE, rel)
        if not os.path.exists(dst):
            bad.append(f"{rel}: MISSING from the bundle")
            continue
        got = sha256(dst)
        if got != p["sha256"]:
            bad.append(f"{rel}: sha256 {got[:16]} != pinned {p['sha256'][:16]}")
            continue
        src = os.path.join(_REPO, p["origin"])
        if os.path.exists(src):
            n_origin += 1
            if sha256(src) != got:
                drifted.append(f"{rel}: the ORIGIN {p['origin']} has moved on; re-copy and --update")
        print(f"  {rel:30} {got[:16]}  ok" + ("  (= origin)" if os.path.exists(src) else ""))

    for line in bad + drifted:
        print(f"  FAIL  {line}")
    if bad or drifted:
        return 1
    where = (f"and {n_origin} of them match their originals in the repository"
             if n_origin else "the originals are not reachable from here, pins only")
    print(f"\nverify_vendor: {len(pins)} vendored files match VENDOR.json, {where} ✓")
    return 0


if __name__ == "__main__":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    if "--update" in sys.argv:
        update()
        sys.exit(0)
    sys.exit(check())
