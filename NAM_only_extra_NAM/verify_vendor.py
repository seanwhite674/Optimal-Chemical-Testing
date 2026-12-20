"""
verify_vendor.py -- prove the files in this bundle are the files they claim to be.

This bundle carries its own copy of the engine so it can run on a cluster with nothing else present.
That is a FOURTH copy of `models.py` and `data.py` in the repository (after `Read_Across_src/`,
`bellman_cluster/` and `NAM_only_cluster/`), and duplicated code drifts silently.

THREE CATEGORIES, because unlike the other bundles this one had to EDIT part of the engine to carry a
fourth assay. Pretending those files are verbatim copies would make the guard lie.

  COPIED    byte-identical to an origin in the repository. Hashed against the pin ALWAYS, and against
            the origin itself when the bundle still sits inside the repository. A drifting origin is
            a loud failure.

  DERIVED   edited for this study. Hashed against its own pin always -- that still catches a file
            edited in place after assembly. The ORIGIN's hash at derivation time is also recorded, so
            if the upstream file moves on you are told to review the diff rather than silently
            running against a stale fork. That is a WARNING, not a failure: divergence is expected
            here, it is undetected divergence that is not.

  OWN       written for this bundle, no upstream. Hash pinned so the transfer is still verified.

    python verify_vendor.py            check
    python verify_vendor.py --update   re-pin after a deliberate edit
"""
import hashlib
import json
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO = os.path.dirname(_HERE)
PINS = os.path.join(_HERE, "VENDOR.json")

# byte-identical copies: bundled path -> origin, relative to the repository root
COPIED = {
    "Lhasa_data.xlsx":              "Lhasa_data.xlsx",
    "Lhasa_data_groups.xlsx":       "Lhasa_data_groups.xlsx",
    "src_case_based.py":            "src_case_based.py",
    "Read_Across_src/nested.py":    "NAM_only_cluster/Read_Across_src/nested.py",
    "Read_Across_src/tuned.py":     "Read_Across_src/tuned.py",
    "Read_Across_src/bellman.py":   "bellman_cluster/Read_Across_src/bellman.py",
}

# edited for the extra-NAM study. The edits are small and localised; see README.md for the list.
DERIVED = {
    "Read_Across_src/data.py":       "Read_Across_src/data.py",
    "Read_Across_src/models.py":     "Read_Across_src/models.py",
    "Read_Across_src/verify.py":     "Read_Across_src/verify.py",
    "Read_Across_src/grids.py":      "NAM_only_cluster/Read_Across_src/grids.py",
    "Read_Across_src/run_nested.py": "NAM_only_cluster/Read_Across_src/run_nested.py",
}

# written here, no upstream
OWN = ["Read_Across_src/synth.py"]


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _entry(rel, origin, kind):
    dst = os.path.join(_HERE, rel)
    assert os.path.exists(dst), f"missing from the bundle: {dst}"
    e = {"kind": kind, "sha256": sha256(dst), "bytes": os.path.getsize(dst)}
    if origin is None:
        return e
    src = os.path.join(_REPO, origin)
    assert os.path.exists(src), f"origin missing, cannot pin: {src}"
    e["origin"] = origin
    e["origin_sha256"] = sha256(src)
    if kind == "copied":
        assert e["sha256"] == e["origin_sha256"], \
            f"{rel} differs from its origin {origin}; it is COPIED, so re-copy before pinning"
    else:
        assert e["sha256"] != e["origin_sha256"], \
            f"{rel} is identical to {origin}; it is DERIVED, so it should be listed as COPIED"
    return e


def update():
    pins = {rel: _entry(rel, o, "copied") for rel, o in COPIED.items()}
    pins.update({rel: _entry(rel, o, "derived") for rel, o in DERIVED.items()})
    pins.update({rel: _entry(rel, None, "own") for rel in OWN})
    with open(PINS, "w", encoding="utf-8") as f:
        json.dump(pins, f, indent=2, sort_keys=True)
    print(f"pinned {len(pins)} files -> {os.path.basename(PINS)}")
    for rel, p in sorted(pins.items()):
        tail = f"   <- {p['origin']}" if "origin" in p else ""
        print(f"  {p['kind']:8} {rel:30} {p['sha256'][:16]}  {p['bytes']:>8,} B{tail}")


def check():
    assert os.path.exists(PINS), f"{PINS} missing; run with --update"
    pins = json.load(open(PINS, encoding="utf-8"))
    listed = set(COPIED) | set(DERIVED) | set(OWN)
    assert set(pins) == listed, \
        f"VENDOR.json and this script disagree about {sorted(set(pins) ^ listed)}"

    bad, warn, n_origin = [], [], 0
    for rel, p in sorted(pins.items()):
        dst = os.path.join(_HERE, rel)
        if not os.path.exists(dst):
            bad.append(f"{rel}: MISSING from the bundle")
            continue
        got = sha256(dst)
        if got != p["sha256"]:
            bad.append(f"{rel}: sha256 {got[:16]} != pinned {p['sha256'][:16]}")
            continue

        note = ""
        src = os.path.join(_REPO, p["origin"]) if "origin" in p else None
        if src and os.path.exists(src):
            n_origin += 1
            now = sha256(src)
            if p["kind"] == "copied" and now != got:
                bad.append(f"{rel}: the ORIGIN {p['origin']} has moved on; re-copy and --update")
                continue
            if p["kind"] == "derived":
                note = ("  (= origin, review)" if now != p["origin_sha256"] else "  (derived, ok)")
                if now != p["origin_sha256"]:
                    warn.append(f"{rel}: {p['origin']} has changed since this file was derived from "
                                f"it -- review the diff, then --update to acknowledge")
            elif p["kind"] == "copied":
                note = "  (= origin)"
        print(f"  {p['kind']:8} {rel:30} {got[:16]}  ok{note}")

    for line in bad:
        print(f"  FAIL  {line}")
    for line in warn:
        print(f"  WARN  {line}")
    if bad:
        return 1
    n = {k: sum(1 for p in pins.values() if p["kind"] == k) for k in ("copied", "derived", "own")}
    where = (f"{n_origin} checked against their origins in the repository"
             if n_origin else "the originals are not reachable from here, pins only")
    print(f"\nverify_vendor: {len(pins)} files match VENDOR.json "
          f"({n['copied']} copied, {n['derived']} derived, {n['own']} own); {where}"
          + (f"; {len(warn)} origin(s) to review" if warn else " ✓"))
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
