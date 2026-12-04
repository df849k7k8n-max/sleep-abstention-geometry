# -*- coding: utf-8 -*-
"""Reproducibility gate.

Recomputes every number the paper rests on from the cached per-fold
predictions and compares the result with ``reference/reference.json``.
Exit code is the verdict:

    0  EXACT_MATCH          all blocks reproduced within tolerance
    3  EXPECTED_DEGRADED    a block was skipped because its cache is not
                            redistributable (HMC) or not shipped (public tier)
    1  HARD_FAIL            at least one number drifted

Usage
    python code/run_core.py                      # gate, default paths
    python code/run_core.py --write-reference    # re-freeze the reference
    python code/run_core.py --json out.json      # machine-readable report
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import repro  # noqa: E402

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_CACHE = os.path.join(HERE, "cache")
DEFAULT_REF = os.path.join(HERE, "reference", "reference.json")

DATASETS = [("sleep_edf", os.path.join("loso", "main")),
            ("hmc", os.path.join("hmc", "main"))]
FLOAT_TOL = 1e-6
SKIP_KEYS = {"rows"}          # per-pair rows are compared as a list of dicts


def flatten(d, prefix=""):
    """Walk nested dicts into {dotted.path: leaf}."""
    out = {}
    for k, v in d.items():
        key = prefix + k
        if isinstance(v, dict):
            out.update(flatten(v, key + "."))
        elif isinstance(v, list):
            out[key] = v
        else:
            out[key] = v
    return out


def compare(expected, got, tol=FLOAT_TOL):
    """Return (n_ok, mismatches). Ints must match exactly, floats within tol."""
    rows, bad = 0, []
    for key, exp in flatten(expected).items():
        if key not in flatten(got):
            bad.append((key, exp, None, "missing"))
            continue
        val = flatten(got)[key]
        rows += 1
        if isinstance(exp, bool) or isinstance(exp, int) and not isinstance(exp, bool):
            if int(exp) != int(val):
                bad.append((key, exp, val, "int"))
        elif isinstance(exp, float):
            if abs(exp - float(val)) > tol:
                bad.append((key, exp, val, "float"))
        elif isinstance(exp, list):
            if len(exp) != len(val):
                bad.append((key, len(exp), len(val), "len"))
                continue
            for i, (e, g) in enumerate(zip(exp, val)):
                if isinstance(e, dict):
                    for k2, v2 in e.items():
                        if k2 not in g or (isinstance(v2, (int, float))
                                           and abs(float(v2) - float(g[k2])) > tol):
                            bad.append(("%s[%d].%s" % (key, i, k2), v2, g.get(k2), "row"))
                elif isinstance(e, (int, float)) and abs(float(e) - float(g)) > tol:
                    bad.append(("%s[%d]" % (key, i), e, g, "list"))
        else:
            if exp != val:
                bad.append((key, exp, val, "other"))
    return rows, bad


def run(cache, reference=DEFAULT_REF, write_reference=False):
    report = {"datasets": {}, "verdict": "EXACT_MATCH", "skipped": []}
    computed = {}
    for name, sub in DATASETS:
        root = os.path.join(cache, sub)
        if not os.path.exists(os.path.join(root, "meta.json")):
            report["datasets"][name] = {"status": "SKIPPED",
                                        "reason": "cache not present at %s" % root}
            report["skipped"].append(name)
            continue
        computed[name] = repro.compute(root)
        report["datasets"][name] = {"status": "COMPUTED"}

    if write_reference:
        os.makedirs(os.path.dirname(reference), exist_ok=True)
        with open(reference, "w", encoding="utf-8") as f:
            json.dump({"profile": "per-fold predictions, 5 seeds",
                       "tolerance_float_abs": FLOAT_TOL,
                       "datasets": computed}, f, ensure_ascii=False, indent=1)
        print("[wrote] %s" % reference)

    if not os.path.exists(reference):
        print("[FAIL] reference not found at %s" % reference)
        return 1, report

    ref = json.load(open(reference, encoding="utf-8"))["datasets"]
    hard_fail = False
    for name, _ in DATASETS:
        if name not in computed:
            continue
        if name not in ref:
            report["datasets"][name]["status"] = "NO_REFERENCE"
            hard_fail = True
            continue
        rows, bad = compare(ref[name], computed[name])
        report["datasets"][name].update({"status": "MATCH" if not bad else "DRIFT",
                                         "values_compared": rows,
                                         "mismatches": len(bad)})
        if bad:
            hard_fail = True
            report["datasets"][name]["examples"] = [
                {"key": k, "expected": e, "recomputed": g, "kind": t}
                for k, e, g, t in bad[:12]]

    if hard_fail:
        report["verdict"] = "HARD_FAIL"
    elif report["skipped"]:
        report["verdict"] = "EXPECTED_DEGRADED_(%s)" % ",".join(report["skipped"])

    # human summary
    g = computed.get("sleep_edf", {}).get("global")
    if g:
        print("[sleep_edf] n=%d errors=%d FCE=%d acc=%.3f BA=%.3f"
              % (g["n"], g["n_errors"], g["n_fce"], g["acc"], g["ba"]))
        print("            A(margin)=%.3f  A(U)=%.3f  A(sw)=%.3f"
              % (g["auroc_margin"], g["auroc_u"], g["auroc_sw"]))
    wb = computed.get("sleep_edf", {}).get("within_bin")
    if wb:
        print("[within-bin] weighted A(U|margin)=%.3f" % wb["weighted_auroc"])
    ident = computed.get("sleep_edf", {}).get("identity")
    if ident:
        print("[identity]  FCE<=>tau<0.5 : %d violations in %d errors"
              % (ident["n_violations"], ident["n_checked"]))
    p = computed.get("sleep_edf", {}).get("pairs")
    if p:
        print("[pairs]     %d pairs, R2=%.3f (adj %.3f)"
              % (p["n_pairs"], p["r2_target_plus_invL"], p["adj_r2_target_plus_invL"]))
    reasons = {"hmc": "not redistributed (data agreement) -- see docs/DATA.md"}
    for name, _ in DATASETS:
        st = report["datasets"][name]
        why = ""
        if st["status"] == "SKIPPED":
            why = "  " + reasons.get(name, "cache absent")
        print("  %-10s %s%s" % (name, st["status"], why))
    print("[verdict] %s" % report["verdict"])
    return {"EXACT_MATCH": 0, "HARD_FAIL": 1}.get(report["verdict"], 3), report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default=DEFAULT_CACHE)
    ap.add_argument("--reference", default=DEFAULT_REF)
    ap.add_argument("--write-reference", action="store_true")
    ap.add_argument("--json", default=None)
    args = ap.parse_args()
    code, report = run(args.cache, args.reference, args.write_reference)
    if args.json:
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump(report, f, ensure_ascii=False, indent=1)
        print("[report] %s" % args.json)
    sys.exit(code)


if __name__ == "__main__":
    main()
