#!/usr/bin/env python3
"""Regression on the saved prospective v1 benchmark. Standard library only.

Check the summary from saved scores and add-one counts. This verifies reporting
and split roles. It does not regenerate inputs, sign draws or the blind search.
"""
import json
from collections import Counter
from pathlib import Path
from statistics import median


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def check(doc):
    cases = doc["cases"]
    cfg = doc["config"]
    require(len(cases) == len({r["case_id"] for r in cases}) == 36, "case count")
    require(cfg["primary_alpha"] == .001 and cfg["sign_draws"] == 262144, "protocol")
    cells = Counter()
    odd_only, h_only, output_errors = [], [], []
    repeat = half_count = 0
    for r in cases:
        cid = r["case_id"]
        locked = r["gpu_best_H"] >= cfg["h_thresh"]
        require(locked == r["locked_on"], cid + " threshold")
        group = r["arm"][0]
        if not locked:
            require(not r["odd_diagnostics"] and r["primary_divisor"] is None, cid)
            cells[group, "miss"] += 1
            continue
        p = {}
        for name, n in (("scoring920", 920), ("pooled1420", 1420), ("confirm500", 500),
                        ("pooled1920_exploratory", 1920)):
            diag = r["odd_diagnostics"][name]
            require(diag["n"] == n and diag["draws"] == cfg["sign_draws"], cid)
            require(0 <= diag["ge_observed"] <= diag["draws"], cid)
            p[name] = (1 + diag["ge_observed"]) / (1 + diag["draws"])
            require(p[name] == diag["sign_mc_p"], cid + " p-value")
        t = 2 if p["pooled1420"] < cfg["primary_alpha"] else 1
        h = 2 if r["half_H5_pooled1420"] > r["rep_H5_pooled1420"] else 1
        require((t, h) == (r["primary_divisor"], r["h5_1420_divisor"]), cid)
        require(p["confirm500"] == r["confirm500_t2_sign_p"], cid)
        key = "confirm500_H5_half" if t == 2 else "confirm500_H5_rep"
        require(r[key] == r["confirm500_H5_at_primary"], cid)
        f = r["rec_F0"]
        require(r["primary_resolved_F0"] == f / t, cid)
        truth = r["F0"]
        tok, hok = (abs(f / div - truth) < 1e-4 for div in (t, h))
        require((tok, hok) == (r["primary_resolved_exact"], r["h5_1420_resolved_exact"]), cid)
        require(min(abs(f - truth), abs(f / 2 - truth)) < 1e-4 and not r["false_lock"], cid)
        output_errors.append(abs(f / t - truth))
        if t == 2:
            half_count += 1
            repeat += int(p["confirm500"] < cfg["primary_alpha"])
        if group in "BCD":
            cells["asymmetric", tok, hok] += 1
            if tok and not hok:
                odd_only.append(r)
            if hok and not tok:
                h_only.append(cid)
        if group == "A":
            require(tok and hok, cid)
        if group == "E":
            require(t == h == 1, cid + " symmetric control")
    require(len(output_errors) == 29 and (half_count, repeat) == (11, 3), "locked or half counts")
    paired = [cells["asymmetric", a, b] for a, b in [(1, 1), (1, 0), (0, 1), (0, 0)]]
    require(paired == [6, 4, 1, 4] and sum(cells[g, "miss"] for g in "BCD") == 5, "paired tally")
    require(h_only == ["P_048_J1814_k8"], "H-only outcome")
    print("Asymmetric locks, pooled rules. Both 6, odd only 4, H only 1, neither 4. Misses 5.")
    print("H-only", h_only[0])
    print("Odd-only case     H at half   H reported    odd p   (reserved 500)")
    for r in odd_only:
        half, raw, p = r["confirm500_H5_half"], r["confirm500_H5_rep"], r["confirm500_t2_sign_p"]
        require(half < raw and p >= cfg["primary_alpha"], r["case_id"])
        print(f"{r['case_id']:17s} {half:8.2f} {raw:11.2f} {p:11.6g}")
    print(f"Reserved odd p < 0.001 on {repeat}/{half_count} primary halvings, 0/4 odd-only.")
    print(f"Median frequency error over 29 locks after primary decisions {median(output_errors):.5g} Hz")


if __name__ == "__main__":
    path = Path(__file__).resolve().parents[1] / "results/prospective_odd_spin_benchmark.json"
    check(json.loads(path.read_text()))
