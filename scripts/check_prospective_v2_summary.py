#!/usr/bin/env python3
"""Regression check on the saved prospective 2-stage directional v2 benchmark. Standard library only.

Verifies all split sizes, add-one randomization p-values, Holm-Bonferroni adjustments across
every Stage-1 primary halving, 4-category outcome tallies, and paired discordance counts.
Does not regenerate inputs, sign draws, or GPU searches.
"""
import json
from collections import Counter
from pathlib import Path
from statistics import median


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def holm(pvals):
    m = len(pvals)
    order = sorted(range(m), key=lambda i: (pvals[i], i))
    out = [0.0] * m
    run = 0.0
    for r, idx in enumerate(order):
        val = min(1.0, pvals[idx] * (m - r))
        run = max(run, val)
        out[idx] = run
    return out


def check(doc):
    cases = doc["cases"]
    cfg = doc["config"]
    require(len(cases) == len({r["case_id"] for r in cases}) == 48, "case count")
    require(cfg["stage1_alpha"] == 0.001 and cfg["stage2_alpha"] == 0.001 and cfg["sign_draws"] == 262144, "protocol")

    halved_recs = []
    s1_cells = Counter()
    cats = Counter()
    true_errs, prim_errs = [], []
    ctrl_dir_ps = []

    for r in cases:
        cid = r["case_id"]
        locked = r["gpu_best_H"] >= cfg["h_thresh"]
        require(locked == r["locked_on"], cid + " lock mismatch")
        grp = r["arm"][0]
        if not locked:
            require(not r["odd_diagnostics"] and not r["stage2_directional"] and r["outcome_category"] == "no_lock", cid)
            cats["no_lock"] += 1
            s1_cells[grp, "miss"] += 1
            continue

        for name, n in (("scoring920", 920), ("pooled1420", 1420), ("confirm500", 500)):
            d = r["odd_diagnostics"][name]
            require(d["n"] == n and d["draws"] == cfg["sign_draws"], cid + " odd split")
            require((1 + d["ge_observed"]) / (1 + d["draws"]) == d["sign_mc_p"], cid + " odd p")
        sd = r["stage2_directional"]
        require(sd["n_holdout"] == 500 and sd["dir_draws"] == cfg["sign_draws"], cid + " dir split")
        require((1 + sd["dir_ge"]) / (1 + sd["dir_draws"]) == sd["dir_p"], cid + " dir p")

        t = 2 if r["odd_diagnostics"]["pooled1420"]["sign_mc_p"] < cfg["stage1_alpha"] else 1
        h = 2 if r["half_H5_pooled1420"] > r["rep_H5_pooled1420"] else 1
        require(t == r["stage1_divisor"] and (t == 2) == r["stage1_halve"], cid + " stage1")
        require(h == r["h5_1420_divisor"], cid + " h5_1420")

        f, truth = r["rec_F0"], r["F0"]
        require(r["stage1_resolved_F0"] == f / t, cid + " resolved F0")
        tok, hok = (abs(f / div - truth) < 1e-4 for div in (t, h))
        require((tok, hok) == (r["stage1_resolved_exact"], r["h5_1420_resolved_exact"]), cid + " truth match")
        require(min(abs(f - truth), abs(f / 2 - truth)) < 1e-4 and not r["false_lock"], cid + " on-target")

        div_true = 2 if r["harmonic_recovered"] == "2/1" else 1
        true_errs.append(abs(f / div_true - truth))
        prim_errs.append(abs(f / t - truth))

        if t == 2:
            halved_recs.append(r)
            exp_cat = "independently_supported_spin" if sd["dir_p"] < cfg["stage2_alpha"] else "primary_halved_unconfirmed"
            require(r["outcome_category"] == exp_cat and r["stage2_applied"], cid + " cat")
        else:
            require(r["outcome_category"] == "locked_unhalved" and not r["stage2_applied"], cid + " unhalved")
            if grp == "E" or (grp == "A" and r["fundamental_recovered"]):
                ctrl_dir_ps.append(sd["dir_p"])
        cats[r["outcome_category"]] += 1

        if grp in "BCD":
            s1_cells["asym", tok, hok] += 1
        if grp == "A":
            require(tok and hok and not r["stage1_false_halving"], cid + " arm A")
        if grp == "E":
            require(t == 1 and h == 1, cid + " arm E")

    # Verify Holm-Bonferroni step-down across ALL Stage-1 primary halvings
    dh = holm([r["stage2_directional"]["dir_p"] for r in halved_recs])
    oh = holm([r["odd_diagnostics"]["confirm500"]["sign_mc_p"] for r in halved_recs])
    s2_001 = Counter()
    s2_h05 = Counter()
    for r, d_adj, o_adj in zip(halved_recs, dh, oh):
        require(abs(d_adj - r["stage2_dir_p_holm"]) < 1e-15, r["case_id"] + " dir holm")
        require(abs(o_adj - r["stage2_omni_p_holm"]) < 1e-15, r["case_id"] + " omni holm")
        d001 = r["stage2_directional"]["dir_p"] < cfg["stage2_alpha"]
        o001 = r["odd_diagnostics"]["confirm500"]["sign_mc_p"] < cfg["stage2_alpha"]
        dh05 = d_adj < 0.05
        oh05 = o_adj < 0.05
        require(d001 == r["stage2_dir_confirmed_001"] and o001 == r["stage2_omni_confirmed_001"], r["case_id"])
        require(dh05 == r["stage2_dir_confirmed_holm05"] and oh05 == r["stage2_omni_confirmed_holm05"], r["case_id"])
        s2_001[d001, o001] += 1
        s2_h05[dh05, oh05] += 1

    require(len(true_errs) == 45 and len(halved_recs) == 24, "lock/halve totals")
    require(dict(cats) == doc["outcome_categories"], "category counts")
    s1_paired = [s1_cells["asym", a, b] for a, b in [(1, 1), (1, 0), (0, 1), (0, 0)]]
    require(s1_paired == [9, 13, 0, 7] and sum(s1_cells[g, "miss"] for g in "BCD") == 1, "stage1 paired tally")
    require([s2_001[a, b] for a, b in [(1, 1), (1, 0), (0, 1), (0, 0)]] == [5, 6, 0, 13], "stage2 <.001 tally")
    require([s2_h05[a, b] for a, b in [(1, 1), (1, 0), (0, 1), (0, 0)]] == [7, 7, 0, 10], "stage2 Holm<.05 tally")
    require(len(ctrl_dir_ps) == 14 and all(p >= 0.001 for p in ctrl_dir_ps), "null controls")

    print("PASS | prospective 2-stage v2 summary regression (48 cases, 45 locks, 24 Stage-1 halvings)")
    print(f"  Categories: {dict(cats)}")
    print(f"  Stage 1 (29 asym locks): T2_odd=22/29 vs H5=9/29 (discordance 13-0, 1 miss)")
    print(f"  Stage 2 (24 primary halvings, p<0.001):  Directional=11/24 vs Omnibus=5/24 (discordance 6-0)")
    print(f"  Stage 2 (24 primary halvings, Holm<.05): Directional=14/24 vs Omnibus=7/24 (discordance 7-0)")
    print(f"  Null controls (14 non-halved): 0/14 Stage-1 false halvings, 0/14 confirm500 dir_p<0.001 (median={median(ctrl_dir_ps):.3f})")
    print(f"  Median |dF0| (n=45): true-harmonic={median(true_errs):.4g} Hz, primary-choice={median(prim_errs):.4g} Hz")


if __name__ == "__main__":
    p = Path(__file__).resolve().parents[1] / "results/prospective_directional_v2_benchmark.json"
    check(json.loads(p.read_text()))
