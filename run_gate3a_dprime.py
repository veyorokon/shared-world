"""Gate 3a-double-prime: run_gate3a_prime.py with one change (SPEC "Gate 3a-double-prime contract";
contract tests/contracts/test_gate3a_dprime.py, committed at 505f778): PERMDISP's p-value comes from the
certifier's shuffle (labels permuted within strata, centroids, distances and F recomputed each time;
certify.permdisp_perm) everywhere: null, dose and real. Seeds 800000-899999.

Gate 3a-prime description, otherwise unchanged:

Same call list and embeddings as gate 3a (results/gate3a/embeddings; no re-encoding). Changes, and nothing else:
  scores: PERMANOVA pseudo-F (location) and PERMDISP F (spread), shared_world/certify.py;
  queries: emitter_within_channel (labels emitter, strata recording channel from FileInfo.csv);
           context_within_emitter_channel (labels context, strata emitter x channel);
  null: REPEATS pseudo-groupings (labels shuffled within strata), BOTH scores on each, permutations within strata;
  dose: shift_random and shift_pc1 judged by permanova, scale by permdisp (contract DETECTOR); doses 0,
        DOSE_START, 2 DOSE_START, ... until REPEATS of REPEATS detections or DOSE_CAP doublings;
  real: both scores on the real grouping, N_PERM_REAL permutations within strata.
Effect in dose units: as gate 3a (run_gate3a._interp_effect): the dose at which the median of the shape's own
score over the seeded pseudo-groupings equals that score on the real grouping; log2-linear interpolation
between bracketing doses (linear in dose when the lower one is 0); when the real score lies above the tested
curve, further doublings compute the score only (no p-values). No baseline subtraction: the dose-0 median of
each score is reported next to the real value.

Usage:
  uv run python -I run_gate3a_prime.py --run [--workers 4]
  uv run python -I run_gate3a_prime.py --analyze
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "2")

import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))   # needed under `python -I`

import argparse
import datetime
import json
import multiprocessing as mp
import time

import numpy as np

from shared_world import certify
import run_gate3a as g3

OUT = ROOT / "results" / "gate3a_dprime"
EMB = g3.EMB

# defaults: unmeasured  (carried over from gate 3a unchanged; SPEC "Gate 3a verdict" lists them as awaiting approval)

# measured
# (none)

# choice
N_PERM = g3.N_PERM             # 199 per null/dose test; settled by: one view's curves rerun at 999 agree within binomial SE  # approved by owner 2026-12-13
N_PERM_REAL = g3.N_PERM_REAL   # 9999 for the real tests; settled by: Monte Carlo SE of p small against ALPHA  # approved by owner 2026-12-13
DOSE_START = g3.DOSE_START     # 1/64; settled by: detection at DOSE_START within the null's binomial range in every curve  # approved by owner 2026-12-13
DOSE_CAP = g3.DOSE_CAP         # 20 doublings; settled by: every curve reaching REPEATS of REPEATS before the cap  # approved by owner 2026-12-13
GROUP_CHOICE = g3.GROUP_CHOICE        # seeded pseudo-group uniform over labels; settled by: curves split by group size  # approved by owner 2026-12-13
EFFECT_SUMMARY = g3.EFFECT_SUMMARY    # median score over repeats per dose; settled by: same answer with the mean  # approved by owner 2026-12-13
STRATUM_KEY_CONTEXT = "emitter x channel, cells as observed"   # strata are the observed (emitter, channel) pairs; settled by: n/a (definition; listed for approval)  # approved by owner 2026-12-13
SEED_FLOOR = 800000          # contract SEED_FLOOR
SEED_CEILING = 899999        # lead's brief: seeds within 800000-899999
REPEATS = 200                # contract REPEATS
ALPHA = 0.05                 # contract ALPHA
QUERIES = ("emitter_within_channel", "context_within_emitter_channel")   # contract QUERIES
DETECTOR = {"shift_random": "permanova", "shift_pc1": "permanova", "scale": "permdisp"}   # contract DETECTOR
SHAPES = tuple(DETECTOR)

N_DOSE_SLOTS = DOSE_CAP + 2
CELL_BLOCK = (SEED_CEILING + 1 - SEED_FLOOR) // 8   # 12,500 per cell; seeds drawn sequentially within the block, overflow asserted


def cells():
    return [(vi, qi, v[0], q) for vi, v in enumerate(g3.views()) for qi, q in enumerate(QUERIES)]


def cell_seed_base(vi, qi):
    return SEED_FLOOR + (vi * len(QUERIES) + qi) * CELL_BLOCK


class SeedCounter:
    """Sequential seeds inside one cell's block; the run order within a cell is fixed, so this is deterministic."""
    def __init__(self, base):
        self.base, self.i = base, 0

    def __call__(self):
        assert self.i < CELL_BLOCK, "cell seed block exhausted"
        s = self.base + self.i
        self.i += 1
        return s


def labels_strata(calls, query):
    em = np.array([c["emitter"] for c in calls])
    ch = np.array([c["channel"] for c in calls])
    if query == "emitter_within_channel":
        return em, ch
    return np.array([c["context"] for c in calls]), em * 1000 + ch


def strata_report(labels, strata):
    us = np.unique(strata)
    single = [s for s in us if len(np.unique(labels[strata == s])) == 1]
    eff = int(sum((strata == s).sum() for s in us if s not in single))
    return {"n_strata": int(len(us)), "n_single_label_strata": len(single),
            "single_label_strata_calls": int(len(labels) - eff), "effective_calls": eff}


def score(X, lab, which, n_perm, rng, strata):
    if which == "permanova":
        r = certify.permanova(X, lab, n_perm, rng, strata)
    else:
        r = certify.permdisp_perm(X, lab, n_perm, rng, strata)
    return r["F"], r["p"]


def score_only(X, lab, which):
    if which == "permanova":
        return certify.pseudo_F(X, lab)
    return certify.permdisp_perm(X, lab, 0, None)["F"]


def run_cell(arg):
    vi, qi, view, query = arg
    path = OUT / "cells" / f"{view}__{query}.json"
    if path.exists():
        return view, query, 0.0
    t0 = time.time()
    _, enc, speed = g3.views()[vi]
    X = np.load(EMB / f"{enc}_{speed}.npy").astype(np.float64)
    calls = json.loads((EMB / "calls.json").read_text())
    labels, strata = labels_strata(calls, query)
    base = cell_seed_base(vi, qi)
    nxt = SeedCounter(base)
    s0 = nxt()
    seeds_used = [s0]

    rng = np.random.default_rng(s0)
    real_pm = certify.permanova(X, labels, N_PERM_REAL, rng, strata)
    real_pd = certify.permdisp_perm(X, labels, N_PERM_REAL, rng, strata)
    real_score = {"permanova": real_pm["F"], "permdisp": real_pd["F"]}

    null = []
    for r in range(REPEATS):
        s = nxt()
        seeds_used.append(s)
        rng = np.random.default_rng(s)
        lab = certify.pseudo_grouping(labels, rng, strata)
        Fm, pm = score(X, lab, "permanova", N_PERM, rng, strata)
        Fd, pd = score(X, lab, "permdisp", N_PERM, rng, strata)
        null.append({"seed": s, "permanova": {"F": Fm, "p": pm}, "permdisp": {"F": Fd, "p": pd}})

    pc1 = certify.first_pc(X)
    dose = []
    for si, shape in enumerate(SHAPES):
        which = DETECTOR[shape]
        tested, calib = [], []
        for j, d in enumerate(certify.dose_schedule(DOSE_START, DOSE_CAP)):
            saturated = bool(tested) and tested[-1]["detections"] == REPEATS
            if saturated:
                prev = calib[-1] if calib else tested[-1]
                if np.median(prev["F"]) >= real_score[which]:
                    break
            reps = []
            for r in range(REPEATS):
                s = nxt()
                seeds_used.append(s)
                rng = np.random.default_rng(s)
                lab = certify.pseudo_grouping(labels, rng, strata)
                present = np.unique(lab)
                grp = present[rng.integers(len(present))]
                direction = rng.normal(size=X.shape[1]) if shape == "shift_random" else pc1
                Y = certify.seed_effect(X, lab, grp, shape, d, direction)
                if saturated:
                    reps.append({"seed": s, "F": score_only(Y, lab, which), "n_group": int((lab == grp).sum())})
                else:
                    F, p = score(Y, lab, which, N_PERM, rng, strata)
                    reps.append({"seed": s, "F": F, "p": p, "n_group": int((lab == grp).sum())})
            entry = {"dose": d, "F": [x["F"] for x in reps], "seeds": [x["seed"] for x in reps],
                     "n_group": [x["n_group"] for x in reps]}
            if saturated:
                calib.append(entry)
            else:
                entry["p"] = [x["p"] for x in reps]
                entry["detections"] = int(sum(p <= ALPHA for p in entry["p"]))
                tested.append(entry)
        curve_d = [e["dose"] for e in tested + calib]
        curve_m = [float(np.median(e["F"])) for e in tested + calib]
        eff, how = g3._interp_effect(curve_d, curve_m, real_score[which])
        dose.append({"shape": shape, "score": which, "tested": tested, "calibration_extension": calib,
                     "median_score_curve": {"doses": curve_d, "median": curve_m},
                     "effect_in_dose_units": eff, "effect_how": how})

    assert len(seeds_used) == len(set(seeds_used))
    out = {"view": view, "encoder": enc, "speed": speed, "query": query,
           "real": {"permanova": real_pm, "permdisp": real_pd, "strata": strata_report(labels, strata)},
           "null": null, "dose": dose, "seeds": seeds_used, "seconds": time.time() - t0,
           "settings": {"N_PERM": N_PERM, "N_PERM_REAL": N_PERM_REAL, "DOSE_START": DOSE_START,
                        "DOSE_CAP": DOSE_CAP, "REPEATS": REPEATS, "ALPHA": ALPHA},
           "provenance": {"script": "run_gate3a_dprime.py", "argv": sys.argv,
                          "date": datetime.datetime.now().isoformat(timespec="seconds")}}
    (OUT / "cells").mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(out))
    tmp.rename(path)
    return view, query, out["seconds"]


def run(workers):
    with mp.get_context("spawn").Pool(workers) as pool:
        for view, query, sec in pool.imap_unordered(run_cell, cells()):
            print(f"{view} {query} {sec:.0f}s", flush=True)


def analyze():
    rows = {(r["view"], r["query"]): r for r in
            (json.loads(p.read_text()) for p in sorted((OUT / "cells").glob("*.json")))}
    seeds = [s for r in rows.values() for s in r["seeds"]]
    g3rows = {}
    g3s = json.loads((g3.OUT / "summary.json").read_text())
    for V in g3s["views"]:
        for q in V["queries"]:
            g3rows[(V["view"], q["query"])] = q["real"]
    summary = {"seeds": {"min": min(seeds), "max": max(seeds), "unique": len(seeds) == len(set(seeds)), "n": len(seeds)},
               "repeats": REPEATS, "alpha": ALPHA,
               "settings": {"N_PERM": N_PERM, "N_PERM_REAL": N_PERM_REAL, "DOSE_START": DOSE_START, "DOSE_CAP": DOSE_CAP,
                            "effect_in_dose_units": "dose where the median of the shape's own score over seeded pseudo-groupings "
                            "equals the real score; log2-linear interpolation; no baseline subtraction (baselines reported)"},
               "views": []}
    for view, enc, speed in g3.views():
        V = {"view": view, "encoder": enc, "speed": speed, "queries": []}
        for q in QUERIES:
            r = rows.get((view, q))
            if r is None:
                continue
            nul = {sc: {"rejections": int(sum(x[sc]["p"] <= ALPHA for x in r["null"])),
                        "median_F": float(np.median([x[sc]["F"] for x in r["null"]]))} for sc in ("permanova", "permdisp")}
            qd = {"query": q, "null": nul, "dose": [], "real": {}}
            for d in r["dose"]:
                qd["dose"].append({"shape": d["shape"], "score": d["score"], "doses": [e["dose"] for e in d["tested"]],
                                   "detections": [e["detections"] for e in d["tested"]],
                                   "median_score": [float(np.median(e["F"])) for e in d["tested"]]})
            pm, pd = r["real"]["permanova"], r["real"]["permdisp"]
            qd["real"] = {"pseudo_F": pm["F"], "p": pm["p"], "R2": pm["R2"],
                          "permdisp_F": pd["F"], "permdisp_p": pd["p"],
                          "baseline": {d["shape"] + ":" + d["score"]: float(np.median(d["tested"][0]["F"])) for d in r["dose"]},
                          "baseline_subtracted": False,
                          "effect_in_dose_units": {d["shape"]: d["effect_in_dose_units"] for d in r["dose"]},
                          "effect_how": {d["shape"]: d["effect_how"] for d in r["dose"]},
                          "ratio_to_shuffle": {sc: {"real": real_v, "dose0_median": nul[sc]["median_F"], "ratio": real_v / nul[sc]["median_F"]}
                                               for sc, real_v in (("permanova", pm["F"]), ("permdisp", pd["F"]))},
                          "group_sizes": pd["sizes"], "groups": pd["groups"], "strata": r["real"]["strata"]}
            V["queries"].append(qd)
        summary["views"].append(V)

    L = []
    P = L.append
    P(f"Gate 3a-double-prime analysis ({datetime.datetime.now().isoformat(timespec='seconds')})")
    P(f"cells loaded {len(rows)} of {len(cells())}; seeds {min(seeds)}-{max(seeds)} n={len(seeds)} unique={summary['seeds']['unique']}")
    P(f"N_PERM {N_PERM} per null/dose test; {N_PERM_REAL} for real tests; DOSE_START {DOSE_START}; cap {DOSE_CAP}")
    P("\n== Null: rejections of 200 pseudo-groupings at p <= 0.05 (expected 10), same pseudo-groupings for both scores ==")
    P(f"{'view':20s} {'query':32s} {'permanova':>9s} {'permdisp':>9s}")
    for V in summary["views"]:
        for q in V["queries"]:
            P(f"{V['view']:20s} {q['query']:32s} {q['null']['permanova']['rejections']:9d} {q['null']['permdisp']['rejections']:9d}")
    P("\n== Dose curves: detections of 200 (dose 0, then DOSE_START x 2^i) ==")
    for V in summary["views"]:
        for q in V["queries"]:
            for d in q["dose"]:
                P(f"{V['view']:20s} {q['query']:32s} {d['shape']:12s} by {d['score']:9s} top {d['doses'][-1]:g}: " + " ".join(map(str, d["detections"])))
    P("\n== Real grouping (permutations within strata) ==")
    fmt = lambda e: "cens." if e is None else f"{e:.4g}"
    P(f"{'view':20s} {'query':32s} {'pF':>7s} {'p':>7s} {'R2':>6s} {'pF g3a':>7s} {'dispF':>7s} {'p':>7s} "
      f"{'base pF':>7s} {'base dF':>7s} {'u rand':>7s} {'u pc1':>7s} {'u scale':>7s}")
    g3q = {"emitter_within_channel": "emitter", "context_within_emitter_channel": "context_within_emitter"}
    for V in summary["views"]:
        for q in V["queries"]:
            R = q["real"]
            e = R["effect_in_dose_units"]
            P(f"{V['view']:20s} {q['query']:32s} {R['pseudo_F']:7.2f} {R['p']:7.4f} {R['R2']:6.3f} "
              f"{g3rows[(V['view'], g3q[q['query']])]['pseudo_F']:7.2f} {R['permdisp_F']:7.2f} {R['permdisp_p']:7.4f} "
              f"{R['baseline']['shift_random:permanova']:7.3f} {R['baseline']['scale:permdisp']:7.3f} "
              f"{fmt(e['shift_random']):>7s} {fmt(e['shift_pc1']):>7s} {fmt(e['scale']):>7s}")
    P("pF g3a = gate 3a unstratified pseudo-F (identical statistic; only the permutation scheme differs, so pF is unchanged for emitter).")
    P("units: shifts in pooled within-group SDs along the shift direction; scale in fractional change of one group's spread.")
    for V in summary["views"]:
        for q in V["queries"]:
            for sh, how in q["real"]["effect_how"].items():
                P(f"  {V['view']} {q['query']} {sh}: {how}")
    P("\n== Real statistic vs its dose-0 (shuffle) median, from the 200 null pseudo-groupings ==")
    for V in summary["views"]:
        for q in V["queries"]:
            r_ = q["real"]["ratio_to_shuffle"]
            P(f"{V['view']:20s} {q['query']:32s} " + "  ".join(f"{sc}: {r_[sc]['real']:.2f} / {r_[sc]['dose0_median']:.2f} = {r_[sc]['ratio']:.2f}" for sc in r_))
    P("\n== Strata ==")
    for q in QUERIES:
        st = summary["views"][0]["queries"][QUERIES.index(q)]["real"]["strata"]
        P(f"{q}: {st}")
    P("\n== Group sizes and mean distance to centroid ==")
    for V in summary["views"]:
        for q in V["queries"]:
            R = q["real"]
            P(f"{V['view']} {q['query']} sizes {R['group_sizes']}: " +
              ", ".join(f"{gg['label']}:{gg['n']}/{gg['mean_dist_to_centroid']:.3f}" for gg in R["groups"]))
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1))
    (OUT / "analysis.txt").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--analyze", action="store_true")
    a = ap.parse_args()
    if a.workers > 4:
        raise SystemExit("at most 4 workers (lead, 2026-12-12)")
    if a.run:
        run(a.workers)
    if a.analyze:
        analyze()
