"""Gate 2c: small-item recovery with an exhaustive estimator (SPEC "Gate 2c contract";
the contract is tests/contracts/test_gate2c.py).

A cell is (items n, shared fraction alpha, latent dim d, noise), one call per item in both views,
WORLDS_PER_CELL worlds, one seed per world from SEED_BASE upward, never reused (asserted). In every world:
  * view B's rows are shuffled by a seeded permutation (no estimator sees the true order);
  * an anchor order is drawn (seeded); anchors = the first a items of it (nested), a = 0 .. n - 2;
  * exhaustive.exhaustive_procrustes for every a (the estimator of record);
  * recover.ping_pong (unanchored) and recover.anchored_procrustes for every a >= 1 on the same world
    (the two method maps of gate 2b', for comparison);
  * stored: the predicted pairing in item space (pred_item[i] = view-B item matched to view-A item i;
    a hit is pred_item[i] == i), hits on the non-anchor items, and the exhaustive best / runner-up score.

Accuracy = hits / non-anchor items; exact recovery = every non-anchor item correct.

Usage:
  uv run python run_gate2c.py --time        time one world per item count (all estimators, all anchors)
  uv run python run_gate2c.py --plan        cell count, seeds, projected CPU time from --time figures
  uv run python run_gate2c.py [--workers N] run cells not yet on disk (resumable; atomic per cell)
  uv run python run_gate2c.py --analyze     results/gate2c/summary.json (contract schema + curves) and analysis.txt
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")   # one BLAS thread per worker; parallelism is across cells

import argparse
import datetime
import itertools
import json
import multiprocessing as mp
import sys
import time
from pathlib import Path

import numpy as np

from shared_world import synth_items, recover, exhaustive
from shared_world.meters import item_means

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results" / "gate2c"

# defaults: unmeasured
NOISE_GRID = (0.0, 0.125, 0.5, 2.0, 8.0)   # brief: "noise 0 plus a short geometric grid"; every 2nd point of gate 2b's factor-2 grid (run_gate2b.NOISE_GRID), thinned to fit the 1-hour budget; settled by: accuracy at 0.125 equal to noise 0 and at 8 at chance within one standard error in every (n, d) row, else extend the grid at that end

# measured
SEC_PER_WORLD_N9 = 1.7     # one world at n = 9, all anchors, all estimators, one BLAS thread: 1.24-1.68 s (this builder's timing run, 2026-12-12, scratchpad t_ex.py; `--time` reprints it); used only by --plan

# choice  (fixed by tests/contracts/test_gate2c.py or the gate 2c brief; nothing else goes here)
SEED_BASE = 300000                          # contract SEED_FLOOR: seeds of record start here
WORLDS_PER_CELL = 100                       # contract WORLDS_PER_CELL
TEST_SIZE = 0.05                            # contract TEST_SIZE (Bonferroni-divided over null tests); used only to print the verdict here
ITEMS = (4, 5, 6, 7, 8, 9)                  # brief: items 4 to 9
ALPHAS = (0.0, 0.2, 0.4, 0.6, 0.7, 0.8, 0.9, 1.0)   # brief: shared fraction grid
LATENT_DIMS = (2, 4, 16)                    # brief: latent dimension grid
CALLS = 1                                   # brief / SPEC gate 2c: equal counts only, one call per item
PUBLISHED_RHO2_THRESHOLD = 0.338 ** 0.5     # SPEC "Correction to the gate 2b reading": Niu, Schramm & Xu 2026 Thm 1.1, rho^2 > sqrt(0.338) (asymptotic, d >= polylog n); printed next to the curves, not tested


def anchor_counts(n):
    return list(range(0, n - 1))            # brief: anchors from 0 up to items minus 2


def cells():
    out = []
    for n, d, noise, a in itertools.product(ITEMS, LATENT_DIMS, NOISE_GRID, ALPHAS):
        out.append({"n_items": n, "latent_dim": d, "noise": noise, "alpha": a})
    for i, c in enumerate(out):
        c["seeds"] = list(range(SEED_BASE + i * WORLDS_PER_CELL, SEED_BASE + (i + 1) * WORLDS_PER_CELL))
        c["cell_id"] = f"n{c['n_items']}_d{c['latent_dim']}_noise{c['noise']:g}_alpha{c['alpha']:g}"
    return out


def check_seeds(allc):
    seeds = [s for c in allc for s in c["seeds"]]
    assert len(seeds) == len(set(seeds)), "seed reused"
    assert min(seeds) >= SEED_BASE, "seed below the seeds of record"
    assert all(len(c["seeds"]) == WORLDS_PER_CELL for c in allc)
    assert len({c["cell_id"] for c in allc}) == len(allc), "duplicate cell id"
    return seeds


def _score(pred_item, known):
    rest = np.setdiff1d(np.arange(len(pred_item)), known)
    hits = int((pred_item[rest] == rest).sum())
    return {"hits": hits, "n_eval": int(len(rest)), "exact": bool(hits == len(rest)),
            "pred_item": [int(x) for x in pred_item]}


def run_world(cell, seed):
    dials = synth_items.ItemDials(seed=seed, counts=[CALLS] * cell["n_items"], alpha=cell["alpha"],
                                  noise=cell["noise"], latent_dim=cell["latent_dim"])
    obs, _ = synth_items.generate(dials)
    A = item_means(obs["item_ids_a"], obs["calls_a"])
    B = item_means(obs["item_ids_b"], obs["calls_b"])
    n = len(A)
    rng = np.random.default_rng([seed, 2026])          # own stream; the generator uses SeedSequence(seed).spawn
    shuffle = rng.permutation(n)                        # row r of Bs holds item shuffle[r]
    Bs = B[shuffle]
    truth = np.argsort(shuffle)                         # item i of A is row truth[i] of Bs
    order = rng.permutation(n)
    res = {"seed": seed, "anchor_order": order.tolist(), "exhaustive": {}, "anchored": {}}
    t = time.time()
    for a in anchor_counts(n):
        known = order[:a]
        pred, info = exhaustive.exhaustive_procrustes(A, Bs, np.c_[known, truth[known]])
        pi = shuffle[pred]
        assert np.array_equal(pi[known], known)
        res["exhaustive"][str(a)] = {**_score(pi, known), "best": info["best"], "second": info["second"],
                                     "n_candidates": info["n_candidates"]}
    res["sec_exhaustive"] = time.time() - t
    res["ping_pong"] = _score(shuffle[recover.ping_pong(A, Bs)], [])
    for a in anchor_counts(n)[1:]:
        known = order[:a]
        res["anchored"][str(a)] = _score(shuffle[recover.anchored_procrustes(A, Bs, np.c_[known, truth[known]])], known)
    res["sec"] = time.time() - t
    return res


def run_cell(cell):
    t0 = time.time()
    worlds = [run_world(cell, s) for s in cell["seeds"]]
    out = {k: cell[k] for k in ("cell_id", "n_items", "latent_dim", "noise", "alpha", "seeds")}
    out.update(calls_per_item=CALLS, view_dim=synth_items.VIEW_DIM, worlds=worlds, seconds=time.time() - t0,
               settings={"pingpong_fw_steps": recover.PINGPONG_FW_STEPS, "pingpong_alt_steps": recover.PINGPONG_ALT_STEPS,
                         "anchors": anchor_counts(cell["n_items"]), "objective": "nuclear norm of A^T P B (exhaustive)"},
               provenance={"script": "run_gate2c.py", "argv": sys.argv,
                           "date": datetime.datetime.now().isoformat(timespec="seconds")})
    tmp = OUT / "cells" / f"{cell['cell_id']}.json.tmp"
    tmp.write_text(json.dumps(out))
    tmp.rename(OUT / "cells" / f"{cell['cell_id']}.json")
    return cell["cell_id"], out["seconds"]


def time_levels():
    """One world per item count; seeds outside the seeds of record (10**9 + n)."""
    out = {}
    for n in ITEMS:
        cell = {"n_items": n, "latent_dim": max(LATENT_DIMS), "noise": 1.0, "alpha": 0.6}
        t = time.time()
        run_world(cell, 10 ** 9 + n)
        out[n] = time.time() - t
        print(f"items {n}: {out[n]:.3f} s/world (all anchors, exhaustive + Ping-Pong + anchored)", flush=True)
    return out


def plan(per_world=None):
    allc = cells()
    seeds = check_seeds(allc)
    print(f"{len(allc)} cells, {len(allc) * WORLDS_PER_CELL} worlds; seeds {min(seeds)}-{max(seeds)}")
    if per_world is None:   # scale the measured n = 9 time by the candidate count sum_a (n - a)!
        from math import factorial
        cand = {n: sum(factorial(n - a) for a in anchor_counts(n)) for n in ITEMS}
        per_world = {n: SEC_PER_WORLD_N9 * cand[n] / cand[9] for n in ITEMS}
    cpu = sum(per_world[c["n_items"]] * WORLDS_PER_CELL for c in allc)
    print(f"projected CPU {cpu / 60:.1f} min; on 12 workers {cpu / 12 / 60:.1f} min (no load)")


# ---------------------------------------------------------------- analysis

def _load():
    return [json.loads(p.read_text()) for p in sorted((OUT / "cells").glob("*.json"))]


def _agg(entries):
    h = sum(e["hits"] for e in entries)
    N = sum(e["n_eval"] for e in entries)
    return {"hits": h, "n_eval": N, "acc": h / N, "exact": sum(e["exact"] for e in entries) / len(entries),
            "min_acc": min(e["hits"] / e["n_eval"] for e in entries)}


def analyze():
    from scipy.stats import binomtest
    rows = _load()
    seeds = [w["seed"] for r in rows for w in r["worlds"]]
    wpc = sorted({len(r["worlds"]) for r in rows})
    summary = {"seeds": {"min": min(seeds), "max": max(seeds), "unique": len(seeds) == len(set(seeds))},
               "worlds_per_cell": wpc[0] if len(wpc) == 1 else wpc,
               "null_tests": [], "known_tests": [], "curves": {}}
    L = []
    P = L.append
    P(f"cells loaded: {len(rows)} of {len(cells())}; worlds {len(seeds)}; seeds {min(seeds)}-{max(seeds)}, unique {summary['seeds']['unique']}")
    curves = {}
    for r in rows:
        n, d, x, al = r["n_items"], r["latent_dim"], r["noise"], r["alpha"]
        W = r["worlds"]
        for a in anchor_counts(n):
            ex_ = _agg([w["exhaustive"][str(a)] for w in W])
            ref = _agg([w["ping_pong"] for w in W]) if a == 0 else _agg([w["anchored"][str(a)] for w in W])
            margin = [w["exhaustive"][str(a)]["best"] - w["exhaustive"][str(a)]["second"] for w in W
                      if w["exhaustive"][str(a)]["second"] is not None]
            key = f"n{n}_d{d}_noise{x:g}_a{a}"
            curves.setdefault(key, {})[f"{al:g}"] = {
                "exhaustive_acc": ex_["acc"], "exhaustive_exact": ex_["exact"],
                ("pingpong_acc" if a == 0 else "anchored_acc"): ref["acc"],
                ("pingpong_exact" if a == 0 else "anchored_exact"): ref["exact"],
                "chance": 1.0 / (n - a), "min_margin": min(margin) if margin else None}
            cid = f"{r['cell_id']}_a{a}"
            if al == 0.0:
                summary["null_tests"].append({"cell": cid, "hits": ex_["hits"], "n_eval": ex_["n_eval"], "chance": 1.0 / (n - a)})
            if al == 1.0 and x == 0.0:
                summary["known_tests"].append({"cell": cid, "min_accuracy": ex_["min_acc"]})
    summary["curves"] = curves

    # ---- contract checks (printed; the contract test file is the verdict)
    nt = summary["null_tests"]
    thr = TEST_SIZE / max(1, len(nt))
    pv = {t["cell"]: binomtest(t["hits"], t["n_eval"], t["chance"], alternative="greater").pvalue for t in nt}
    fails = [c for c, p in pv.items() if p < thr]
    P(f"\n## C-null: {len(nt)} alpha = 0 cell x anchors tests (exhaustive), threshold {thr:.3g}; failing {len(fails)}")
    for c, p in sorted(pv.items(), key=lambda kv: kv[1])[:8]:
        t = next(t for t in nt if t["cell"] == c)
        P(f"  {c}: hits {t['hits']}/{t['n_eval']} (acc {t['hits'] / t['n_eval']:.3f}, chance {t['chance']:.3f}) p {p:.3g}")
    pp_null = [(k, v["0"]["pingpong_acc"], v["0"]["chance"]) for k, v in curves.items() if k.endswith("_a0") and "0" in v]
    if pp_null:
        P(f"  Ping-Pong at alpha 0 (reported, not tested): mean acc/chance ratio {np.mean([a / c for _, a, c in pp_null]):.3f} over {len(pp_null)} cells")
    kt = summary["known_tests"]
    bad = [t for t in kt if t["min_accuracy"] < 1.0]
    P(f"\n## C-known: {len(kt)} alpha = 1, noise = 0 cell x anchors (exhaustive); below 1.0: {len(bad)} {[t['cell'] for t in bad][:10]}")

    # ---- curves
    def table(title, rowkeys, fmt):
        P(f"\n## {title}")
        P("row | " + " | ".join(f"a={al:g}" for al in ALPHAS))
        for label, key in rowkeys:
            v = curves.get(key)
            if v is None:
                continue
            P(f"{label} | " + " | ".join(fmt(v[f'{al:g}']) if f"{al:g}" in v else "-" for al in ALPHAS))

    f2 = lambda q: f"{q:.2f}"
    for x in NOISE_GRID:
        P(f"\n######## noise {x:g}  (columns: shared fraction alpha; Theorem 1.1 asymptotic threshold alpha = rho^2 > {PUBLISHED_RHO2_THRESHOLD:.3f})")
        for d in LATENT_DIMS:
            rk = [(f"n{n} d{d}", f"n{n}_d{d}_noise{x:g}_a0") for n in ITEMS]
            table(f"d{d} noise {x:g}, no anchors: exhaustive acc / exact | Ping-Pong acc / exact", rk,
                  lambda v: f"{v['exhaustive_acc']:.2f}/{v['exhaustive_exact']:.2f} | {v['pingpong_acc']:.2f}/{v['pingpong_exact']:.2f}")
    for x in NOISE_GRID:
        for d in LATENT_DIMS:
            for n in ITEMS:
                rk = [(f"n{n} d{d} anchors {a}", f"n{n}_d{d}_noise{x:g}_a{a}") for a in anchor_counts(n)]
                table(f"vs anchors, n{n} d{d} noise {x:g}: exhaustive acc / exact (chance 1/(n-a)) | anchored-Procrustes acc (a>=1) or Ping-Pong (a=0)",
                      rk, lambda v: f"{v['exhaustive_acc']:.2f}/{v['exhaustive_exact']:.2f} | {v.get('anchored_acc', v.get('pingpong_acc')):.2f}")
    # where Ping-Pong beats exhaustive (accuracy), any cell
    beats = [(k, al, v["pingpong_acc"], v["exhaustive_acc"]) for k, vv in curves.items() if k.endswith("_a0")
             for al, v in vv.items() if v["pingpong_acc"] > v["exhaustive_acc"]]
    P(f"\n## cells (anchors 0) where Ping-Pong accuracy > exhaustive accuracy: {len(beats)} of {sum(len(v) for k, v in curves.items() if k.endswith('_a0'))}")
    for b in sorted(beats, key=lambda b: b[3] - b[2])[:15]:
        P(f"  {b[0]} alpha {b[1]}: Ping-Pong {b[2]:.3f} > exhaustive {b[3]:.3f}")
    text = "\n".join(L)
    print(text)
    (OUT / "analysis.txt").write_text(text + "\n")
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--analyze", action="store_true")
    ap.add_argument("--plan", action="store_true")
    ap.add_argument("--time", action="store_true")
    args = ap.parse_args()
    if args.analyze:
        return analyze()
    if args.time:
        return plan(time_levels())
    if args.plan:
        return plan()
    allc = cells()
    check_seeds(allc)
    (OUT / "cells").mkdir(parents=True, exist_ok=True)
    todo = [c for c in allc if not (OUT / "cells" / f"{c['cell_id']}.json").exists()]
    todo.sort(key=lambda c: -c["n_items"])            # largest worlds first so the pool's tail is short
    print(f"{len(todo)} of {len(allc)} cells to run, {args.workers} workers, pid {os.getpid()}", flush=True)
    t0 = time.time()
    with mp.get_context("spawn").Pool(args.workers, maxtasksperchild=20) as pool:
        for i, (cid, sec) in enumerate(pool.imap_unordered(run_cell, todo), 1):
            print(f"[{i}/{len(todo)}] {cid} {sec:.1f}s (wall {time.time() - t0:.0f}s)", flush=True)
    print(f"done in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
