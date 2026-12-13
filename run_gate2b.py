"""Gate 2b: the recoverability map (SPEC "Gate 2b contract").

A cell is one world setting: (family, items or bat profile, calls per item, noise, alpha, latent dim),
20 worlds, one seed per world from 100000 upward, never reused (asserted). In every world, on the
same item means:
  * view B's rows are shuffled by a seeded permutation (the methods never see the true order);
  * unpaired methods (anchors = 0): recover.ping_pong, recover.gromov_wasserstein_match;
  * anchored method for each anchor count in ANCHORS_GRID that leaves >= MIN_NON_ANCHORS items:
    recover.anchored_procrustes, anchors = the first `a` items of one seeded random order (nested);
  * reference (not a method): recover.procrustes_all_pairs (rotation fitted on the whole true pairing).
Readout (SPEC): accuracy = share of non-anchor items matched to their true counterpart; chance =
1 / (number of non-anchor items). The generator is shared_world/synth_items.py, unmodified; latent
dim is passed per cell (gate 2 fixed it at 16).

Usage:
  uv run python run_gate2b.py [--workers N]   run every cell not yet on disk (resumable)
  uv run python run_gate2b.py --plan          print the cell count and stop
  uv run python run_gate2b.py --analyze       R-null, R-known, maps, anchors, gate 2 comparison
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")   # one BLAS thread per worker; parallelism is across cells

import argparse
import datetime
import itertools
import json
import math
import multiprocessing as mp
import sys
import time
from pathlib import Path

import numpy as np
from scipy.stats import binom

from shared_world import synth_items, recover
from shared_world.meters import item_means
from run_gate2 import bat_counts   # the six bat count profiles exactly as gate 2 built them

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results" / "gate2b"
GATE2 = ROOT / "results" / "gate2"

# defaults: unmeasured
ITEMS_GRID = (4, 8, 16, 32, 64, 128, 256)          # gate 2's items axis; settled by: an items edge strictly inside for every method/dim reported, else extend
CALLS_GRID = (1, 16, 256)                          # subset of gate 2's calls axis; equal counts make calls an exact rescaling of noise (item-mean noise sd = noise / sqrt(calls), synth_items._calls), so 3 levels; settled by: the edge in noise/sqrt(calls) must agree across the 3 levels within one grid step
NOISE_GRID = (0.0,) + tuple(2.0 ** e for e in range(-6, 8))   # 0 (R-known) then 1/64 .. 128, factor 2; settled by: no recovery edge at either end
ANCHORS_GRID = (1, 2, 4, 8, 16, 32, 64, 128)       # settled by: for each latent dim the 0.5-crossing and the all-correct anchor count are inside the grid
MIN_NON_ANCHORS = 4                                # an anchor count is run only if >= 4 items stay unknown, so chance <= 0.25 is below the 0.5 crossing; settled by: none needed if the 0.5 crossing never falls in a cell with 4-7 unknowns (reported)
ALPHAS = (0.0, 0.6, 1.0)                           # null, gate 2's alpha-0.6 level, full sharing; settled by: an alpha edge needs a finer grid (reported as needing extension)
CALLS_AT_256_ITEMS = (1,)                          # budget thinning: Ping-Pong costs ~9 s per 256-item world (measured on this machine, 2026-12-12), so n = 256 runs at calls 1 only; calls is an exact rescaling of noise for equal counts (see CALLS_GRID); settled by: n = 256 edges at calls 16/256 equal the calls-1 edge shifted by log2(sqrt(calls)) grid steps
OVERLAY_LATENT_DIMS = (16,)                        # bat overlay at gate 2's latent dim only (budget); settled by: rerun overlay at 4 and 64 if the d=16 map edge moves by more than a grid step across d

# measured
# (none)

# choice  (fixed by SPEC "Gate 2b contract"; nothing else goes here)
N_WORLDS = 20                       # SPEC Gate 2b: 20 worlds per cell
SEED_BASE = 100000                  # SPEC Gate 2b: seeds of record from 100000, never reused
LATENT_DIMS = (4, 16, 64)           # SPEC Gate 2b: "the same map at latent dimension 4, 16, 64"
RECOVERY_EDGE = 0.5                 # SPEC Gate 2b R-map: edge = accuracy crossing 0.5
SIGNIFICANCE = 0.05                 # SPEC Gate 2b R-null: 0.05 / number of null cells

VIEW_DIM = synth_items.VIEW_DIM     # gate 2's D = 64, unchanged


def cells():
    """Every cell in a fixed order; seeds are assigned by position in this list (no reuse)."""
    out = []
    for d, n, c, noise, a in itertools.product(LATENT_DIMS, ITEMS_GRID, CALLS_GRID, NOISE_GRID, ALPHAS):
        if n == 256 and c not in CALLS_AT_256_ITEMS:
            continue
        out.append({"family": "map", "cond": f"n{n}_c{c}", "counts": [c] * n, "noise": noise,
                    "alpha": a, "latent_dim": d})
    for name, counts in bat_counts().items():
        for d, noise, a in itertools.product(OVERLAY_LATENT_DIMS, NOISE_GRID, ALPHAS):
            out.append({"family": "overlay", "cond": name, "counts": counts, "noise": noise,
                        "alpha": a, "latent_dim": d})
    for i, cell in enumerate(out):
        cell["seeds"] = list(range(SEED_BASE + i * N_WORLDS, SEED_BASE + (i + 1) * N_WORLDS))
        cell["cell_id"] = (f"{cell['family']}_{cell['cond']}_d{cell['latent_dim']}"
                           f"_noise{cell['noise']:g}_alpha{cell['alpha']:g}")
    return out


def anchor_counts(n):
    return [a for a in ANCHORS_GRID if n - a >= MIN_NON_ANCHORS]


def _score(pred, truth, known):
    rest = np.setdiff1d(np.arange(len(truth)), known)
    hits = int((pred[rest] == truth[rest]).sum())
    return {"hits": hits, "n_eval": int(len(rest)), "acc": hits / len(rest)}


def run_world(cell, seed):
    dials = synth_items.ItemDials(seed=seed, counts=[int(x) for x in cell["counts"]], alpha=cell["alpha"],
                                  noise=cell["noise"], latent_dim=cell["latent_dim"])
    obs, truth_rec = synth_items.generate(dials)
    A = item_means(obs["item_ids_a"], obs["calls_a"])
    B = item_means(obs["item_ids_b"], obs["calls_b"])
    n = len(A)
    rng = np.random.default_rng([seed, 2025])          # own stream; the generator uses SeedSequence(seed).spawn
    shuffle = rng.permutation(n)                        # B row r holds item shuffle[r]
    Bs = B[shuffle]
    truth = np.argsort(shuffle)                         # item i of A is row truth[i] of Bs
    order = rng.permutation(n)                          # anchors = first a items of this order (nested)
    res = {"seed": seed, "n": n}
    for name, f in recover.METHODS_UNPAIRED.items():
        t = time.time()
        res[name] = _score(f(A, Bs), truth, [])
        res[name]["sec"] = time.time() - t
    res["anchored"] = {}
    for a in anchor_counts(n):
        known = order[:a]
        res["anchored"][str(a)] = _score(recover.anchored_procrustes(A, Bs, np.c_[known, truth[known]]), truth, known)
    res["procrustes_all_pairs_reference"] = _score(
        recover.procrustes_all_pairs(A, Bs, np.c_[np.arange(n), truth]), truth, [])
    return res, truth_rec


def run_cell(cell):
    t0 = time.time()
    worlds, truths = [], []
    for s in cell["seeds"]:
        rec, tr = run_world(cell, s)
        worlds.append(rec)
        truths.append(tr)
    synth_items.write_truth(truths, OUT / "truth" / f"{cell['cell_id']}.json")
    out = {k: cell[k] for k in ("cell_id", "family", "cond", "noise", "alpha", "latent_dim", "seeds")}
    out.update(n_items=len(cell["counts"]), total_calls=int(sum(cell["counts"])),
               calls_min=int(min(cell["counts"])), calls_max=int(max(cell["counts"])),
               view_dim=VIEW_DIM, worlds=worlds, seconds=time.time() - t0,
               settings={"pingpong_fw_steps": recover.PINGPONG_FW_STEPS, "pingpong_alt_steps": recover.PINGPONG_ALT_STEPS,
                         "gw_distance": recover.GW_DISTANCE, "gw_max_iter": recover.GW_MAX_ITER, "gw_tol": recover.GW_TOL,
                         "min_non_anchors": MIN_NON_ANCHORS},
               provenance={"script": "run_gate2b.py", "argv": sys.argv,
                           "date": datetime.datetime.now().isoformat(timespec="seconds")})
    (OUT / cell["family"] / f"{cell['cell_id']}.json").write_text(json.dumps(out))
    return cell["cell_id"], out["seconds"]


# ---------------------------------------------------------------- analysis

def _load():
    rows = []
    for fam in ("map", "overlay"):
        rows += [json.loads(p.read_text()) for p in sorted((OUT / fam).glob("*.json"))]
    return rows


def _entries(r):
    """(method label, anchors, list of per-world score dicts) for every readout in a cell."""
    out = [(m, 0, [w[m] for w in r["worlds"]]) for m in recover.METHODS_UNPAIRED]
    for a in anchor_counts(r["n_items"]):
        out.append(("anchored", a, [w["anchored"][str(a)] for w in r["worlds"]]))
    out.append(("reference_all_pairs", r["n_items"], [w["procrustes_all_pairs_reference"] for w in r["worlds"]]))
    return out


def _acc(scores):
    return float(np.mean([s["acc"] for s in scores]))


def _edge(by_noise):
    """Largest noise with mean accuracy >= RECOVERY_EDGE; flags as in gate 2."""
    grid = sorted(by_noise)
    ok = [x for x in grid if by_noise[x] >= RECOVERY_EDGE]
    if not ok:
        return {"edge": None, "flag": "never"}
    e = max(ok)
    return {"edge": e, "flag": "at_top_edge" if e == grid[-1] else "inside",
            "monotone_below": all(by_noise[x] >= RECOVERY_EDGE for x in grid if x <= e)}


def _fmt(e):
    if e["edge"] is None:
        return "never"
    s = f"{e['edge']:g}" + ("^" if e["flag"] == "at_top_edge" else "")
    return s + ("" if e["monotone_below"] else "*")


def sigma_equivalent(noise, calls, alpha, d, D=VIEW_DIM):
    """Map a cell onto Even et al.'s model y = Q x + sigma z (x, z ~ N(0, I_d), noise on one side only).
    Item mean in view v = sqrt(D/d) * latent @ Q_v + (noise / sqrt(calls)) * e, e ~ N(0, I_D); view B's
    latent = sqrt(alpha) a + sqrt(1 - alpha) g. Dividing A by sqrt(D/d) and B by sqrt(alpha D/d), the
    in-subspace discrepancy per latent coordinate has variance (1 - alpha)/alpha + s^2 (d/D)(1 + 1/alpha),
    s = noise / sqrt(calls). Noise outside the d-dim subspace (D - d coordinates) is not in their model."""
    if alpha <= 0:
        return float("inf")
    s2 = noise ** 2 / calls
    return math.sqrt((1 - alpha) / alpha + s2 * (d / D) * (1 + 1 / alpha))


def published_thresholds(n, d):
    """Statements quoted from Even et al. 2024 (Table 1, sec. 1.1, Theorem 1). Constants given only where printed."""
    out = {"regime": "high (d >= 2 log n)" if d >= 2 * math.log(n) else ("log" if d >= math.log(n) / 2 else "low")}
    # Kunisky & Niles-Weed 2022 (Q known), as quoted by Even et al.: exact recovery if sigma^2 < (1/4 - eps) d / log n
    out["KNW_known_Q_exact_highdim_sigma"] = 0.5 * math.sqrt(d / math.log(n))
    a = d / math.log(n)
    # logarithmic regime d ~ a log n, Q known: ov = 1 - o(1) if sigma < ((2 e^{1/a} - 1)^2 - 1)^{-1/2}
    out["KNW_known_Q_almost_exact_log_sigma"] = ((2 * math.exp(1 / a) - 1) ** 2 - 1) ** -0.5
    # Wang et al. 2022 / Even et al. Table 1, low dim: almost exact overlap needs sigma << n^{-1/d} (order only)
    out["Wang_lowdim_order_sigma"] = n ** (-1 / d)
    # Even et al. Theorem 1 (d >= 2 log n, ML estimator): ov >= 1 - max(60 sigma^2, c1 d/n, c2 log n/(d log d));
    # the only printed constant gives ov >= 0.5 when sigma <= sqrt(0.5/60), other terms permitting
    out["Even_thm1_sigma_for_ov_half"] = math.sqrt(0.5 / 60) if d >= 2 * math.log(n) else None
    return out


def analyze():
    rows = _load()
    lines = []
    P = lines.append
    summary = {}
    P(f"cells loaded: {len(rows)} (map {sum(r['family'] == 'map' for r in rows)}, overlay {sum(r['family'] == 'overlay' for r in rows)})")

    # ---- R-null
    null_rows = [r for r in rows if r["alpha"] == 0.0]
    tests = []
    for r in null_rows:
        for m, a, sc in _entries(r):
            if m == "reference_all_pairs":
                continue
            hits, N = sum(s["hits"] for s in sc), sum(s["n_eval"] for s in sc)
            p0 = 1.0 / sc[0]["n_eval"]
            tests.append({"cell_id": r["cell_id"], "family": r["family"], "method": m, "anchors": a, "hits": hits,
                          "N": N, "chance": p0, "mean_acc": hits / N, "p": float(binom.sf(hits - 1, N, p0))})
    thr_cells = SIGNIFICANCE / max(1, len(null_rows))
    thr_tests = SIGNIFICANCE / max(1, len(tests))
    fail_cells = [t for t in tests if t["p"] < thr_cells]
    fail_tests = [t for t in tests if t["p"] < thr_tests]
    P(f"\n## R-null (alpha = 0): one-sided binomial on pooled matches, {len(null_rows)} null cells, {len(tests)} tests (cell x method x anchors)")
    P(f"divisor = null cells: threshold {thr_cells:.3g}, failing {len(fail_cells)}; divisor = tests: threshold {thr_tests:.3g}, failing {len(fail_tests)}")
    P(f"uncorrected p < 0.05: {sum(t['p'] < 0.05 for t in tests)}/{len(tests)} (expected about {0.05 * len(tests):.0f} if exact; the binomial is approximate for permutation matches)")
    for fam in ("map", "overlay"):
        ts = [t for t in tests if t["family"] == fam]
        if ts:
            ratio = np.array([t["mean_acc"] / t["chance"] for t in ts])
            P(f"{fam}: {len(ts)} tests; accuracy/chance mean {ratio.mean():.3f} max {ratio.max():.2f}; min p {min(t['p'] for t in ts):.3g}")
    P("lowest 10 p:")
    for t in sorted(tests, key=lambda t: t["p"])[:10]:
        P(f"  {t['cell_id']} {t['method']} a={t['anchors']}: acc {t['mean_acc']:.4f} vs chance {t['chance']:.4f}, p={t['p']:.3g}")
    summary["R_null"] = {"n_null_cells": len(null_rows), "n_tests": len(tests), "threshold_cells": thr_cells,
                         "threshold_tests": thr_tests, "failing_cells_divisor": [(t["cell_id"], t["method"], t["anchors"]) for t in fail_cells],
                         "failing_tests_divisor": [(t["cell_id"], t["method"], t["anchors"]) for t in fail_tests]}

    # ---- R-known
    P("\n## R-known: noise 0, alpha 1, anchors >= latent dim -> anchored accuracy 1.0 in every world")
    rk_total, rk_fail = 0, []
    for r in rows:
        if r["noise"] == 0.0 and r["alpha"] == 1.0:
            for a in anchor_counts(r["n_items"]):
                if a >= r["latent_dim"]:
                    accs = [w["anchored"][str(a)]["acc"] for w in r["worlds"]]
                    rk_total += 1
                    if min(accs) < 1.0:
                        rk_fail.append((r["cell_id"], a, min(accs)))
    P(f"cell x anchor combinations checked: {rk_total}; failing: {len(rk_fail)}" + "".join(f"\n  {x}" for x in rk_fail[:20]))
    summary["R_known"] = {"checked": rk_total, "failing": rk_fail}

    # ---- maps
    def table(method, anchors, d, alpha):
        g = {}
        for r in rows:
            if r["family"] == "map" and r["latent_dim"] == d and r["alpha"] == alpha:
                for m, a, sc in _entries(r):
                    if m == method and (anchors is None or a == anchors):
                        g.setdefault(r["cond"], {})[r["noise"]] = _acc(sc)
        return {c: _edge(bn) for c, bn in g.items()}, g

    summary["maps"] = {}
    P("\n## Recovery-edge maps: largest noise with mean accuracy >= 0.5 (rows items, columns calls per item)")
    P("(^ = still >= 0.5 at the top of the noise grid; * = below 0.5 at some lower noise; never = below 0.5 even at noise 0; - = not run)")
    specs = [("ping_pong", 0), ("gromov_wasserstein", 0)] + [("anchored", a) for a in (4, 16, 64)] + [("reference_all_pairs", None)]
    for alpha in (1.0, 0.6):
        for d in LATENT_DIMS:
            for m, a in specs:
                edges, accs = table(m, a, d, alpha)
                tag = f"{m}{'' if a in (0, None) else f'_a{a}'}_d{d}_alpha{alpha:g}"
                summary["maps"][tag] = {"edges": edges, "acc": {c: {f"{k:g}": v for k, v in bn.items()} for c, bn in accs.items()}}
                P(f"\n{tag}  | " + " | ".join(f"c{c}" for c in CALLS_GRID))
                for n in ITEMS_GRID:
                    P(f"n{n} | " + " | ".join(_fmt(edges[f"n{n}_c{c}"]) if f"n{n}_c{c}" in edges else "-" for c in CALLS_GRID))
                # items edge at each calls level: smallest n whose noise-0 accuracy >= 0.5
                ie = []
                for c in CALLS_GRID:
                    ok = [n for n in ITEMS_GRID if accs.get(f"n{n}_c{c}", {}).get(0.0, -1) >= RECOVERY_EDGE]
                    ie.append("none" if not ok else (f"{min(ok)}" + ("(grid bottom)" if min(ok) == ITEMS_GRID[0] else "")))
                P("smallest items with acc >= 0.5 at noise 0, per calls: " + ", ".join(ie))

    # accuracy-by-noise detail for one row per dim (n=64, c=1, alpha 1)
    P("\n## Accuracy by noise, n=64, c=1, alpha 1 (columns: noise)")
    P("method | " + " | ".join(f"{x:g}" for x in NOISE_GRID))
    for d in LATENT_DIMS:
        for m, a in specs:
            _, accs = table(m, a, d, 1.0)
            bn = accs.get("n64_c1", {})
            P(f"{m}{'' if a in (0, None) else f'_a{a}'} d{d} | " + " | ".join(f"{bn[x]:.2f}" if x in bn else "-" for x in NOISE_GRID))

    # ---- anchors needed vs latent dim
    P("\n## Anchors needed vs latent dim (map, alpha 1): smallest anchor count with mean acc >= 0.5 / with acc = 1.0 in all worlds")
    summary["anchors_needed"] = {}
    for n, c in ((64, 1), (128, 256), (256, 1)):
        P(f"n{n}_c{c}: rows latent dim, columns noise")
        P("d | " + " | ".join(f"{x:g}" for x in NOISE_GRID))
        for d in LATENT_DIMS:
            cs = []
            for noise in NOISE_GRID:
                r = next((r for r in rows if r["family"] == "map" and r["cond"] == f"n{n}_c{c}" and r["latent_dim"] == d
                          and r["alpha"] == 1.0 and r["noise"] == noise), None)
                if r is None:
                    cs.append("-")
                    continue
                half = [a for a in anchor_counts(n) if _acc([w["anchored"][str(a)] for w in r["worlds"]]) >= RECOVERY_EDGE]
                full = [a for a in anchor_counts(n) if min(w["anchored"][str(a)]["acc"] for w in r["worlds"]) == 1.0]
                cs.append(f"{min(half) if half else '>'}/{min(full) if full else '>'}")
                summary["anchors_needed"][f"n{n}_c{c}_d{d}_noise{noise:g}"] = {"half": min(half) if half else None,
                                                                              "all": min(full) if full else None}
            P(f"{d} | " + " | ".join(cs))
    P("('>' = not reached within the anchor grid, max anchors = n - 4 capped at 128)")

    # ---- recovery vs gate 2 detection
    g2 = json.loads((GATE2 / "summary.json").read_text())["G2b"] if (GATE2 / "summary.json").exists() else {}
    P("\n## Recovery edge (d = 16, gate 2's latent dim) next to gate 2 detection limit (count null, power >= 0.8); same n, calls, alpha")
    summary["recovery_vs_detection"] = {}
    for alpha in (1.0, 0.6):
        det = g2.get(f"map_alpha{alpha:g}_count_null", {})
        P(f"alpha {alpha:g}: cond | detection | ping_pong | GW | anchored a=16 | anchored a=64 | reference")
        rec = {f"{m}_{a}": table(m, a, 16, alpha)[0] for m, a in (("ping_pong", 0), ("gromov_wasserstein", 0), ("anchored", 16), ("anchored", 64), ("reference_all_pairs", None))}
        for n in ITEMS_GRID:
            for c in CALLS_GRID:
                cond = f"n{n}_c{c}"
                dl = det.get(cond)
                dls = "-" if dl is None else ("never" if dl["limit"] is None else f"{dl['limit']:g}")
                es = [rec[k].get(cond) for k in rec]
                P(f"  {cond} | {dls} | " + " | ".join("-" if e is None else _fmt(e) for e in es))
                summary["recovery_vs_detection"][f"{cond}_alpha{alpha:g}"] = {"detection": dl, **{k: rec[k].get(cond) for k in rec}}

    # ---- published thresholds
    P("\n## Unpaired edge vs published Gaussian-case statements (alpha 1). sigma_eq = in-subspace discrepancy sd mapped onto Even et al.'s y = Qx + sigma z")
    P("cond d | regime | sigma_eq at edge: ping_pong, GW, reference(Q fitted on all pairs) | KNW Q-known exact (high-dim) | KNW Q-known almost-exact (log) | n^-1/d (order) | Even Thm1 60sigma^2=0.5")
    summary["published"] = {}
    for d in LATENT_DIMS:
        e_pp, e_gw, e_ref = table("ping_pong", 0, d, 1.0)[0], table("gromov_wasserstein", 0, d, 1.0)[0], table("reference_all_pairs", None, d, 1.0)[0]
        for n in ITEMS_GRID:
            for c in (1,):
                cond = f"n{n}_c{c}"
                th = published_thresholds(n, d)
                sig = lambda e: "-" if e is None or e["edge"] is None else f"{sigma_equivalent(e['edge'], c, 1.0, d):.3g}"
                vals = [sig(x.get(cond)) for x in (e_pp, e_gw, e_ref)]
                t1 = th["Even_thm1_sigma_for_ov_half"]
                P(f"{cond} d{d} | {th['regime']} | {', '.join(vals)} | {th['KNW_known_Q_exact_highdim_sigma']:.3g} | "
                  f"{th['KNW_known_Q_almost_exact_log_sigma']:.3g} | {th['Wang_lowdim_order_sigma']:.3g} | {'-' if t1 is None else f'{t1:.3g}'}")
                summary["published"][f"{cond}_d{d}"] = {"thresholds": th, "sigma_eq_edge": dict(zip(("ping_pong", "gw", "reference"), vals))}
    P("(sigma_eq is the sigma one grid point at the edge; the true crossing lies between it and the next grid point up)")

    # ---- bat overlay
    P("\n## Bat overlay (real uneven count profiles, d = 16): recovery edge in noise per method")
    summary["overlay"] = {}
    for alpha in (1.0, 0.6):
        names = sorted({r["cond"] for r in rows if r["family"] == "overlay"})
        for name in names:
            rs = [r for r in rows if r["family"] == "overlay" and r["cond"] == name and r["alpha"] == alpha]
            if not rs:
                continue
            r0 = rs[0]
            row = {}
            for r in rs:
                for m, a, sc in _entries(r):
                    if m == "anchored" and a not in (4, 16, 64):
                        continue
                    key = m + ("" if m != "anchored" else f"_a{a}")
                    row.setdefault(key, {})[r["noise"]] = _acc(sc)
            edges = {k: _edge(v) for k, v in row.items()}
            summary["overlay"][f"{name}_alpha{alpha:g}"] = {"n_items": r0["n_items"], "total_calls": r0["total_calls"],
                                                           "edges": edges, "acc": {k: {f"{x:g}": y for x, y in v.items()} for k, v in row.items()}}
            P(f"alpha {alpha:g} {name}: items {r0['n_items']}, calls {r0['total_calls']} (min {r0['calls_min']}, max {r0['calls_max']}) | "
              + " | ".join(f"{k} {_fmt(e)}" for k, e in edges.items()))

    text = "\n".join(lines)
    print(text)
    (OUT / "analysis.txt").write_text(text + "\n")
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1, default=float))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--analyze", action="store_true")
    ap.add_argument("--plan", action="store_true")
    args = ap.parse_args()
    if args.analyze:
        return analyze()
    allc = cells()
    seeds = [s for c in allc for s in c["seeds"]]
    assert len(seeds) == len(set(seeds)), "seed reused"
    assert min(seeds) >= SEED_BASE, "seed below the seeds of record"
    assert all(len(c["seeds"]) == N_WORLDS for c in allc)
    if args.plan:
        fam = {}
        for c in allc:
            fam[c["family"]] = fam.get(c["family"], 0) + 1
        print(f"{len(allc)} cells {fam}; seeds {min(seeds)}-{max(seeds)}")
        return
    for sub in ("truth", "map", "overlay"):
        (OUT / sub).mkdir(parents=True, exist_ok=True)
    todo = [c for c in allc if not (OUT / c["family"] / f"{c['cell_id']}.json").exists()]
    todo.sort(key=lambda c: -len(c["counts"]))       # largest worlds first so the pool's tail is short
    print(f"{len(todo)} of {len(allc)} cells to run (seeds {min(seeds)}-{max(seeds)}), {args.workers} workers", flush=True)
    t0 = time.time()
    with mp.get_context("spawn").Pool(args.workers, maxtasksperchild=20) as pool:
        for i, (cid, sec) in enumerate(pool.imap_unordered(run_cell, todo), 1):
            print(f"[{i}/{len(todo)}] {cid} {sec:.1f}s (wall {time.time() - t0:.0f}s)", flush=True)
    print(f"done in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
