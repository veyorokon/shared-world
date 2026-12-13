"""Gate 2: map the detectability edge, then place the bat item sets on it (SPEC "Gate 2 contract"
and "Gate 2 amendment").

Families of cells (each cell = 20 worlds, one seed per world, seeds from 400 upward, never reused):
  map            items x calls-per-item (equal per item) x noise x alpha
  overlay        the six bat conditions (real, uneven calls-per-item vectors from
                 data/bats/Annotations.csv via meters.bat_item_ids) x noise x alpha
  overlay_equal  for each bat condition, the equal-count world with the same item count and
                 calls per item = round(total calls / items), x noise x alpha
Per world: generate (shared_world.synth_items), seal the truth, compute item means from the
observations only, score with shared_world.score.alignment (unmodified) under the plain null and
under the count-stratified null (permutation within equal-count bins of the observed per-item
call count; ties kept in one bin, so equal-count cells have one stratum), and record meters.

Usage:
  uv run python run_gate2.py [--workers N]      run every cell not yet on disk
  uv run python run_gate2.py --analyze          rebuild G2a / G2b / overlay tables from results/gate2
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
from scipy.stats import rankdata

from shared_world import synth_items
from shared_world.meters import meters, item_means, bat_item_ids
from shared_world.score import alignment, N_PERMUTATIONS
from run_real import k_for   # house k rule, run_real.py:46-49 (k = max(1, min(10, (n-1)//2)))

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results" / "gate2"
ANNOTATIONS = ROOT / "data" / "bats" / "Annotations.csv"

# defaults: unmeasured
ITEMS_GRID = (4, 8, 16, 32, 64, 128, 256)          # settled by: an items edge strictly inside (not at 4 or 256) for every calls level
CALLS_GRID = (1, 4, 16, 64, 256, 1024)             # settled by: the noise detection limit is inside NOISE_GRID at both ends of this axis
NOISE_GRID = tuple(2.0 ** e for e in range(-3, 9))  # 0.125 .. 256, factor 2; settled by: no detection limit at either end of the grid
N_COUNT_BINS = 10    # equal-count bins of per-item call count for the stratified null (run_synth's N_FREQ_BINS default); settled by: rerun G2a at 5 and 20 bins, verdict must not move

# measured
# (none)

# choice  (copied from SPEC "Gate 2 contract" / "amendment", owner-approved there; not added by the builder)
SIGNIFICANCE = 0.05            # SPEC: conventional test size (Cohen 1988)
POWER_REQUIRED = 0.8           # SPEC: conventional power (Cohen 1988)
N_WORLDS = 20                  # SPEC: 20 worlds per cell
SEED_BASE = 400                # SPEC: seeds of record from 400 upward, one per world
ALPHAS = (0.0, 0.6, 1.0)       # SPEC: null cell, the alpha-0.6 certificate, alpha 1
BAT_CONDITIONS = tuple(itertools.product(("all_known", "ids_known"), (10, 50, 100)))   # SPEC: the six bat conditions


def count_bins(counts, n_bins=N_COUNT_BINS):
    """Equal-count bins of the call counts; tied counts share a bin (bin of their lowest rank)."""
    counts = np.asarray(counts)
    r = rankdata(counts, method="min") - 1
    b = min(n_bins, len(counts))
    return (r * b // len(counts)).astype(int)


def bat_counts():
    out = {}
    for subset, m in BAT_CONDITIONS:
        ids, labels = bat_item_ids(ANNOTATIONS, subset, m)
        out[f"{subset}_ge{m}"] = np.bincount(ids).tolist()
    return out


def cells():
    """Every cell in a fixed order; seeds are assigned by position in this list (no reuse)."""
    out = []
    for n, c, noise, a in itertools.product(ITEMS_GRID, CALLS_GRID, NOISE_GRID, ALPHAS):
        out.append({"family": "map", "cond": f"n{n}_c{c}", "counts": [c] * n, "noise": noise, "alpha": a})
    bats = bat_counts()
    for name, counts in bats.items():
        for noise, a in itertools.product(NOISE_GRID, ALPHAS):
            out.append({"family": "overlay", "cond": name, "counts": counts, "noise": noise, "alpha": a})
    for name, counts in bats.items():
        n, c = len(counts), int(round(sum(counts) / len(counts)))
        for noise, a in itertools.product(NOISE_GRID, ALPHAS):
            out.append({"family": "overlay_equal", "cond": f"{name}_eq_n{n}_c{c}", "counts": [c] * n,
                        "noise": noise, "alpha": a})
    for i, cell in enumerate(out):
        cell["seeds"] = list(range(SEED_BASE + i * N_WORLDS, SEED_BASE + (i + 1) * N_WORLDS))
        cell["cell_id"] = f"{cell['family']}_{cell['cond']}_noise{cell['noise']:g}_alpha{cell['alpha']:g}"
    return out


def _scalar_meters(m):
    return {"n_items": m["n_items"], "n_samples": m["n_samples"],
            "views": [{k: v for k, v in x.items()} for x in m["views"]]}


def run_world(cell, seed):
    dials = synth_items.ItemDials(seed=seed, counts=[int(x) for x in cell["counts"]],
                                  alpha=cell["alpha"], noise=cell["noise"])
    obs, truth = synth_items.generate(dials)
    # ---- observations only from here: item ids per call and the calls themselves
    A = item_means(obs["item_ids_a"], obs["calls_a"])
    B = item_means(obs["item_ids_b"], obs["calls_b"])
    _, observed_counts = np.unique(obs["item_ids_a"], return_counts=True)
    n = len(A)
    k = k_for(n)
    strata = count_bins(observed_counts)
    plain = alignment(A, B, k, N_PERMUTATIONS, np.random.default_rng([seed, 1]))
    strat = alignment(A, B, k, N_PERMUTATIONS, np.random.default_rng([seed, 2]), strata=strata)
    m = meters(obs["item_ids_a"], [obs["calls_a"]], seed=seed)
    mb = meters(obs["item_ids_b"], [obs["calls_b"]], seed=seed + 1)
    rec = {"seed": seed, "n": n, "k": k, "n_strata": int(len(np.unique(strata))),
           "plain": plain.to_dict(), "count_null": strat.to_dict(),
           "meters_a": m["views"][0], "meters_b": mb["views"][0]}
    return rec, truth


def run_cell(cell):
    t0 = time.time()
    worlds, truths = [], []
    for s in cell["seeds"]:
        rec, truth = run_world(cell, s)
        worlds.append(rec)
        truths.append(truth)
    synth_items.write_truth(truths, OUT / "truth" / f"{cell['cell_id']}.json")
    ids = np.repeat(np.arange(len(cell["counts"])), cell["counts"])
    out = {"cell_id": cell["cell_id"], "family": cell["family"], "cond": cell["cond"],
           "n_items": len(cell["counts"]), "total_calls": int(sum(cell["counts"])),
           "count_meters": meters(ids)["counts"], "noise": cell["noise"], "alpha": cell["alpha"],
           "seeds": cell["seeds"], "n_permutations": N_PERMUTATIONS, "n_count_bins": N_COUNT_BINS,
           "latent_dim": synth_items.LATENT_DIM, "view_dim": synth_items.VIEW_DIM,
           "k_rule": "run_real.k_for: max(1, min(10, (n-1)//2))", "worlds": worlds,
           "seconds": time.time() - t0,
           "provenance": {"script": "run_gate2.py", "argv": sys.argv,
                          "date": datetime.datetime.now().isoformat(timespec="seconds")}}
    (OUT / cell["family"] / f"{cell['cell_id']}.json").write_text(json.dumps(out))
    return cell["cell_id"], out["seconds"]


# ---------------------------------------------------------------- analysis

def _load():
    rows = []
    for fam in ("map", "overlay", "overlay_equal"):
        rows += [json.loads(p.read_text()) for p in sorted((OUT / fam).glob("*.json"))]
    return rows


def _stouffer(zs):
    from scipy.stats import norm
    z = np.array([x for x in zs if x is not None and np.isfinite(x)], float)
    if len(z) == 0:
        return float("nan"), float("nan"), 0
    st = z.sum() / np.sqrt(len(z))
    return float(st), float(2 * norm.sf(abs(st))), len(z)


def _power(cell, null):
    return float(np.mean([w[null]["p"] < SIGNIFICANCE for w in cell["worlds"]]))


def _detection_limit(by_noise):
    """by_noise: {noise: power}. Largest noise with power >= POWER_REQUIRED (SPEC G2b), with edge flags."""
    ok = [nz for nz, p in by_noise.items() if p >= POWER_REQUIRED]
    if not ok:
        return {"limit": None, "flag": "never"}
    lim = max(ok)
    grid = sorted(by_noise)
    mono = all(by_noise[g] >= POWER_REQUIRED for g in grid if g <= lim)
    flag = "at_top_edge" if lim == grid[-1] else "inside"
    return {"limit": lim, "flag": flag, "monotone_below": mono}


def analyze():
    rows = _load()
    lines = []
    P = lines.append
    summary = {}
    null_rows = [r for r in rows if r["alpha"] == 0.0]
    n_null = len(null_rows)
    thr = SIGNIFICANCE / n_null if n_null else float("nan")
    P(f"cells loaded: {len(rows)}; null cells: {n_null}; Bonferroni threshold 0.05/{n_null} = {thr:.3g}")

    # ---- G2a
    g2a = []
    for r in null_rows:
        zp, pp, mp_ = _stouffer([w["plain"]["z"] for w in r["worlds"]])
        zc, pc, mc = _stouffer([w["count_null"]["z"] for w in r["worlds"]])
        g2a.append({"cell_id": r["cell_id"], "family": r["family"], "cond": r["cond"], "noise": r["noise"],
                    "plain_z": zp, "plain_p": pp, "count_z": zc, "count_p": pc, "n_finite_plain": mp_, "n_finite_count": mc})
    fail_c = [g for g in g2a if not (g["count_p"] >= thr)]
    fail_p = [g for g in g2a if not (g["plain_p"] >= thr)]
    nominal_c = sum(g["count_p"] < SIGNIFICANCE for g in g2a)
    P(f"\n## G2a (alpha=0). null of record = count-stratified. cells failing (p < {thr:.3g} or undefined): "
      f"count-null {len(fail_c)}/{n_null}, plain {len(fail_p)}/{n_null}. "
      f"count-null cells with p < 0.05 uncorrected: {nominal_c}/{n_null} (expected ~{0.05 * n_null:.0f} under the null)")
    for fam in ("map", "overlay", "overlay_equal"):
        gs = [g for g in g2a if g["family"] == fam]
        if not gs:
            continue
        zc = np.array([g["count_z"] for g in gs])
        zp = np.array([g["plain_z"] for g in gs])
        P(f"{fam}: {len(gs)} cells; Stouffer z count-null mean {np.nanmean(zc):+.2f} sd {np.nanstd(zc):.2f} "
          f"min {np.nanmin(zc):+.2f} max {np.nanmax(zc):+.2f}; min p {min(g['count_p'] for g in gs):.3g} | "
          f"plain mean {np.nanmean(zp):+.2f} min p {min(g['plain_p'] for g in gs):.3g}")
    P("lowest 10 count-null p:")
    for g in sorted(g2a, key=lambda g: g["count_p"])[:10]:
        P(f"  {g['cell_id']}: count z={g['count_z']:+.2f} p={g['count_p']:.3g} | plain z={g['plain_z']:+.2f} p={g['plain_p']:.3g}")
    if fail_c:
        P("FAILING count-null cells:")
        for g in fail_c:
            P(f"  {g['cell_id']}: z={g['count_z']} p={g['count_p']}")
    if fail_p:
        P(f"plain-null failing cells ({len(fail_p)}), first 10:")
        for g in sorted(fail_p, key=lambda g: g["plain_p"])[:10]:
            P(f"  {g['cell_id']}: z={g['plain_z']:+.2f} p={g['plain_p']:.3g}")
    summary["G2a"] = {"threshold": thr, "n_null_cells": n_null, "failing_count_null": [g["cell_id"] for g in fail_c],
                      "failing_plain": [g["cell_id"] for g in fail_p], "cells": g2a}

    # ---- G2b
    def group(fam, alpha):
        d = {}
        for r in rows:
            if r["family"] == fam and r["alpha"] == alpha:
                d.setdefault(r["cond"], {})[r["noise"]] = r
        return d

    summary["G2b"] = {}
    for alpha in (1.0, 0.6):
        for null in ("count_null", "plain"):
            g = group("map", alpha)
            tag = f"map_alpha{alpha:g}_{null}"
            dl = {c: _detection_limit({nz: _power(r, null) for nz, r in byn.items()}) for c, byn in g.items()}
            summary["G2b"][tag] = dl
            if null != "count_null":
                continue
            P(f"\n## Detection-limit map, alpha={alpha:g}, null of record (count-stratified): largest noise with power >= 0.8")
            P("items \\ calls | " + " | ".join(str(c) for c in CALLS_GRID))
            for n in ITEMS_GRID:
                cellstr = []
                for c in CALLS_GRID:
                    x = dl.get(f"n{n}_c{c}")
                    if x is None:
                        cellstr.append("-")
                    elif x["limit"] is None:
                        cellstr.append("never")
                    else:
                        s = f"{x['limit']:g}"
                        s += "^" if x["flag"] == "at_top_edge" else ""
                        s += "" if x["monotone_below"] else "*"
                        cellstr.append(s)
                P(f"{n} | " + " | ".join(cellstr))
            P("(^ = detectable at the top of the noise grid: grid edge; * = power dips below 0.8 at some lower noise; never = not even at noise 0.125)")
        # power at each noise for map rows, alpha fixed (compact): power by noise for calls=16 and 256
    P("\n## Map power by noise (count null), alpha 1: rows items x calls, columns noise")
    P("cond | " + " | ".join(f"{x:g}" for x in NOISE_GRID))
    g = group("map", 1.0)
    for n in ITEMS_GRID:
        for c in CALLS_GRID:
            byn = g.get(f"n{n}_c{c}", {})
            P(f"n{n}_c{c} | " + " | ".join(f"{_power(byn[x], 'count_null'):.2f}" if x in byn else "-" for x in NOISE_GRID))

    # ---- overlay vs equal-count neighbour
    P("\n## Bat overlay cells vs equal-count neighbour (same items, calls = round(total/items)); count-stratified null")
    summary["overlay"] = {}
    for alpha in (1.0, 0.6):
        ov, eq = group("overlay", alpha), group("overlay_equal", alpha)
        for name in sorted(ov):
            eqname = next((e for e in eq if e.startswith(name + "_eq_")), None)
            r0 = next(iter(ov[name].values()))
            dl_o = _detection_limit({nz: _power(r, "count_null") for nz, r in ov[name].items()})
            dl_p = _detection_limit({nz: _power(r, "plain") for nz, r in ov[name].items()})
            row = {"n_items": r0["n_items"], "total_calls": r0["total_calls"], "counts_min": r0["count_meters"]["min"],
                   "counts_median": r0["count_meters"]["median"], "counts_max": r0["count_meters"]["max"],
                   "dl_overlay": dl_o, "dl_overlay_plain": dl_p,
                   "power_overlay": {f"{nz:g}": _power(r, "count_null") for nz, r in sorted(ov[name].items())}}
            if eqname:
                dl_e = _detection_limit({nz: _power(r, "count_null") for nz, r in eq[eqname].items()})
                row.update(equal=eqname, dl_equal=dl_e,
                           power_equal={f"{nz:g}": _power(r, "count_null") for nz, r in sorted(eq[eqname].items())})
            # noise meter at the detection limit (what gate 3 will measure from audio)
            if dl_o["limit"] is not None:
                ws = ov[name][dl_o["limit"]]["worlds"]
                row["split_half_r_at_limit"] = float(np.mean([w["meters_a"]["split_half_r"] for w in ws]))
                row["spearman_brown_at_limit"] = float(np.mean([w["meters_a"]["split_half_spearman_brown"] for w in ws]))
                row["anova_noise_at_limit"] = float(np.median([w["meters_a"]["noise_ratio_anova"] for w in ws]))
            summary["overlay"][f"{name}_alpha{alpha:g}"] = row
            fmt = lambda d: "never" if d["limit"] is None else f"{d['limit']:g}" + ("^" if d["flag"] == "at_top_edge" else "")
            P(f"alpha={alpha:g} {name}: items={row['n_items']} calls total={row['total_calls']} "
              f"min/median/max={row['counts_min']}/{row['counts_median']:g}/{row['counts_max']} | DL overlay={fmt(dl_o)} "
              f"(plain null {fmt(dl_p)}) | DL equal ({eqname})={fmt(row['dl_equal']) if eqname else '-'}"
              + (f" | split-half r at DL={row['split_half_r_at_limit']:.3f} SB={row['spearman_brown_at_limit']:.3f}"
                 f" anova-noise={row['anova_noise_at_limit']:.2f}" if "split_half_r_at_limit" in row else ""))
            P("   power by noise overlay: " + " ".join(f"{k}:{v:.2f}" for k, v in row["power_overlay"].items()))
            if eqname:
                P("   power by noise equal:   " + " ".join(f"{k}:{v:.2f}" for k, v in row["power_equal"].items()))

    # ---- meter check: does the ANOVA noise meter recover the dial on the map? (median over worlds)
    P("\n## Noise meter vs dial (map, alpha 1, calls >= 4, items 64): median ANOVA noise ratio and mean split-half r")
    for c in CALLS_GRID[1:]:
        byn = g.get(f"n64_c{c}", {})
        P(f"calls={c}: " + " ".join(
            f"{x:g}->{np.median([w['meters_a']['noise_ratio_anova'] for w in byn[x]['worlds']]):.2f}/r{np.mean([w['meters_a']['split_half_r'] for w in byn[x]['worlds']]):.2f}"
            for x in NOISE_GRID if x in byn))

    # ---- gate verdict
    bat_dl = [v["dl_overlay"] for k, v in summary["overlay"].items() if k.endswith("alpha1")]
    inside = any(d["flag"] == "inside" for d in bat_dl)
    P(f"\n## Gate 2: G2a holds (count null) = {not fail_c}; some bat condition has a detection limit inside the grid at alpha 1 = {inside}"
      f" -> {'PASS' if (not fail_c and inside) else 'NOT PASSED'}")
    summary["gate2_pass"] = bool(not fail_c and inside)
    text = "\n".join(lines)
    print(text)
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1, default=float))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--analyze", action="store_true")
    args = ap.parse_args()
    if args.analyze:
        return analyze()
    for sub in ("truth", "map", "overlay", "overlay_equal"):
        (OUT / sub).mkdir(parents=True, exist_ok=True)
    allc = cells()
    seeds = [s for c in allc for s in c["seeds"]]
    assert len(seeds) == len(set(seeds)) and min(seeds) >= SEED_BASE
    todo = [c for c in allc if not (OUT / c["family"] / f"{c['cell_id']}.json").exists()]
    # largest worlds first so the pool's tail is short
    todo.sort(key=lambda c: -len(c["counts"]) * max(1, sum(c["counts"]) // len(c["counts"])) ** 0.5)
    print(f"{len(todo)} of {len(allc)} cells to run (seeds {min(seeds)}-{max(seeds)}), {args.workers} workers", flush=True)
    t0 = time.time()
    with mp.get_context("spawn").Pool(args.workers, maxtasksperchild=20) as pool:
        for i, (cid, sec) in enumerate(pool.imap_unordered(run_cell, todo), 1):
            print(f"[{i}/{len(todo)}] {cid} {sec:.1f}s (wall {time.time() - t0:.0f}s)", flush=True)
    print(f"done in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
