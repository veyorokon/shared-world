"""Gate-1 synthetic sweeps (SPEC.md S1, S2 and the 2026-12-11 amendments).

Every cell: generate two corpora (shared_world.synth), seal the truth to its own JSON, train
SGNS embeddings per language from its corpus alone, read back only the declared pairing from
the sealed file, and score with shared_world.score.alignment (unmodified). Per cell this
records: the cross-language score with the full null and the frequency-stratified null, a
k-sweep, split-half noise ceilings for each language plus the half-vs-half cross score at the
same data size, and a small-n sweep over random subsets of the paired items.

Sweeps:
  S1   alpha x n_tokens x tau (tau is the noise dial: how strongly a word depends on the
       discourse; low tau = words nearly independent of context), several seeds per cell.
  S2   coverage at alpha=1 and one intermediate alpha; neighbours among shared items only
       AND among each language's full vocabulary.
  DOM  domain_shift at alpha=1.
  SKEW zipf_skew at alpha 0 and 1 (frequency confound check of the null cell).
  NULL 14 further independent worlds at alpha=0, largest data size (added after S1's three
       null-cell seeds at 8M/tau=2 gave Stouffer z=-2.69; cross score and both nulls only).
Usage: uv run python run_synth.py [--only S1,S2,DOM,SKEW] [--workers N]
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")   # one BLAS thread per worker process; parallelism is across cells

import argparse
import datetime
import itertools
import json
import multiprocessing as mp
import sys
import time
from pathlib import Path

import numpy as np

from shared_world import synth
from shared_world.score import alignment, knn_graph, Alignment, K_NEIGHBORS, N_PERMUTATIONS

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results" / "synth"

# defaults: unmeasured
N_FREQ_BINS = 10            # equal-count frequency-rank bins for the stratified null; settled by: rerun strata at 5 and 20 bins, verdict must not move
SMALL_N_DRAWS = 40          # random item subsets per (cell, n) in the small-n sweep; settled by: power estimate SE = sqrt(p(1-p)/draws), rerun at 160
SMALL_N_PERMUTATIONS = 200  # permutations per small-n score (n<=10 has at most 10! orderings); settled by: rerun at 1000
TAU_LOW = 1.0               # the "noisy" level of the noise dial (recovery 0.29 vs 0.52 at tau=2, 2M); settled by: a finer tau sweep

# measured
SECONDS_PER_CELL_2M = 41    # one alpha=1 cell, 2M tokens/language, d=50 (d=25: 44 s and 8M tokens: 154 s, 8 in parallel): gen 21.7 s, train x2 15.8 s, score 3.4 s (scratchpad time_cell.py, 2026-12-11, single process)

# choice
SIGNIFICANCE = 0.05         # SPEC: conventional threshold for S1's Spearman permutation p and the null-cell test
N_SPEARMAN_PERMUTATIONS = 10_000
K_SWEEP = (5, 10, 20, 50)
SMALL_N = (3, 4, 5, 7, 10, 20, 50)
SEEDS = (101, 102, 103)
S1_ALPHAS = (0.0, 0.2, 0.4, 0.6, 0.8, 1.0)
S1_TOKENS = (500_000, 2_000_000, 8_000_000)
S1_TAUS = (synth.SCALE_TAU, TAU_LOW)
S2_COVERAGES = (1.0, 0.75, 0.5, 0.25, 0.1)
S2_ALPHAS = (1.0, 0.5)
DOM_SHIFTS = (0.0, 0.25, 0.5, 0.75, 0.9)
SKEW_VALUES = (0.0, 2.0)
SKEW_ALPHAS = (0.0, 1.0)
BASE_TOKENS = 2_000_000
NULL_SEEDS = tuple(range(201, 215))
# SPEC "Gate 1 outcome and the pre-registered rerun": S1' = alpha 0, the 6 S1 conditions, 14 worlds each.
S1PRIME_SEEDS_SPEC = tuple(range(200, 214))    # as written in SPEC (201-213 overlap NULL_SEEDS: same worlds)
S1PRIME_SEEDS_FRESH = tuple(range(300, 314))   # unused anywhere before; fixed before any S1' result   # extra independent worlds for the null cell at the largest data size


def alignment_full_vocab(EA, EB, pair_a, pair_b, k, n_permutations, rng):
    """Same statistic and null as score.alignment, but each paired item's k neighbours are
    found among its language's WHOLE vocabulary (EA, EB: all embeddings; pair_a, pair_b: row
    indices of the paired items). A neighbour that has no counterpart can never match.
    With full coverage it equals score.alignment exactly (tests/test_synth.py)."""
    n = len(pair_a)
    GA, GB = knn_graph(np.asarray(EA, float), k), knn_graph(np.asarray(EB, float), k)
    GA, GB = GA[np.ix_(pair_a, pair_a)], GB[np.ix_(pair_b, pair_b)]   # neighbours that are paired
    observed = (GA & GB).sum() / (n * k)
    null = np.empty(n_permutations)
    for t in range(n_permutations):
        perm = rng.permutation(n)
        null[t] = (GA & GB[np.ix_(perm, perm)]).sum() / (n * k)
    sd = null.std(ddof=1)
    return Alignment(n=n, k=k, observed=float(observed), null_mean=float(null.mean()),
                     null_sd=float(sd), z=float((observed - null.mean()) / sd),
                     p=float((1 + (null >= observed).sum()) / (1 + n_permutations)))


def freq_bins(corpus, symbols):
    """Equal-count bins of observed frequency rank (from the corpus only)."""
    from collections import Counter
    cnt = Counter(itertools.chain.from_iterable(corpus))
    f = np.array([cnt[s] for s in symbols])
    rank = np.argsort(np.argsort(-f, kind="stable"), kind="stable")
    return (rank * N_FREQ_BINS) // len(symbols)


def split_halves(corpus):
    """Alternate sentences into two halves (documents are i.i.d. under the generator)."""
    return corpus[0::2], corpus[1::2]


def run_cell(spec):
    t0 = time.time()
    sweep, dials = spec["sweep"], synth.Dials(**spec["dials"])
    run_id = spec["run_id"]
    corpus_a, corpus_b, world = synth.generate(dials)
    truth_path = OUT / "truth" / f"{run_id}.json"
    synth.write_truth(world, truth_path)
    t_gen = time.time() - t0

    # ---- observations only from here (plus the declared pairing read from the sealed file)
    pairing = synth.read_pairing(truth_path)
    seed_a, seed_b = dials.seed * 10 + 1, dials.seed * 10 + 2
    dim = dials.latent_dim
    ea, eb = synth.train_embeddings(corpus_a, dim, seed_a), synth.train_embeddings(corpus_b, dim, seed_b)
    # a word that never occurs has no embedding: score only pairs observed in both corpora
    observed_pairs = [p for p in pairing if p[0] in ea.key_to_index and p[1] in eb.key_to_index]
    n_declared_pairs = len(pairing)
    pa, pb = [p[0] for p in observed_pairs], [p[1] for p in observed_pairs]
    obs_set = set(observed_pairs)
    keep = np.array([p in obs_set for p in pairing])
    A, B = ea[pa], eb[pb]
    t_train = time.time() - t0 - t_gen
    rng = np.random.default_rng(dials.seed + 7919)
    strata = freq_bins(corpus_a, pa)
    res = {"cross": alignment(A, B, K_NEIGHBORS, N_PERMUTATIONS, rng).to_dict(),
           "cross_freq_null": alignment(A, B, K_NEIGHBORS, N_PERMUTATIONS, rng, strata=strata).to_dict()}

    if sweep == "S2":
        res["cross_full_vocab"] = alignment_full_vocab(
            ea.vectors, eb.vectors, [ea.key_to_index[s] for s in pa], [eb.key_to_index[s] for s in pb],
            K_NEIGHBORS, N_PERMUTATIONS, rng).to_dict()

    if sweep == "S1":
        res["k_sweep"] = {str(k): alignment(A, B, k, N_PERMUTATIONS, rng).to_dict() for k in K_SWEEP}
        # split-half noise ceiling and the cross score at the same (half) data size
        a1, a2 = split_halves(corpus_a)
        b1, b2 = split_halves(corpus_b)
        ea1, ea2 = synth.train_embeddings(a1, dim, seed_a + 3), synth.train_embeddings(a2, dim, seed_a + 4)
        eb1, eb2 = synth.train_embeddings(b1, dim, seed_b + 3), synth.train_embeddings(b2, dim, seed_b + 4)
        res["ceiling_a_half"] = alignment(ea1[pa], ea2[pa], K_NEIGHBORS, N_PERMUTATIONS, rng).to_dict()
        res["ceiling_b_half"] = alignment(eb1[pb], eb2[pb], K_NEIGHBORS, N_PERMUTATIONS, rng).to_dict()
        res["cross_half"] = alignment(ea1[pa], eb1[pb], K_NEIGHBORS, N_PERMUTATIONS, rng).to_dict()
        # small n: random subsets of the paired items, every k from 1 to n-2 (k = n-1 is
        # trivially 1.0) capped at K_NEIGHBORS; power = fraction of draws with p < SIGNIFICANCE
        small = {}
        for n in SMALL_N:
            if n > len(pa):
                continue
            ks = range(1, min(n - 2, K_NEIGHBORS) + 1)
            rows = {str(k): [] for k in ks}
            for _ in range(SMALL_N_DRAWS):
                idx = rng.choice(len(pa), n, replace=False)
                for k in ks:
                    r = alignment(A[idx], B[idx], k, SMALL_N_PERMUTATIONS, rng)
                    rows[str(k)].append([r.observed, r.null_mean, r.z if np.isfinite(r.z) else None, r.p])
            small[str(n)] = rows
        res["small_n"] = small

    # diagnostic only, not part of the scoring chain: how well each embedding recovers its own
    # latent geometry (uses the in-memory world, never the sealed file)
    sh = world.shared[keep]
    res["diag_latent_vs_embedding_a"] = alignment(world.latent_a[sh], A, K_NEIGHBORS, 200, rng).observed
    res["diag_latent_a_vs_latent_b"] = alignment(world.latent_a[sh], world.latent_b[sh], K_NEIGHBORS, 200, rng).observed
    out = {"run_id": run_id, "sweep": sweep, "dials": dials.to_dict(), "seed": dials.seed,
           "embedding_seeds": [seed_a, seed_b], "n": len(pa), "n_declared_pairs": n_declared_pairs, "k": K_NEIGHBORS,
           "n_permutations": N_PERMUTATIONS, "n_freq_bins": N_FREQ_BINS, "results": res,
           "seconds": {"generate": t_gen, "train": t_train, "total": time.time() - t0},
           "provenance": {"script": "run_synth.py", "argv": sys.argv,
                          "date": datetime.datetime.now().isoformat(timespec="seconds")}}
    (OUT / sweep / f"{run_id}.json").write_text(json.dumps(out))
    return run_id, out["seconds"]["total"]


def specs(only):
    def mk(sweep, **kw):
        d = dict(n_tokens=BASE_TOKENS)
        d.update(kw)
        tag = "_".join(f"{k}{v}" for k, v in sorted(d.items()))
        return {"sweep": sweep, "run_id": f"{sweep}_{tag}", "dials": d}
    out = []
    if "S1" in only:
        out += [mk("S1", alpha=a, n_tokens=t, scale_tau=tau, seed=s)
                for t, tau, a, s in itertools.product(S1_TOKENS, S1_TAUS, S1_ALPHAS, SEEDS)]
    if "S2" in only:
        out += [mk("S2", alpha=a, coverage=c, seed=s) for a, c, s in itertools.product(S2_ALPHAS, S2_COVERAGES, SEEDS)]
    if "DOM" in only:
        out += [mk("DOM", alpha=1.0, domain_shift=m, seed=s) for m, s in itertools.product(DOM_SHIFTS, SEEDS)]
    if "SKEW" in only:
        out += [mk("SKEW", alpha=a, zipf_skew=z, seed=s) for a, z, s in itertools.product(SKEW_ALPHAS, SKEW_VALUES, SEEDS)]
    if "S1prime" in only:
        out += [mk("S1prime", alpha=0.0, n_tokens=t, scale_tau=tau, seed=s)
                for t, tau, s in itertools.product(S1_TOKENS, S1_TAUS, S1PRIME_SEEDS_SPEC + S1PRIME_SEEDS_FRESH)]
    if "NULL" in only:
        out += [mk("NULL", alpha=0.0, n_tokens=max(S1_TOKENS), scale_tau=synth.SCALE_TAU, seed=s) for s in NULL_SEEDS]
    # largest first so the pool's tail is short
    return sorted(out, key=lambda s: -s["dials"]["n_tokens"])


def _load(sweep):
    return [json.loads(p.read_text()) for p in sorted((OUT / sweep).glob("*.json"))]


def _ms(xs):
    xs = np.asarray(xs, float)
    return f"{xs.mean():.4f} ± {xs.std(ddof=1) if len(xs) > 1 else 0:.4f}"


def spearman_perm(x, y, rng):
    from scipy.stats import spearmanr
    rho = spearmanr(x, y).statistic
    null = np.array([spearmanr(rng.permutation(x), y).statistic for _ in range(N_SPEARMAN_PERMUTATIONS)])
    return float(rho), float((1 + (null >= rho).sum()) / (1 + N_SPEARMAN_PERMUTATIONS))


def analyze():
    """Print the tables REPORT_synth.md is written from; also saves results/synth/summary.json."""
    from scipy.stats import norm
    rng = np.random.default_rng(0)
    summary = {}
    lines = []
    P = lines.append
    s1 = _load("S1")
    if s1:
        P("## S1 cells (mean ± sd over seeds)")
        P("tokens | tau | alpha | obs | null | obs-null | z | z_freq_null | ceilA_half | ceilB_half | cross_half | latent_vs_emb")
        groups = {}
        for r in s1:
            d = r["dials"]
            groups.setdefault((d["n_tokens"], d["scale_tau"], d["alpha"]), []).append(r["results"])
        for (t, tau, a), rs in sorted(groups.items()):
            g = lambda f: [f(x) for x in rs]
            P(f"{t} | {tau} | {a} | {_ms(g(lambda x: x['cross']['observed']))} | {_ms(g(lambda x: x['cross']['null_mean']))} | "
              f"{_ms(g(lambda x: x['cross']['observed'] - x['cross']['null_mean']))} | {_ms(g(lambda x: x['cross']['z']))} | "
              f"{_ms(g(lambda x: x['cross_freq_null']['z']))} | {_ms(g(lambda x: x['ceiling_a_half']['observed']))} | "
              f"{_ms(g(lambda x: x['ceiling_b_half']['observed']))} | {_ms(g(lambda x: x['cross_half']['observed']))} | "
              f"{_ms(g(lambda x: x['diag_latent_vs_embedding_a']))}")
        P("\n## S1 verdict per (tokens, tau): Spearman(alpha, score) with permutation p; null cell (alpha=0) Stouffer z")
        verdict = {}
        for t, tau in sorted({(k[0], k[1]) for k in groups}):
            cells = [r for r in s1 if r["dials"]["n_tokens"] == t and r["dials"]["scale_tau"] == tau]
            al = np.array([r["dials"]["alpha"] for r in cells])
            row = {}
            for name, f in [("z", lambda x: x["cross"]["z"]),
                            ("obs_minus_null", lambda x: x["cross"]["observed"] - x["cross"]["null_mean"]),
                            ("z_freq_null", lambda x: x["cross_freq_null"]["z"])]:
                y = np.array([f(r["results"]) for r in cells])
                row[name] = spearman_perm(al, y, rng)
            zs0 = np.array([r["results"]["cross"]["z"] for r in cells if r["dials"]["alpha"] == 0])
            zf0 = np.array([r["results"]["cross_freq_null"]["z"] for r in cells if r["dials"]["alpha"] == 0])
            p0 = [r["results"]["cross"]["p"] for r in cells if r["dials"]["alpha"] == 0]
            st = zs0.sum() / np.sqrt(len(zs0))
            stf = zf0.sum() / np.sqrt(len(zf0))
            row["null_cell"] = {"z_per_seed": zs0.tolist(), "p_per_seed": p0, "stouffer_z": float(st),
                                "stouffer_p_two_sided": float(2 * norm.sf(abs(st))),
                                "freq_null_z_per_seed": zf0.tolist(), "freq_null_stouffer_z": float(stf),
                                "freq_null_stouffer_p_two_sided": float(2 * norm.sf(abs(stf)))}
            row["pass"] = bool(row["z"][0] > 0 and row["z"][1] < SIGNIFICANCE
                               and row["obs_minus_null"][0] > 0 and row["obs_minus_null"][1] < SIGNIFICANCE
                               and row["null_cell"]["stouffer_p_two_sided"] >= SIGNIFICANCE)
            verdict[f"{t}|{tau}"] = row
            P(f"tokens={t} tau={tau}: {json.dumps(row)}")
        summary["S1"] = verdict
        P("\n## k-sweep: Spearman(alpha, z) per k, per (tokens, tau); mean obs at alpha 0 and 1")
        for t, tau in sorted({(k[0], k[1]) for k in groups}):
            cells = [r for r in s1 if r["dials"]["n_tokens"] == t and r["dials"]["scale_tau"] == tau]
            al = np.array([r["dials"]["alpha"] for r in cells])
            for k in K_SWEEP:
                y = np.array([r["results"]["k_sweep"][str(k)]["z"] for r in cells])
                o = lambda a: np.mean([r["results"]["k_sweep"][str(k)]["observed"] for r in cells if r["dials"]["alpha"] == a])
                nm = np.mean([r["results"]["k_sweep"][str(k)]["null_mean"] for r in cells])
                rho, p = spearman_perm(al, y, rng)
                zs0 = [r["results"]["k_sweep"][str(k)]["z"] for r in cells if r["dials"]["alpha"] == 0]
                P(f"tokens={t} tau={tau} k={k}: rho={rho:.3f} p={p:.4f} obs(a=0)={o(0.0):.4f} obs(a=1)={o(1.0):.4f} null={nm:.4f} stouffer_z(a=0)={np.sum(zs0)/np.sqrt(len(zs0)):.2f}")
        P("\n## small n (S1 cells): per n, k: mean observed, mean null, power = fraction of draws with p<0.05, min attainable p")
        small = {}
        for r in s1:
            d = r["dials"]
            for n, byk in r["results"]["small_n"].items():
                for k, rows in byk.items():
                    small.setdefault((d["n_tokens"], d["scale_tau"], d["alpha"], int(n), int(k)), []).extend(rows)
        for key in sorted(small):
            rows = np.array([[x[0], x[1], x[3]] for x in small[key]], float)
            P(f"tokens={key[0]} tau={key[1]} alpha={key[2]} n={key[3]} k={key[4]}: obs={rows[:,0].mean():.3f} "
              f"null={rows[:,1].mean():.3f} power={np.mean(rows[:,2] < SIGNIFICANCE):.2f} min_p={rows[:,2].min():.3f} draws={len(rows)}")
    rs = _load("NULL")
    if rs:
        z = np.array([r["results"]["cross"]["z"] for r in rs])
        zf = np.array([r["results"]["cross_freq_null"]["z"] for r in rs])
        st, stf = z.sum() / np.sqrt(len(z)), zf.sum() / np.sqrt(len(zf))
        P(f"\n## NULL (alpha=0, {rs[0]['dials']['n_tokens']} tokens, tau={rs[0]['dials']['scale_tau']}, {len(rs)} new worlds)")
        P(f"z per world: {np.round(z, 2).tolist()}")
        P(f"mean z {z.mean():.3f} sd {z.std(ddof=1):.3f}; Stouffer z {st:.2f} p_two_sided {2 * norm.sf(abs(st)):.4f}; "
          f"freq-null Stouffer z {stf:.2f} p {2 * norm.sf(abs(stf)):.4f}; per-world p<0.05: {np.mean([r['results']['cross']['p'] < SIGNIFICANCE for r in rs]):.2f}")
        P(f"obs - latentAB overlap per world: {np.round([r['results']['cross']['observed'] - r['results']['diag_latent_a_vs_latent_b'] for r in rs], 4).tolist()}")
        summary["NULL"] = {"z": z.tolist(), "stouffer_z": float(st), "stouffer_p": float(2 * norm.sf(abs(st))),
                           "freq_null_stouffer_z": float(stf)}
    for sweep, dial, extra in [("S2", "coverage", "cross_full_vocab"), ("DOM", "domain_shift", None), ("SKEW", "zipf_skew", None)]:
        rs = _load(sweep)
        if not rs:
            continue
        P(f"\n## {sweep} (mean ± sd over seeds)")
        groups = {}
        for r in rs:
            groups.setdefault((r["dials"]["alpha"], r["dials"][dial]), []).append(r)
        for (a, v), cell in sorted(groups.items()):
            g = lambda f: [f(x["results"]) for x in cell]
            s = (f"alpha={a} {dial}={v} n={cell[0]['n']}: obs={_ms(g(lambda x: x['cross']['observed']))} "
                 f"null={_ms(g(lambda x: x['cross']['null_mean']))} z={_ms(g(lambda x: x['cross']['z']))} "
                 f"z_freq_null={_ms(g(lambda x: x['cross_freq_null']['z']))} latent_vs_emb={_ms(g(lambda x: x['diag_latent_vs_embedding_a']))}")
            if extra:
                s += (f" | full-vocab: obs={_ms(g(lambda x: x[extra]['observed']))} null={_ms(g(lambda x: x[extra]['null_mean']))} "
                      f"z={_ms(g(lambda x: x[extra]['z']))}")
            P(s)
    secs = [r["seconds"] for sw in ("S1", "S2", "DOM", "SKEW", "NULL") for r in _load(sw)]
    if secs:
        by_tok = {}
        for sw in ("S1", "S2", "DOM", "SKEW", "NULL"):
            for r in _load(sw):
                by_tok.setdefault((sw, r["dials"]["n_tokens"]), []).append(r["seconds"]["total"])
        P("\n## per-cell seconds (in the parallel run)")
        for k, v in sorted(by_tok.items()):
            P(f"{k}: mean {np.mean(v):.0f}s max {np.max(v):.0f}s cells {len(v)}")
    text = "\n".join(lines)
    print(text)
    (OUT / "summary.txt").write_text(text)
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="S1,S2,DOM,SKEW")
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--analyze", action="store_true")
    args = ap.parse_args()
    if args.analyze:
        return analyze()
    only = args.only.split(",")
    for sub in ["truth"] + only:
        (OUT / sub).mkdir(parents=True, exist_ok=True)
    todo = [s for s in specs(only) if not (OUT / s["sweep"] / f"{s['run_id']}.json").exists()]
    print(f"{len(todo)} cells, {args.workers} workers", flush=True)
    t0 = time.time()
    with mp.get_context("spawn").Pool(args.workers, maxtasksperchild=1) as pool:
        for i, (rid, sec) in enumerate(pool.imap_unordered(run_cell, todo), 1):
            print(f"[{i}/{len(todo)}] {rid} {sec:.0f}s (wall {time.time() - t0:.0f}s)", flush=True)
    print(f"done in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
