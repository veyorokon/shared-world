"""Gate 1, real rungs. Stages: download | download_extra | pairs | ladder | r2.
   uv run python run_real.py <stage>
R1 (reference ladder: language relatedness and corpus vary) and R2 (world varies: English by decade,
and same-era different-domain English)."""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")   # one BLAS thread per worker; parallelism is across draws
import datetime
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from shared_world import real
from shared_world.score import alignment

ROOT = Path(__file__).parent
DATA, VEC, RES = ROOT / "data", ROOT / "data" / "vec", ROOT / "results" / "real"

# defaults: unmeasured
N_PAIRS_CAP = 2000       # upper bound on n for compute time; settled by: the n-sweep (does ordering change up to the smallest surviving count?)
K = 10                   # the instrument's own default (score.K_NEIGHBORS); settled by: the k-sweep below
N_PERM = 1000            # the instrument's own default; settled by: rerun with a different seed

# measured
# (none)

# choice
SEEDS = list(range(10))              # random draws per pair
K_SWEEP = [3, 5, 10, 20, 50]         # neighbourhood sizes
N_SWEEP = [3, 4, 5, 6, 8, 10, 15, 25, 50, 100, 250, 500, 1000, 2000]   # paired-word counts, down to animal-sized repertoires
N_FREQ_BINS = 10                     # frequency-rank bins (equal-count among the drawn words) for the stratified null
SWEEP_LANGS = ["es", "zh"]
LADDER_LANGS = ["es", "fr", "de", "ru", "fi", "zh", "vi", "ja"]
MATCHED_GROUPS = {"es_zh": ["es", "zh"], "all_but_de": ["es", "fr", "ru", "fi", "zh", "vi", "ja"]}
DECADES = list(range(1800, 2000, 10))   # the file ends at 1990 (no 2000)
R2_ANCHOR = 1990
HIST_ZIP_URL = "https://snap.stanford.edu/historical_embeddings/eng-all_sgns.zip"
GLOVE = {"glove_wiki200": ("https://downloads.cs.stanford.edu/nlp/data/glove.6B.zip", "glove.6B.200d.txt"),
         "glove_twitter200": ("https://downloads.cs.stanford.edu/nlp/data/glove.twitter.27B.zip",
                              "glove.twitter.27B.200d.txt")}


def k_for(n):
    """k relative to n: the instrument's K, but never more than half of the other n-1 items, so that
    neighbourhoods are not the whole set (k = n-1 would give observed 1.0 and null 1.0 by construction)."""
    return max(1, min(K, (n - 1) // 2))


def freq_bins(ranks, n_bins=N_FREQ_BINS):
    """Equal-count bins of the frequency ranks of the drawn items."""
    order = np.argsort(np.argsort(np.asarray(ranks), kind="stable"), kind="stable")
    b = min(n_bins, len(ranks))
    return (order * b // len(ranks)).astype(int)


def stage_download():
    DATA.mkdir(exist_ok=True)
    for l in real.LANGS:
        try:
            real.download_vectors(l, VEC)
            print("vec ok", l, flush=True)
        except Exception as e:
            print("vec FAIL", l, repr(e), flush=True)
        if l != "en":
            try:
                real.download_dictionary(l, DATA / "dict")
                print("dict ok", l, flush=True)
            except Exception as e:
                print("dict FAIL", l, repr(e), flush=True)
    try:
        real.download_wikinews(VEC, DATA / "tmp")
        print("wikinews ok", flush=True)
    except Exception as e:
        print("wikinews FAIL", repr(e), flush=True)


def stage_download_extra():
    tmp = DATA / "tmp"
    try:
        z = tmp / "eng-all_sgns.zip"
        real.download_zip(HIST_ZIP_URL, z)
        if not (VEC / "hist_1990.npy").exists():
            real.extract_histwords(z, DECADES, VEC)
        z.unlink()
        print("ok histwords", flush=True)
    except Exception as e:
        print("FAIL histwords", repr(e), flush=True)
    for name, (url, member) in GLOVE.items():
        if (VEC / f"{name}.npy").exists():
            continue
        try:
            z = tmp / Path(url).name
            real.download_zip(url, z)
            real.extract_text_vectors_from_zip(z, member, VEC, name, dim=200, meta={"url": url})
            z.unlink()
            print("ok", name, flush=True)
        except Exception as e:
            print("FAIL", name, repr(e), flush=True)


def build_all():
    en_words, en_X = real.load_vectors(VEC, "en")
    langs = {}
    for l in LADDER_LANGS:
        if not (VEC / f"{l}.npy").exists() or not (DATA / "dict" / f"en-{l}.txt").exists():
            continue
        xw, xX = real.load_vectors(VEC, l)
        raw, skipped = real.read_dictionary(DATA / "dict" / f"en-{l}.txt")
        o2o = real.one_to_one(raw)
        pairs = real.build_pairs(o2o, en_words, xw)
        distinct = list(dict.fromkeys(raw))
        langs[l] = dict(X=xX, pairs=pairs, counts=dict(
            dict_lines=len(raw) + skipped, skipped_lines=skipped, distinct_pairs=len(distinct),
            both_in_vocab_before_rule=len(real.build_pairs(distinct, en_words, xw)),
            one_to_one=len(o2o), one_to_one_and_in_vocab=len(pairs), vocab_size=len(xw)))
    return en_words, en_X, langs


def common_english(langs, which):
    common = None
    for l in which:
        if l not in langs:
            continue
        s = {p[0] for p in langs[l]["pairs"]}
        common = s if common is None else common & s
    return sorted(common or [])


def stage_pairs():
    en_words, en_X, langs = build_all()
    out = {l: d["counts"] for l, d in langs.items()}
    out["_common_english_all_pairs"] = len(common_english(langs, LADDER_LANGS))
    for g, ls in MATCHED_GROUPS.items():
        out[f"_common_english_{g}"] = len(common_english(langs, ls))
    out["_min_surviving"] = min(d["counts"]["one_to_one_and_in_vocab"] for d in langs.values())
    print(json.dumps(out, indent=1))


def _score(args):
    """Both nulls for one draw: plain permutation and permutation within frequency-rank bins."""
    A, B, k, seed, strata, tag = args
    a = alignment(A, B, k=k, n_permutations=N_PERM, rng=np.random.default_rng(10_000 + seed))
    st = alignment(A, B, k=k, n_permutations=N_PERM, rng=np.random.default_rng(20_000 + seed), strata=strata)
    return dict(tag, seed=seed, **a.to_dict(), strat=st.to_dict())


def _run(jobs):
    with ProcessPoolExecutor(max_workers=16) as ex:
        return list(ex.map(_score, jobs, chunksize=1))


def _write(name, out):
    now = datetime.datetime.now().isoformat(timespec="seconds")
    out = dict(out, script=f"run_real.py {name}", argv=sys.argv, date=now, k=K, n_permutations=N_PERM, seeds=SEEDS,
               n_freq_bins=N_FREQ_BINS, vocab_size=real.VOCAB_SIZE)
    RES.mkdir(parents=True, exist_ok=True)
    p = RES / f"{name}_{now.replace(':', '')}.json"
    p.write_text(json.dumps(out, indent=1))
    print("wrote", p)


def stage_ladder():
    en_words, en_X, langs = build_all()
    min_surv = min(d["counts"]["one_to_one_and_in_vocab"] for d in langs.values())
    n_base = min(min_surv, N_PAIRS_CAP)
    jobs = []

    def add(en_rows, X_other, rank_rows, k, seed, **tag):
        # rank_rows: English frequency ranks (row index in the English vocabulary) of the drawn words
        jobs.append((en_X[en_rows], X_other, k, seed, freq_bins(rank_rows), tag))

    def sel_rows(d, sel):
        e = [p[2] for p in sel]
        return e, d["X"][[p[3] for p in sel]], e

    # (a) random draws from each pair's own surviving set
    for l, d in langs.items():
        for s in SEEDS:
            e, X, r = sel_rows(d, real.draw(d["pairs"], n_base, s))
            add(e, X, r, K, s, kind="ladder_random", lang=l, n=n_base)
    # (b) frequency-matched: the same English words for every language in the group
    matched_info = {}
    for g, ls in MATCHED_GROUPS.items():
        common = common_english(langs, ls)
        n_m = min(n_base, len(common))
        matched_info[g] = dict(langs=ls, n_common_english=len(common), n=n_m)
        for s in SEEDS:
            words = real.draw(common, n_m, s)
            for l in ls:
                byen = {p[0]: p for p in langs[l]["pairs"]}
                e, X, r = sel_rows(langs[l], [byen[w] for w in words])
                add(e, X, r, K, s, kind=f"ladder_matched_{g}", lang=l, n=n_m)
    # sweeps (random draws)
    for l in SWEEP_LANGS:
        d = langs[l]
        for k in K_SWEEP:
            for s in SEEDS:
                e, X, r = sel_rows(d, real.draw(d["pairs"], n_base, s))
                add(e, X, r, k, s, kind="k_sweep", lang=l, n=n_base)
        for n in [x for x in N_SWEEP if x <= len(d["pairs"])]:
            for s in SEEDS:
                e, X, r = sel_rows(d, real.draw(d["pairs"], n, s))
                add(e, X, r, k_for(n), s, kind="n_sweep_k_rule", lang=l, n=n)
                if n < 50:
                    add(e, X, r, 1, s, kind="n_sweep_k1", lang=l, n=n)
    # ceiling stand-in: English cc vs English wiki-news, same words (the en-es surviving English words)
    ctrl_info = None
    if (VEC / "en_wikinews.npy").exists():
        wn_words, wn_X = real.load_vectors(VEC, "en_wikinews")
        wn_idx = {w: i for i, w in enumerate(wn_words)}
        pool = [p for p in langs["es"]["pairs"] if p[0] in wn_idx]
        ctrl_n = min(n_base, len(pool))
        ctrl_info = dict(pool=len(pool), n=ctrl_n)
        for s in SEEDS:
            sel = real.draw(pool, ctrl_n, s)
            e = [p[2] for p in sel]
            add(e, wn_X[[wn_idx[p[0]] for p in sel]], e, K, s, kind="control_en_en_wikinews", lang="en_wikinews", n=ctrl_n)
    print(f"{len(jobs)} jobs, n_base={n_base}", flush=True)
    results = _run(jobs)
    _write("ladder", dict(n_base=n_base, min_surviving=min_surv, matched=matched_info, control_info=ctrl_info,
                          n_common_english_all=len(common_english(langs, LADDER_LANGS)),
                          counts={l: d["counts"] for l, d in langs.items()}, results=results))


def stage_r2():
    """World varies, language fixed: English by decade (HistWords SGNS, all-English) scored against R2_ANCHOR;
    plus same-era different-domain English (GloVe Wikipedia+Gigaword vs GloVe Twitter, 200d)."""
    jobs = []
    info = {}
    H = {d: real.load_vectors(VEC, f"hist_{d}") for d in DECADES if (VEC / f"hist_{d}.npy").exists()}
    if R2_ANCHOR in H:
        idx = {d: {w: i for i, w in enumerate(ws)} for d, (ws, _) in H.items()}
        anchor_words = H[R2_ANCHOR][0]
        pool = [w for w in anchor_words if all(w in idx[d] for d in H)]   # in anchor order = anchor frequency order
        n = min(N_PAIRS_CAP, len(pool))
        info["histwords"] = dict(decades=sorted(H), pool_all_decades=len(pool), n=n,
                                 vocab_sizes={d: len(H[d][0]) for d in H})
        rank = {w: i for i, w in enumerate(anchor_words)}
        for s in SEEDS:
            ws = real.draw(pool, n, s)
            r = [rank[w] for w in ws]
            A = H[R2_ANCHOR][1][[idx[R2_ANCHOR][w] for w in ws]]
            for d in sorted(H):
                if d == R2_ANCHOR:
                    continue
                B = H[d][1][[idx[d][w] for w in ws]]
                jobs.append((A, B, K, s, freq_bins(r), dict(kind="r2_decade", lang=f"{d}", n=n)))
        # small-n sweep for the most distant decade vs the nearest decade
        for n2 in [3, 5, 10, 25, 100, 500]:
            for s in SEEDS:
                ws = real.draw(pool, n2, s)
                r = [rank[w] for w in ws]
                A = H[R2_ANCHOR][1][[idx[R2_ANCHOR][w] for w in ws]]
                for d in (min(H), 1980):  # most distant decade and the nearest one
                    if d in H:
                        B = H[d][1][[idx[d][w] for w in ws]]
                        jobs.append((A, B, k_for(n2), s, freq_bins(r), dict(kind="r2_decade_nsweep", lang=f"{d}", n=n2)))
    if all((VEC / f"{g}.npy").exists() for g in GLOVE):
        gw, gX = real.load_vectors(VEC, "glove_wiki200")
        tw, tX = real.load_vectors(VEC, "glove_twitter200")
        ti = {w: i for i, w in enumerate(tw)}
        pool = [(i, ti[w]) for i, w in enumerate(gw) if w in ti]
        n = min(N_PAIRS_CAP, len(pool))
        info["glove_domain"] = dict(pool=len(pool), n=n)
        for s in SEEDS:
            sel = real.draw(pool, n, s)
            r = [a for a, _ in sel]
            jobs.append((gX[r], tX[[b for _, b in sel]], K, s, freq_bins(r), dict(kind="r2_domain", lang="glove_wiki_vs_twitter", n=n)))
    print(f"{len(jobs)} jobs {info}", flush=True)
    _write("r2", dict(info=info, results=_run(jobs)))


if __name__ == "__main__":
    {"download": stage_download, "download_extra": stage_download_extra, "pairs": stage_pairs,
     "ladder": stage_ladder, "r2": stage_r2}[sys.argv[1]]()
