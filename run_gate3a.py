"""Gate 3a: first certificate on real animal data (SPEC "Gate 3a contract"; contract tests/contracts/test_gate3a.py).

Pipeline: bat call audio -> frozen encoder (a view = encoder x speed) -> one mean-pooled vector per call ->
PERMANOVA pseudo-F (shared_world/certify.py) -> certifier (null, dose, real) per view and query.

Usage:
  uv run python -I run_gate3a.py --embed [--encoders aves_bio,hubert_base]
        audio -> results/gate3a/embeddings/<encoder>_<speed>.npy (+ calls.json); untrusted WAVs read as audio only
  uv run python -I run_gate3a.py --run [--workers N]
        null, dose and real tests for every (view, query) cell not yet on disk -> results/gate3a/cells/*.json
  uv run python -I run_gate3a.py --analyze
        results/gate3a/summary.json (contract schema + reported extras) and results/gate3a/analysis.txt

Calls: rows of data/bats/Annotations.csv in folder files220 with Emitter > 0 and Context != 0; each call is
samples Start..End of its WAV (shared_world/bat_calls.py).
Speeds: native = resample 250 kHz -> 16 kHz; slow3 = treat the samples as if recorded at 250/3 kHz, then
resample to 16 kHz (3x time expansion: every frequency divided by 3, duration x 3).
Queries: emitter (labels permuted freely); context_within_emitter (context labels permuted within emitter,
in pseudo-groupings and in every permutation test).
Null: REPEATS pseudo-groupings (labels shuffled within the query's strata), each a full permutation test.
Dose: one pseudo-group chosen uniformly among the pseudo-grouping's labels gets an effect of each shape at
doses 0, DOSE_START, 2 DOSE_START, ... until REPEATS of REPEATS tests detect it (p <= ALPHA) or DOSE_CAP doublings.
Real: the real grouping, permutation test with N_PERM_REAL permutations, plus PERMDISP (same strata).
Effect in dose units (standard addition): the dose at which the median pseudo-F of the seeded pseudo-groupings
equals the real pseudo-F; read on the measured curve of median pseudo-F against dose (the dose curve's own tests,
extended by further doublings with pseudo-F only, no p-values, when the real F lies above the curve's top);
interpolated linearly in log2(dose) between the two bracketing doses (linearly in dose when the lower one is 0).
No baseline subtraction: both the real pseudo-F and the curve include the no-effect level (~1); the dose-0
median pseudo-F is reported next to it as `baseline_pseudo_F`.
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "2")

import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))   # needed under `python -I` (no script dir on sys.path)

import argparse
import datetime
import json
import multiprocessing as mp
import time

import numpy as np

from shared_world import certify
from shared_world.bat_calls import call_list, read_clip

OUT = ROOT / "results" / "gate3a"
EMB = OUT / "embeddings"
DATA = ROOT / "data" / "bats"
AUDIO = DATA / "audio" / "files220"
MODELS = ROOT / "data" / "models"

# defaults: unmeasured
POOLING = "mean over final-layer frames"   # lead's brief; settled by: rerun with another layer / pooling, real F in dose units compared
CLIP_LENGTH_RULE = "whole annotated range, no padding or cropping"   # shortest clip 0.058 s (928 samples at 16 kHz, above the 400-sample receptive field), longest 10.7 s (32 s slowed, 1,600 frames); settled by: real F unchanged when clips are cropped to a fixed length

# measured
ENCODER_RATE = 16000  # both encoders' input rate (AVES README "AVES works with 16 KHz data"; torchaudio HUBERT_BASE sample_rate 16000)
AMPLITUDE = "int16 / 32768, no per-clip normalisation"   # source: AVES README example (no normalisation) and torchaudio HUBERT_BASE bundle (_normalize_waveform False)
WAV_RATE = 250000     # FileInfo/Metadata.pdf: 250 kHz; also asserted against every WAV header read in --embed
ENCODERS = {          # weights downloaded 2026-12-12; sha256 of the files as downloaded
    "aves_bio": {"weights": MODELS / "aves" / "aves-base-bio.torchaudio.pt",
                 "config": MODELS / "aves" / "aves-base-bio.torchaudio.model_config.json",
                 "url": "https://storage.googleapis.com/esp-public-files/ported_aves/aves-base-bio.torchaudio.pt",
                 "sha256": "7a7dfaff2ea0b617cae1d82d7831e766be2a9ac00e37962a26f0a1b285be2530",
                 "licence": "MIT (github.com/earthspecies/aves)", "layer": "transformer layer 12 of 12 (final)"},
    "hubert_base": {"weights": MODELS / "hubert" / "hubert_fairseq_base_ls960.pth", "config": None,
                    "url": "https://download.pytorch.org/torchaudio/models/hubert_fairseq_base_ls960.pth",
                    "sha256": "2809382725ea3b9b3d62c8e94168d7587923603cca5e05e50ed3fb65502c5b75",
                    "licence": "MIT (fairseq HuBERT weights) via torchaudio (BSD-2-Clause)",
                    "layer": "transformer layer 12 of 12 (final)"},
}

# choice
N_PERM = 199          # permutations per null/dose test; 199 is the 90-minute budget's projection (40 ms/test, scratchpad t.py); settled by: rerun one view's dose curves at 999, detections per dose must agree within binomial SE  # approved by owner 2026-12-13
N_PERM_REAL = 9999    # permutations for the real test and PERMDISP; settled by: p's Monte Carlo SE sqrt(p(1-p)/N_PERM_REAL) small against ALPHA at the observed p  # approved by owner 2026-12-13
DOSE_START = 1 / 64   # first nonzero dose (SD units for shifts, fractional spread change for scale); settled by: detection at DOSE_START within the null's binomial range in every curve (curve starts at the floor)  # approved by owner 2026-12-13
DOSE_CAP = 20         # doublings after DOSE_START (lead's brief); settled by: every curve reaching REPEATS of REPEATS detections before the cap  # approved by owner 2026-12-13
MIN_CALLS_PER_GROUP = 1   # no group is dropped (smallest group in files220: context 6, 4 calls); settled by: rerun with groups < 10 calls merged or dropped, null and real results unchanged within their SE  # approved by owner 2026-12-13
GROUP_CHOICE = "uniform over labels"   # the seeded pseudo-group is drawn uniformly over labels, not over calls; settled by: dose curves split by the drawn group's size  # approved by owner 2026-12-13
EFFECT_SUMMARY = "median"   # pseudo-F summary over REPEATS per dose for standard addition; settled by: same answer with the mean  # approved by owner 2026-12-13
SEED_FLOOR = 400000          # contract SEED_FLOOR; SPEC "Seeds from 400000."
REPEATS = 200                # contract REPEATS; SPEC "200 pseudo-groupings"
ALPHA = 0.05                 # contract ALPHA; SPEC "rejections must match the 5% level"
FOLDER = "files220"          # contract SUBSET_FOLDER; SPEC "Data: figshare folder files220"
SPEEDS = {"native": 1, "slow3": 3}   # contract SPEEDS; SPEC "plain-resampled and 3x time-expanded audio"
QUERIES = ("emitter", "context_within_emitter")   # contract QUERIES
SHAPES = certify.SHAPES      # contract SHAPES

N_DOSE_SLOTS = DOSE_CAP + 2  # dose 0 + DOSE_START * 2^0..2^DOSE_CAP
CELL_BLOCK = 1 + REPEATS + len(SHAPES) * N_DOSE_SLOTS * REPEATS   # seeds per cell: real, null, dose slots


def views():
    return [(f"{e}_{s}", e, s) for e in ENCODERS for s in SPEEDS]


def cells():
    return [(vi, qi, v[0], q) for vi, v in enumerate(views()) for qi, q in enumerate(QUERIES)]


def cell_seed_base(vi, qi):
    return SEED_FLOOR + (vi * len(QUERIES) + qi) * CELL_BLOCK


def dose_seed(base, si, j, r):
    return base + 1 + REPEATS + (si * N_DOSE_SLOTS + j) * REPEATS + r


# ---------------------------------------------------------------- embedding

def _load_model(name):
    import torch
    import torchaudio
    spec = ENCODERS[name]
    if spec["config"] is not None:
        cfg = json.loads(Path(spec["config"]).read_text())
        model = torchaudio.models.wav2vec2_model(**cfg, aux_num_out=None)
    else:
        model = torchaudio.models.hubert_base()
    state = torch.load(spec["weights"], map_location="cpu", weights_only=True)
    missing = model.load_state_dict(state, strict=True)
    model.eval()
    return model, missing


def embed(encoders):
    import hashlib
    import torch
    from scipy.signal import resample_poly
    EMB.mkdir(parents=True, exist_ok=True)
    calls = call_list(DATA / "Annotations.csv", DATA / "FileInfo.csv", FOLDER)
    (EMB / "calls.json").write_text(json.dumps(calls))
    dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    for name in encoders:
        spec = ENCODERS[name]
        h = hashlib.sha256(Path(spec["weights"]).read_bytes()).hexdigest()
        assert h == spec["sha256"], (name, h)
        model, _ = _load_model(name)
        model.to(dev)
        out = {s: [] for s in SPEEDS}
        frames = {s: [] for s in SPEEDS}
        t0 = time.time()
        for i, c in enumerate(calls):
            x, rate = read_clip(AUDIO / c["file_name"], c["start"], c["end"])
            assert rate == WAV_RATE, (c["file_name"], rate)
            for s, slow in SPEEDS.items():
                # source rate rate/slow -> ENCODER_RATE: up/down = ENCODER_RATE*slow / rate (exact rational)
                g = np.gcd(ENCODER_RATE * slow, rate)
                y = resample_poly(x, ENCODER_RATE * slow // g, rate // g).astype(np.float32)
                with torch.inference_mode():
                    feats, _ = model.extract_features(torch.from_numpy(y)[None].to(dev))
                    last = feats[-1][0]
                    out[s].append(last.mean(0).float().cpu().numpy())
                    frames[s].append(int(last.shape[0]))
            if i % 250 == 0:
                if dev.type == "mps":   # variable-length inputs leave one cached buffer per length (lead, 2026-12-12)
                    torch.mps.empty_cache()
                print(f"{name} {i}/{len(calls)} {time.time() - t0:.0f}s", flush=True)
        for s in SPEEDS:
            np.save(EMB / f"{name}_{s}.npy", np.stack(out[s]))
            np.save(EMB / f"{name}_{s}_frames.npy", np.array(frames[s]))
        print(f"{name} done {time.time() - t0:.0f}s on {dev}", flush=True)


# ---------------------------------------------------------------- certifier per cell

def _labels(calls, query):
    em = np.array([c["emitter"] for c in calls])
    if query == "emitter":
        return em, None
    return np.array([c["context"] for c in calls]), em


def _interp_effect(doses, med, F_real):
    doses, med = np.asarray(doses, float), np.asarray(med, float)
    if F_real <= med[0]:
        return 0.0, "real F at or below the dose-0 median"
    hit = np.flatnonzero(med >= F_real)
    if len(hit) == 0:
        return None, (f"censored: the median-F curve never reaches the real F {F_real:.3f} "
                      f"(curve max {med.max():.3f} at dose {doses[int(med.argmax())]:g}; last dose {doses[-1]:g})")
    j = int(hit[0])
    lo, hi = doses[j - 1], doses[j]
    w = (F_real - med[j - 1]) / (med[j] - med[j - 1])
    if lo == 0:
        return float(lo + w * (hi - lo)), "linear in dose between 0 and the first dose"
    return float(2 ** (np.log2(lo) + w * (np.log2(hi) - np.log2(lo)))), "linear in log2(dose) between bracketing doses"


def run_cell(arg):
    vi, qi, view, query = arg
    path = OUT / "cells" / f"{view}__{query}.json"
    if path.exists():
        return view, query, 0.0
    t0 = time.time()
    _, enc, speed = views()[vi]
    X = np.load(EMB / f"{enc}_{speed}.npy").astype(np.float64)
    calls = json.loads((EMB / "calls.json").read_text())
    labels, strata = _labels(calls, query)
    base = cell_seed_base(vi, qi)
    seeds_used = []

    rng = np.random.default_rng(base)
    seeds_used.append(base)
    real = certify.permanova(X, labels, N_PERM_REAL, rng, strata)
    disp = certify.permdisp(X, labels, N_PERM_REAL, rng, strata)

    null = []
    for r in range(REPEATS):
        s = base + 1 + r
        seeds_used.append(s)
        rng = np.random.default_rng(s)
        lab = certify.pseudo_grouping(labels, rng, strata)
        res = certify.permanova(X, lab, N_PERM, rng, strata)
        null.append({"seed": s, "F": res["F"], "p": res["p"]})

    pc1 = certify.first_pc(X)
    dose = []
    for si, shape in enumerate(SHAPES):
        tested, calib = [], []
        for j, d in enumerate(certify.dose_schedule(DOSE_START, DOSE_CAP)):
            saturated = bool(tested) and tested[-1]["detections"] == REPEATS
            if saturated:
                prev = calib[-1] if calib else tested[-1]
                if np.median(prev["F"]) >= real["F"]:
                    break
            reps = []
            for r in range(REPEATS):
                s = dose_seed(base, si, j, r)
                seeds_used.append(s)
                rng = np.random.default_rng(s)
                lab = certify.pseudo_grouping(labels, rng, strata)
                present = np.unique(lab)
                g = present[rng.integers(len(present))]
                direction = rng.normal(size=X.shape[1]) if shape == "shift_random" else pc1
                Y = certify.seed_effect(X, lab, g, shape, d, direction)
                if saturated:   # calibration extension: pseudo-F only, no test
                    reps.append({"seed": s, "F": certify.pseudo_F(Y, lab), "group": int(g), "n_group": int((lab == g).sum())})
                else:
                    res = certify.permanova(Y, lab, N_PERM, rng, strata)
                    reps.append({"seed": s, "F": res["F"], "p": res["p"], "group": int(g), "n_group": int((lab == g).sum())})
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
        eff, how = _interp_effect(curve_d, curve_m, real["F"])
        dose.append({"shape": shape, "tested": tested, "calibration_extension": calib,
                     "median_F_curve": {"doses": curve_d, "median_F": curve_m},
                     "effect_in_dose_units": eff, "effect_how": how})

    assert len(seeds_used) == len(set(seeds_used))
    out = {"view": view, "encoder": enc, "speed": speed, "query": query,
           "strata": None if strata is None else "emitter",
           "real": {**real, "permdisp": disp}, "null": null, "dose": dose,
           "seeds": seeds_used, "seconds": time.time() - t0,
           "settings": {"N_PERM": N_PERM, "N_PERM_REAL": N_PERM_REAL, "DOSE_START": DOSE_START, "DOSE_CAP": DOSE_CAP,
                        "REPEATS": REPEATS, "ALPHA": ALPHA, "GROUP_CHOICE": GROUP_CHOICE,
                        "EFFECT_SUMMARY": EFFECT_SUMMARY, "MIN_CALLS_PER_GROUP": MIN_CALLS_PER_GROUP},
           "provenance": {"script": "run_gate3a.py", "argv": sys.argv,
                          "date": datetime.datetime.now().isoformat(timespec="seconds")}}
    (OUT / "cells").mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(out))
    tmp.rename(path)
    return view, query, out["seconds"]


def run(workers):
    todo = cells()
    with mp.get_context("spawn").Pool(workers) as pool:
        for view, query, sec in pool.imap_unordered(run_cell, todo):
            print(f"{view} {query} {sec:.0f}s", flush=True)


# ---------------------------------------------------------------- analysis

def _cramers_v(a, b):
    from scipy.stats import chi2_contingency
    ua, ia = np.unique(a, return_inverse=True)
    ub, ib = np.unique(b, return_inverse=True)
    T = np.zeros((len(ua), len(ub)), int)
    np.add.at(T, (ia, ib), 1)
    chi2, p, _, _ = chi2_contingency(T)
    v = np.sqrt(chi2 / (T.sum() * (min(T.shape) - 1)))
    return T, ua, ub, float(v), float(p)


def analyze():
    rows = {(r["view"], r["query"]): r for r in
            (json.loads(p.read_text()) for p in sorted((OUT / "cells").glob("*.json")))}
    calls = json.loads((EMB / "calls.json").read_text())
    seeds = [s for r in rows.values() for s in r["seeds"]]
    L = []
    P = L.append
    em = np.array([c["emitter"] for c in calls])
    ctx = np.array([c["context"] for c in calls])
    lens = np.array([(c["end"] - c["start"] + 1) / WAV_RATE for c in calls])
    subset = {"folder": FOLDER, "n_calls": len(calls), "n_files": len({c["file_id"] for c in calls}),
              "n_emitters": int(len(np.unique(em))), "n_contexts": int(len(np.unique(ctx))),
              "calls_per_emitter": {int(k): int(v) for k, v in zip(*np.unique(em, return_counts=True))},
              "calls_per_context": {int(k): int(v) for k, v in zip(*np.unique(ctx, return_counts=True))},
              "clip_seconds_percentiles": {str(q): float(np.percentile(lens, q)) for q in (0, 5, 25, 50, 75, 95, 100)}}
    summary = {"seeds": {"min": min(seeds), "max": max(seeds), "unique": len(seeds) == len(set(seeds)), "n": len(seeds)},
               "subset": subset, "repeats": REPEATS, "alpha": ALPHA,
               "encoders": {k: {kk: str(vv) for kk, vv in v.items() if kk not in ("weights", "config")} | {"input_rate": ENCODER_RATE}
                            for k, v in ENCODERS.items()},
               "settings": {"N_PERM": N_PERM, "N_PERM_REAL": N_PERM_REAL, "DOSE_START": DOSE_START, "DOSE_CAP": DOSE_CAP,
                            "pooling": POOLING, "effect_in_dose_units": "dose where median seeded pseudo-F equals real pseudo-F; "
                            "log2-linear interpolation; no baseline subtraction (baseline_pseudo_F reported)"},
               "views": []}
    P(f"Gate 3a analysis ({datetime.datetime.now().isoformat(timespec='seconds')})")
    P(f"cells loaded {len(rows)} of {len(cells())}; seeds {min(seeds)}-{max(seeds)} n={len(seeds)} unique={summary['seeds']['unique']}")
    P(f"calls {subset['n_calls']} in {subset['n_files']} files; emitters {subset['n_emitters']}; contexts {subset['n_contexts']}")
    P(f"calls per emitter {subset['calls_per_emitter']}")
    P(f"calls per context {subset['calls_per_context']}")
    P("clip seconds percentiles " + ", ".join(f"p{k}={v:.3f}" for k, v in subset["clip_seconds_percentiles"].items()))
    P(f"N_PERM per null/dose test {N_PERM}; real test and PERMDISP {N_PERM_REAL}; DOSE_START {DOSE_START}; cap {DOSE_CAP} doublings")
    for view, enc, speed in views():
        V = {"view": view, "encoder": enc, "speed": speed, "queries": []}
        for q in QUERIES:
            r = rows.get((view, q))
            if r is None:
                continue
            nul = sum(x["p"] <= ALPHA for x in r["null"])
            qd = {"query": q, "null": {"rejections": int(nul)}, "dose": [], "real": {}}
            effects = {}
            for d in r["dose"]:
                qd["dose"].append({"shape": d["shape"], "doses": [e["dose"] for e in d["tested"]],
                                   "detections": [e["detections"] for e in d["tested"]],
                                   "median_F": [float(np.median(e["F"])) for e in d["tested"]]})
                effects[d["shape"]] = d["effect_in_dose_units"]
            disp = r["real"]["permdisp"]
            base = {d["shape"]: float(np.median(d["tested"][0]["F"])) for d in r["dose"]}
            qd["real"] = {"pseudo_F": r["real"]["F"], "p": r["real"]["p"], "R2": r["real"]["R2"],
                          "effect_in_dose_units": effects,
                          "effect_how": {d["shape"]: d["effect_how"] for d in r["dose"]},
                          "baseline_pseudo_F": base, "baseline_subtracted": False,
                          "null_median_pseudo_F": float(np.median([x["F"] for x in r["null"]])),
                          "permdisp": {"F": disp["F"], "p": disp["p"]},
                          "group_sizes": disp["sizes"],
                          "groups": disp["groups"]}
            V["queries"].append(qd)
        summary["views"].append(V)

    P("\n== Null: rejections of 200 pseudo-groupings at p <= 0.05 (expected 10) ==")
    P(f"{'view':22s} {'query':24s} rejections")
    for V in summary["views"]:
        for q in V["queries"]:
            P(f"{V['view']:22s} {q['query']:24s} {q['null']['rejections']}")
    P("\n== Dose curves: detections of 200 per dose (dose 0 first; then DOSE_START x 2^i) ==")
    for V in summary["views"]:
        for q in V["queries"]:
            for d in q["dose"]:
                P(f"{V['view']:22s} {q['query']:24s} {d['shape']:13s} top dose {d['doses'][-1]:g}: " + " ".join(map(str, d["detections"])))
    P("\n== Real grouping ==")
    P(f"{'view':22s} {'query':24s} {'pseudo-F':>9s} {'p':>8s} {'R2':>7s} {'base F':>7s} {'eff rand':>9s} {'eff pc1':>9s} {'eff scale':>9s} {'PERMDISP F':>10s} {'p':>8s}")
    fmt = lambda e: "cens." if e is None else f"{e:.4g}"
    for V in summary["views"]:
        for q in V["queries"]:
            R = q["real"]
            e = R["effect_in_dose_units"]
            P(f"{V['view']:22s} {q['query']:24s} {R['pseudo_F']:9.3f} {R['p']:8.4f} {R['R2']:7.4f} {R['baseline_pseudo_F']['shift_random']:7.3f} "
              f"{fmt(e['shift_random']):>9s} {fmt(e['shift_pc1']):>9s} {fmt(e['scale']):>9s} {R['permdisp']['F']:10.3f} {R['permdisp']['p']:8.4f}")
    P("effect units: shifts in pooled within-group SDs along the shift direction; scale in fractional change of spread of one group.")
    P("'cens.' = real pseudo-F above the top of the measured median-F curve (or never reached by it).")
    for V in summary["views"]:
        for q in V["queries"]:
            for sh, how in q["real"]["effect_how"].items():
                P(f"  {V['view']} {q['query']} {sh}: {how}")
    P("\n== Group sizes and mean distance to centroid (PERMDISP input) ==")
    for V in summary["views"]:
        for q in V["queries"]:
            R = q["real"]
            P(f"{V['view']} {q['query']} sizes {R['group_sizes']}: " +
              ", ".join(f"{g['label']}:{g['n']}/{g['mean_dist_to_centroid']:.3f}" for g in R["groups"]))

    P("\n== Agreement across views ==")
    from scipy.spatial.distance import pdist
    from scipy.stats import spearmanr
    D = {}
    for view, enc, speed in views():
        f = EMB / f"{enc}_{speed}.npy"
        if f.exists():
            D[view] = pdist(np.load(f).astype(np.float64))
    names = list(D)
    P("Pearson r of pairwise call distances between views (all call pairs):")
    for i, a in enumerate(names):
        P(f"  {a:22s} " + " ".join(f"{np.corrcoef(D[a], D[b])[0, 1]:6.3f}" for b in names))
    for q in QUERIES:
        Fs = [(V["view"], qq["real"]["pseudo_F"], qq["real"]["p"]) for V in summary["views"] for qq in V["queries"] if qq["query"] == q]
        P(f"{q}: significant at {ALPHA} in {sum(p <= ALPHA for _, _, p in Fs)} of {len(Fs)} views; pseudo-F " +
          ", ".join(f"{v}={F:.2f}" for v, F, _ in Fs))
    # emitter centroid geometry agreement: Spearman r of between-emitter centroid distances across views
    cent = {}
    for view, enc, speed in views():
        f = EMB / f"{enc}_{speed}.npy"
        if f.exists():
            X = np.load(f).astype(np.float64)
            cent[view] = pdist(np.stack([X[em == e].mean(0) for e in np.unique(em)]))
    P("Spearman r of between-emitter centroid distances between views:")
    for a in cent:
        P(f"  {a:22s} " + " ".join(f"{spearmanr(cent[a], cent[b])[0]:6.3f}" for b in cent))

    P("\n== Confounds (FileInfo.csv): recording date and channel by emitter and by context ==")
    date = np.array([c["time"][:10] for c in calls])
    chan = np.array([c["channel"] for c in calls])
    conf = {}
    for an, a in (("emitter", em), ("context", ctx)):
        for bn, b in (("date", date), ("channel", chan)):
            T, ua, ub, v, p = _cramers_v(a, b)
            conf[f"{an}_by_{bn}"] = {"cramers_v": v, "chi2_p": p}
            P(f"\n{an} x {bn}: Cramer's V {v:.3f}, chi2 p {p:.3g}  (rows {an}, columns {bn})")
            P("      " + " ".join(f"{str(x)[-5:]:>5s}" for x in ub))
            for i, x in enumerate(ua):
                P(f"{x:5d} " + " ".join(f"{t:5d}" for t in T[i]))
    T, ua, ub, v, p = _cramers_v(em, ctx)
    conf["emitter_by_context"] = {"cramers_v": v, "chi2_p": p}
    P(f"\nemitter x context: Cramer's V {v:.3f}, chi2 p {p:.3g}")
    summary["confounds"] = conf
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1))
    (OUT / "analysis.txt").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--embed", action="store_true")
    ap.add_argument("--encoders", default=",".join(ENCODERS))
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--analyze", action="store_true")
    a = ap.parse_args()
    if a.embed:
        embed(a.encoders.split(","))
    if a.run:
        run(a.workers)
    if a.analyze:
        analyze()
