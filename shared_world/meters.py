"""Meters: the same named quantities computed, unmodified, on synthetic and real item-level data.

SPEC "Resemblance is the engineering target": one function computes the meters for any dataset
given as one item id per sample (call), plus optionally the per-sample embeddings of each view.

  meters(item_ids, embeddings=None, seed=0) -> dict
    n_items, n_samples, counts {min, median, max, sorted}            always
    per view (when embeddings are given): dim, n_items_split (items with >= 2 samples),
      split_half_r          Pearson r between the two half-means of each item, over items and
                            dimensions (each dimension centred across items first); each item's
                            samples are split at random into floor(n/2) and the rest; averaged over
                            SPLIT_HALF_REPEATS random splits. This is the noise meter gate 3 reads
                            from audio.
      split_half_spearman_brown  2r / (1 + r): reliability of the full-sample item mean
                            (Spearman-Brown prophecy; exact for equal halves, approximate otherwise).
      noise_ratio_anova     sqrt(sigma_within^2 / sigma_between^2), pooled over dimensions, from the
                            one-way random-effects ANOVA estimator for unbalanced groups
                            (sigma_b^2 = (MSB - MSW) / n0, n0 = (N - sum n_i^2 / N) / (k - 1);
                            Searle, Casella & McCulloch 1992, "Variance Components", ch. 3).
                            On synthetic data it estimates the generator's noise dial directly.

  bat_item_ids(annotations_csv, subset, min_calls) -> (item_ids, item_labels)
    Item = situation tuple (context, emitter pre-action, addressee pre-action, emitter post-action,
    addressee post-action); sample = one annotated row (SPEC Gate 2 contract).
"""
import csv

import numpy as np

# defaults: unmeasured
SPLIT_HALF_REPEATS = 10   # random splits averaged per meter; settled by: rerun at 100, mean r must stay within its across-split SE

# measured
# Header of data/bats/Annotations.csv (read 2026-12-12) = the column list in data/bats/Metadata.pdf Table 3.
BAT_COLUMNS = ["FileID", "Emitter", "Addressee", "Context", "Emitter pre-vocalization action",
               "Addressee pre-vocalization action", "Emitter post-vocalization action",
               "Addressee post-vocalization action", "Start sample", "End sample"]
BAT_SITUATION_COLUMNS = BAT_COLUMNS[3:8]   # SPEC Gate 2 contract: the item tuple
BAT_UNKNOWN = 0     # Metadata.pdf Table 4: code 0 = "Unknown" for context and every action; Table 2: bat ID 0 = unknown
# Metadata.pdf Table 2: a minus-signed emitter/addressee ID means the role (emitter vs addressee) is in doubt.
# Subset definitions: the ones that reproduce SPEC's counts (lead-recomputed 374 items, 131/68/47 and
# sub-agent 384 items, 86/39/26); checked in tests/test_gate2.py.
#   all_known: context and all four actions != 0 (82,764 rows)
#   ids_known: emitter > 0 and addressee > 0, i.e. both IDs known and roles not in doubt (31,274 rows);
#              no condition on context or actions, so a situation tuple may contain the code 0.
BAT_SUBSETS = ("all_known", "ids_known")

# choice
# (none)


def _group(item_ids):
    """Sort samples by item: returns (order, unique ids, counts, start offsets)."""
    ids = np.asarray(item_ids)
    order = np.argsort(ids, kind="stable")
    uniq, counts = np.unique(ids[order], return_counts=True)
    starts = np.concatenate([[0], np.cumsum(counts)[:-1]])
    return order, uniq, counts, starts


def item_means(item_ids, X):
    """(n_items, d) mean of each item's samples, items in sorted-id order (same order as meters)."""
    order, uniq, counts, starts = _group(item_ids)
    Xs = np.asarray(X, float)[order]
    return np.add.reduceat(Xs, starts, axis=0) / counts[:, None]


def _split_half_r(Xs, counts, starts, rng):
    """One random split-half correlation over items with >= 2 samples (Xs sorted by item)."""
    keep = counts >= 2
    c, s = counts[keep], starts[keep]
    item_of = np.repeat(np.arange(len(c)), c)
    rows = np.concatenate([np.arange(a, a + n) for a, n in zip(s, c)])
    # random rank within item: sort by (item, random key)
    key = rng.random(len(rows))
    o = np.lexsort((key, item_of))
    # after the sort each item's samples are contiguous and shuffled: the first floor(n/2) are
    # half 1, the rest half 2, so both halves are contiguous segments
    seg0 = np.concatenate([[0], np.cumsum(c)[:-1]])
    h = c // 2
    bounds = np.stack([seg0, seg0 + h], axis=1).ravel()
    S = np.add.reduceat(Xs[rows[o]], bounds, axis=0)
    X1 = S[0::2] / h[:, None]
    X2 = S[1::2] / (c - h)[:, None]
    X1 -= X1.mean(0)
    X2 -= X2.mean(0)
    den = np.sqrt((X1 ** 2).sum() * (X2 ** 2).sum())
    return float((X1 * X2).sum() / den) if den > 0 else float("nan")


def _anova_noise_ratio(Xs, counts, starts):
    N, k = counts.sum(), len(counts)
    if k < 2 or N - k < 1:
        return None
    means = np.add.reduceat(Xs, starts, axis=0) / counts[:, None]
    grand = Xs.mean(0)
    ssw = ((Xs - np.repeat(means, counts, axis=0)) ** 2).sum()
    ssb = (counts[:, None] * (means - grand) ** 2).sum()
    d = Xs.shape[1]
    msw = ssw / ((N - k) * d)
    msb = ssb / ((k - 1) * d)
    n0 = (N - (counts ** 2).sum() / N) / (k - 1)
    sb2 = (msb - msw) / n0
    return float(np.sqrt(msw / sb2)) if sb2 > 0 else float("inf")


def meters(item_ids, embeddings=None, seed=0):
    order, uniq, counts, starts = _group(item_ids)
    out = {"n_items": int(len(uniq)), "n_samples": int(counts.sum()),
           "counts": {"min": int(counts.min()), "median": float(np.median(counts)),
                      "max": int(counts.max()), "sorted": sorted(int(c) for c in counts)}}
    if embeddings is not None:
        views = []
        for v, X in enumerate(embeddings):
            X = np.asarray(X, float)
            if len(X) != len(order):
                raise ValueError("one embedding row per sample is required")
            Xs = X[order]
            m = {"dim": int(X.shape[1]), "n_items_split": int((counts >= 2).sum())}
            if m["n_items_split"] >= 2:
                rng = np.random.default_rng([seed, v])
                rs = [_split_half_r(Xs, counts, starts, rng) for _ in range(SPLIT_HALF_REPEATS)]
                r = float(np.mean(rs))
                m.update(split_half_r=r, split_half_r_sd=float(np.std(rs, ddof=1)) if len(rs) > 1 else 0.0,
                         split_half_spearman_brown=float(2 * r / (1 + r)) if r > -1 else None)
            else:
                m.update(split_half_r=None, split_half_r_sd=None, split_half_spearman_brown=None)
            m["noise_ratio_anova"] = _anova_noise_ratio(Xs, counts, starts)
            views.append(m)
        out["views"] = views
    return out


def bat_item_ids(annotations_csv, subset, min_calls):
    """One integer item id per kept row (rows of the subset whose situation has >= min_calls rows),
    and the situation tuple of each id. The CSV is an untrusted download: read as CSV text, every
    field converted with int(), header checked against Metadata.pdf Table 3."""
    if subset not in BAT_SUBSETS:
        raise ValueError(f"subset must be one of {BAT_SUBSETS}")
    with open(annotations_csv, newline="") as f:
        reader = csv.reader(f)
        header = next(reader)
        if header != BAT_COLUMNS:
            raise ValueError(f"unexpected header: {header!r}")
        col = {c: i for i, c in enumerate(BAT_COLUMNS)}
        sit_idx = [col[c] for c in BAT_SITUATION_COLUMNS]
        tuples = []
        for row in reader:
            if len(row) != len(BAT_COLUMNS):
                raise ValueError(f"row with {len(row)} fields")
            vals = [int(x) for x in row]
            sit = tuple(vals[i] for i in sit_idx)
            if subset == "all_known":
                ok = all(x != BAT_UNKNOWN for x in sit)
            else:
                ok = vals[col["Emitter"]] > BAT_UNKNOWN and vals[col["Addressee"]] > BAT_UNKNOWN
            if ok:
                tuples.append(sit)
    labels, inverse, counts = np.unique(np.array(tuples, dtype=np.int64), axis=0,
                                        return_inverse=True, return_counts=True)
    inverse = inverse.ravel()
    kept = np.flatnonzero(counts >= min_calls)
    remap = np.full(len(labels), -1)
    remap[kept] = np.arange(len(kept))
    ids = remap[inverse]
    return ids[ids >= 0], [tuple(int(x) for x in labels[i]) for i in kept]
