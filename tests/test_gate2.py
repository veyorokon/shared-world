"""Gate 2: item-level generator, meters, bat item sets (shared_world/synth_items.py, meters.py)."""
import csv
from pathlib import Path

import numpy as np
import pytest

from shared_world import synth_items
from shared_world.meters import meters, item_means, bat_item_ids, BAT_COLUMNS
from shared_world.score import alignment

ROOT = Path(__file__).resolve().parent.parent
ANNOTATIONS = ROOT / "data" / "bats" / "Annotations.csv"

# choice
SMALL = dict(latent_dim=4, view_dim=8)


def _dials(seed, **kw):
    d = dict(counts=[3, 5, 2, 7, 4, 6, 3, 9, 2, 5, 4, 8], alpha=0.6, noise=0.5, **SMALL)
    d.update(kw)
    return synth_items.ItemDials(seed=seed, **d)


def test_determinism_under_seed():
    o1, t1 = synth_items.generate(_dials(11))
    o2, t2 = synth_items.generate(_dials(11))
    o3, _ = synth_items.generate(_dials(12))
    for k in o1:
        assert np.array_equal(o1[k], o2[k])
    assert t1 == t2
    assert not np.array_equal(o1["calls_a"], o3["calls_a"])
    assert meters(o1["item_ids_a"], [o1["calls_a"]], seed=3) == meters(o2["item_ids_a"], [o2["calls_a"]], seed=3)


def test_alpha_one_zero_noise_overlap_is_one():
    counts = [4] * 40
    obs, _ = synth_items.generate(synth_items.ItemDials(seed=5, counts=counts, alpha=1.0, noise=0.0))
    A = item_means(obs["item_ids_a"], obs["calls_a"])
    B = item_means(obs["item_ids_b"], obs["calls_b"])
    assert not np.allclose(A, B)                         # different views (own maps) ...
    r = alignment(A, B, k=5, n_permutations=50, rng=np.random.default_rng(0))
    assert r.observed == 1.0                             # ... same neighbour graph


def test_alpha_zero_world_b_is_independent_of_a():
    o0, _ = synth_items.generate(_dials(4, alpha=0.0, noise=0.0))
    o1, _ = synth_items.generate(_dials(4, alpha=1.0, noise=0.0))
    assert np.array_equal(o0["calls_a"], o1["calls_a"])  # view A does not depend on alpha
    assert not np.array_equal(o0["calls_b"], o1["calls_b"])


def test_signal_sd_is_one_so_noise_is_relative():
    # between-item variance averaged over coordinates = trace(M^T M)/D = 1 for any map draw
    M = synth_items._isometry(np.random.default_rng(1), 16, 64)
    assert np.isclose(np.trace(M.T @ M) / 64, 1.0)
    assert np.allclose(M @ M.T, (64 / 16) * np.eye(16))  # isometry up to scale: cosines preserved


def test_counts_passed_in_are_the_counts_observed():
    d = _dials(2)
    obs, _ = synth_items.generate(d)
    m = meters(obs["item_ids_a"])
    assert m["counts"]["sorted"] == sorted(d.counts)
    assert m["n_items"] == len(d.counts) and m["n_samples"] == sum(d.counts)


def _write_annotations_like(path, item_ids, labels):
    """Write synthetic item ids as rows of a file in the bat format (the 'real' path)."""
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(BAT_COLUMNS)
        for i in item_ids:
            w.writerow([1, 201, 202, *labels[i], 1, 2])


def test_meters_identical_via_synthetic_and_real_path(tmp_path):
    obs, _ = synth_items.generate(_dials(9, counts=[12, 3, 30, 7, 15, 9, 21, 4]))
    ids = obs["item_ids_a"]
    labels = [(c, 2, 2, 3, 3) for c in range(1, len(set(ids)) + 1)]   # distinct situation tuples, all known
    p = tmp_path / "Annotations.csv"
    _write_annotations_like(p, ids, labels)
    real_ids, real_labels = bat_item_ids(p, "all_known", 1)
    assert real_labels == labels
    # same items in the same order, so the per-sample embeddings line up row for row
    assert np.array_equal(real_ids, ids)
    m_syn = meters(ids, [obs["calls_a"], obs["calls_b"]], seed=1)
    m_real = meters(real_ids, [obs["calls_a"], obs["calls_b"]], seed=1)
    assert m_syn == m_real
    assert set(m_syn["views"][0]) >= {"dim", "split_half_r", "split_half_spearman_brown", "noise_ratio_anova"}


def test_bat_header_checked(tmp_path):
    p = tmp_path / "bad.csv"
    p.write_text("a,b,c\n1,2,3\n")
    with pytest.raises(ValueError):
        bat_item_ids(p, "all_known", 1)


@pytest.mark.skipif(not ANNOTATIONS.exists(), reason="bat annotations not downloaded")
@pytest.mark.parametrize("subset,expected", [("all_known", {1: 374, 10: 131, 50: 68, 100: 47}),
                                             ("ids_known", {1: 384, 10: 86, 50: 39, 100: 26})])
def test_bat_counts_match_spec(subset, expected):
    for m, n in expected.items():
        ids, labels = bat_item_ids(ANNOTATIONS, subset, m)
        assert len(labels) == n == len(np.unique(ids))
        assert np.bincount(ids).min() >= m
    ids, _ = bat_item_ids(ANNOTATIONS, subset, 1)
    assert len(ids) == {"all_known": 82_764, "ids_known": 31_274}[subset]
