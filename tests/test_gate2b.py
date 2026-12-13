"""Gate 2b: matching methods (shared_world/recover.py) and the run script's world (run_gate2b.py)."""
import numpy as np
import pytest

from shared_world import synth_items, recover
from shared_world.meters import item_means
import run_gate2b as g


def _world(seed, n=20, d=4, alpha=1.0, noise=0.0, c=1):
    obs, _ = synth_items.generate(synth_items.ItemDials(seed=seed, counts=[c] * n, alpha=alpha, noise=noise, latent_dim=d))
    A = item_means(obs["item_ids_a"], obs["calls_a"])
    B = item_means(obs["item_ids_b"], obs["calls_b"])
    shuffle = np.random.default_rng(seed + 7).permutation(n)
    return A, B[shuffle], np.argsort(shuffle)


@pytest.mark.parametrize("d", [4, 16])
def test_r_known_anchored_recovers_everything(d):
    for seed in range(5):
        A, Bs, truth = _world(seed, n=d + 12, d=d)
        known = np.arange(d)
        pred = recover.anchored_procrustes(A, Bs, np.c_[known, truth[known]])
        assert np.array_equal(pred, truth)


def test_reference_all_pairs_exact_at_zero_noise():
    A, Bs, truth = _world(3, n=30, d=16)
    assert np.array_equal(recover.procrustes_all_pairs(A, Bs, np.c_[np.arange(30), truth]), truth)


@pytest.mark.parametrize("f", list(recover.METHODS_UNPAIRED.values()))
def test_unpaired_methods_return_a_permutation(f):
    A, Bs, _ = _world(4, n=12, d=4, noise=0.3)
    pred = f(A, Bs)
    assert sorted(pred.tolist()) == list(range(12))


def test_anchored_keeps_anchor_pairs_and_is_one_to_one():
    A, Bs, truth = _world(5, n=15, d=4, noise=2.0)
    known = np.array([0, 3])
    pred = recover.anchored_procrustes(A, Bs, np.c_[known, truth[known]])
    assert sorted(pred.tolist()) == list(range(15))
    assert np.array_equal(pred[known], truth[known])


def test_run_world_deterministic_under_seed_and_hides_order():
    cell = {"counts": [2] * 12, "alpha": 1.0, "noise": 0.5, "latent_dim": 4}
    r1, t1 = g.run_world(cell, 100000)
    r2, t2 = g.run_world(cell, 100000)
    r3, _ = g.run_world(cell, 100001)
    strip = lambda r: {k: ({kk: vv for kk, vv in v.items() if kk != "sec"} if isinstance(v, dict) else v) for k, v in r.items()}
    assert strip(r1) == strip(r2) and t1 == t2
    assert strip(r1) != strip(r3)
    assert set(r1["anchored"]) == {str(a) for a in g.anchor_counts(12)}


def test_seeds_of_record_unique_and_from_100000():
    seeds = [s for c in g.cells() for s in c["seeds"]]
    assert len(seeds) == len(set(seeds)) and min(seeds) == 100000
    assert all(len(c["seeds"]) == 20 for c in g.cells())


def test_null_world_is_near_chance():
    # alpha = 0: no correspondence exists; pooled anchored accuracy over 40 worlds should sit near chance
    hits = N = 0
    for seed in range(40):
        A, Bs, truth = _world(1000 + seed, n=12, d=4, alpha=0.0)
        known = np.arange(4)
        pred = recover.anchored_procrustes(A, Bs, np.c_[known, truth[known]])
        hits += int((pred[4:] == truth[4:]).sum())
        N += 8
    assert hits / N < 0.3   # chance 1/8 = 0.125; 0.3 is > 4 binomial sd above it at N = 320


def test_edge_flags():
    assert g._edge({0.0: 1.0, 1.0: 0.9, 2.0: 0.2})["edge"] == 1.0
    assert g._edge({0.0: 0.1, 1.0: 0.0})["flag"] == "never"
    assert g._edge({0.0: 1.0, 1.0: 0.6})["flag"] == "at_top_edge"


def test_sigma_equivalent_alpha_one():
    # alpha 1, d = D: discrepancy variance = 2 s^2
    assert np.isclose(g.sigma_equivalent(1.0, 1, 1.0, 64, 64), np.sqrt(2.0))
