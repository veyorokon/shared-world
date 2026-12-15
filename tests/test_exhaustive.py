"""Gate 2c: exhaustive estimator (shared_world/exhaustive.py) and run_gate2c.py helpers. Fast tests only."""
import itertools

import numpy as np
import pytest

from shared_world import exhaustive as ex, synth_items
from shared_world.meters import item_means
import run_gate2c as g

# defaults: unmeasured
SCORE_RTOL = 1e-9      # relative agreement between the reduced (n x n) and full (64-dim) nuclear norm; float64 SVD error is ~1e-15 relative, so this is loose by design; settled by: none needed, a test-design value


def _world(seed, n, alpha, noise, d):
    obs, _ = synth_items.generate(synth_items.ItemDials(seed=seed, counts=[1] * n, alpha=alpha, noise=noise, latent_dim=d))
    return item_means(obs["item_ids_a"], obs["calls_a"]), item_means(obs["item_ids_b"], obs["calls_b"])


def _brute(A, B, anchors):
    """Plain enumeration with the full-dimension nuclear norm (no thin factors, no batching)."""
    n = len(A)
    fixed = dict(anchors)
    best, arg = -np.inf, None
    for p in itertools.permutations(range(n)):
        if any(p[i] != j for i, j in fixed.items()):
            continue
        s = ex.nuclear_score(A, B, p)
        if s > best:
            best, arg = s, p
    return np.array(arg), best


@pytest.mark.parametrize("seed,n,alpha,noise,d,anchors", [
    (1, 5, 0.6, 0.5, 16, []), (2, 6, 0.3, 1.0, 2, []), (3, 6, 0.8, 0.0, 4, [(0, 0), (3, 3)]),
    (4, 5, 0.0, 0.25, 4, [(1, 1)]), (5, 6, 0.6, 0.0, 2, [])])
def test_exhaustive_equals_brute_force(seed, n, alpha, noise, d, anchors):
    A, B = _world(10 ** 9 + seed, n, alpha, noise, d)
    rng = np.random.default_rng(seed)
    sh = rng.permutation(n)
    Bs = B[sh]                                   # rows out of order, as in the run
    truth = np.argsort(sh)
    anc = [(i, int(truth[i])) for i, _ in anchors]
    pred, info = ex.exhaustive_procrustes(A, Bs, anc)
    bpred, bbest = _brute(A, Bs, anc)
    assert np.array_equal(pred, bpred)
    assert info["best"] == pytest.approx(bbest, rel=SCORE_RTOL)
    assert info["best"] == pytest.approx(ex.nuclear_score(A, Bs, pred), rel=SCORE_RTOL)
    assert info["second"] is None or info["second"] <= info["best"]


def test_chunking_does_not_change_result():
    A, B = _world(10 ** 9 + 11, 7, 0.5, 0.5, 4)
    p1, i1 = ex.exhaustive_procrustes(A, B, chunk=ex.CHUNK)
    p2, i2 = ex.exhaustive_procrustes(A, B, chunk=37)
    assert np.array_equal(p1, p2) and i1["best"] == pytest.approx(i2["best"], rel=SCORE_RTOL)
    assert i1["second"] == pytest.approx(i2["second"], rel=SCORE_RTOL)


def test_anchors_respected_and_count():
    A, B = _world(10 ** 9 + 12, 7, 0.0, 1.0, 16)    # nothing shared: anchors are the only constraint
    anc = [(2, 5), (6, 0), (0, 3)]
    pred, info = ex.exhaustive_procrustes(A, B, anc)
    for i, j in anc:
        assert pred[i] == j
    assert sorted(pred.tolist()) == list(range(7))
    assert info["n_candidates"] == 24             # (7 - 3)!


def test_known_answer_full_sharing_zero_noise():
    for d in (2, 4, 16):
        A, B = _world(10 ** 9 + 13 + d, 8, 1.0, 0.0, d)
        sh = np.random.default_rng(d).permutation(8)
        pred, _ = ex.exhaustive_procrustes(A, B[sh])
        assert np.array_equal(sh[pred], np.arange(8))


def test_run_world_deterministic():
    cell = g.cells()[0]
    r1 = g.run_world(dict(cell, noise=0.5, alpha=0.6), 10 ** 9 + 21)
    r2 = g.run_world(dict(cell, noise=0.5, alpha=0.6), 10 ** 9 + 21)
    strip = lambda r: {k: v for k, v in r.items() if k != "sec"}
    assert strip(r1["exhaustive"]["0"]) == strip(r2["exhaustive"]["0"])
    assert r1["ping_pong"]["pred_item"] == r2["ping_pong"]["pred_item"]
    for a, e in r1["exhaustive"].items():
        known = r1["anchor_order"][:int(a)]
        assert all(e["pred_item"][k] == k for k in known)


def test_seeds_unique_and_of_record():
    allc = g.cells()
    seeds = g.check_seeds(allc)
    assert min(seeds) >= g.SEED_BASE and len(seeds) == len(set(seeds))
