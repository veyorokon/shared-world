"""Unit tests for shared_world/certify.py on synthetic vectors with known answers."""
import numpy as np
from scipy.spatial.distance import pdist, squareform
from scipy.stats import binomtest

from shared_world import certify as c


def _anderson_F(X, labels):
    """Pseudo-F from the distance matrix, Anderson 2001 eqs. 1-3 (independent of certify's coordinate form)."""
    D2 = squareform(pdist(X)) ** 2
    N = len(X)
    g = np.unique(labels)
    sst = D2[np.triu_indices(N, 1)].sum() / N
    ssw = sum(D2[np.ix_(labels == a, labels == a)][np.triu_indices((labels == a).sum(), 1)].sum() / (labels == a).sum()
              for a in g)
    return ((sst - ssw) / (len(g) - 1)) / (ssw / (N - len(g)))


def test_pseudo_F_matches_distance_form():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(60, 5))
    lab = rng.integers(4, size=60)
    want = _anderson_F(X, lab)
    assert np.isclose(c.pseudo_F(X, lab), want)
    assert np.isclose(c.permanova(X, lab, 9, rng)["F"], want, rtol=1e-5)


def test_null_calibrated():
    rng = np.random.default_rng(1)
    rej = 0
    reps = 300
    for _ in range(reps):
        X = rng.normal(size=(80, 6))
        lab = rng.integers(3, size=80)
        rej += c.permanova(X, lab, 99, rng)["p"] <= 0.05
    # two-sided exact binomial check that the rejection rate is the nominal 5%
    assert binomtest(rej, reps, 0.05).pvalue > 0.001, rej


def test_planted_shift_detected_and_scale_moves_dispersion():
    rng = np.random.default_rng(2)
    X = rng.normal(size=(200, 8))
    lab = np.repeat(np.arange(4), 50)
    u = rng.normal(size=8)
    for shape, direction in (("shift_random", u), ("shift_pc1", c.first_pc(X))):
        Y = c.seed_effect(X, lab, 2, shape, 2.0, direction)
        # the shift is dose x pooled within-group SD along the direction
        moved = (Y - X)[lab == 2] @ (direction / np.linalg.norm(direction))
        assert np.allclose(moved, moved[0]) and np.isclose(moved[0], 2.0 * c._pooled_sd_along(X, lab, direction / np.linalg.norm(direction)))
        assert np.all(Y[lab != 2] == X[lab != 2])
        assert c.permanova(Y, lab, 199, rng)["p"] <= 0.01
    Y = c.seed_effect(X, lab, 2, "scale", 3.0)
    assert np.allclose(Y[lab == 2].mean(0), X[lab == 2].mean(0))
    assert c.permdisp(Y, lab, 199, rng)["p"] <= 0.01
    assert list(c.dose_schedule(0.25, 3)) == [0.0, 0.25, 0.5, 1.0, 2.0]


def test_strata_respected():
    rng = np.random.default_rng(3)
    N = 300
    strata = np.repeat(np.arange(3), 100)
    P = c._permutations(N, 50, rng, strata)
    assert np.all(strata[P] == strata[None, :])          # no label crosses a stratum
    g = c.pseudo_grouping(np.arange(N), rng, strata)
    assert np.all(strata[g] == strata)
    # labels confounded with strata, strata differ strongly, no effect of the label within strata:
    # the restricted test holds its level, the unrestricted one rejects
    rej_r = rej_u = 0
    reps = 200
    for _ in range(reps):
        X = rng.normal(size=(N, 4)) + 3.0 * strata[:, None]
        lab = np.where(rng.random(N) < np.array([0.8, 0.5, 0.2])[strata], 1, 0)
        rej_r += c.permanova(X, lab, 99, rng, strata=strata)["p"] <= 0.05
        rej_u += c.permanova(X, lab, 99, rng)["p"] <= 0.05
    assert binomtest(rej_r, reps, 0.05).pvalue > 0.001, rej_r
    assert rej_u > 0.9 * reps, rej_u


def test_permdisp_perm_matches_permdisp_statistic():
    rng = np.random.default_rng(4)
    X = rng.normal(size=(70, 5))
    lab = rng.integers(4, size=70)
    assert np.isclose(c.permdisp_perm(X, lab, 0, None)["F"], c.permdisp(X, lab, 0, None)["F"])


def test_permdisp_perm_holds_level_with_nested_labels_where_residual_permutation_does_not():
    # labels {0,1} occur only in stratum 0, {2,3} only in stratum 1 (as bats within channel sets);
    # stratum 1 has twice the spread; no label effect within strata
    rng = np.random.default_rng(5)
    N = 120
    strata = np.repeat([0, 1], N // 2)
    rej_new = rej_old = 0
    reps = 150
    for _ in range(reps):
        X = rng.normal(size=(N, 4)) * np.where(strata == 1, 2.0, 1.0)[:, None]
        lab = np.where(strata == 0, rng.integers(0, 2, N), rng.integers(2, 4, N))
        rej_new += c.permdisp_perm(X, lab, 99, rng, strata)["p"] <= 0.05
        rej_old += c.permdisp(X, lab, 99, rng, strata)["p"] <= 0.05
    assert binomtest(rej_new, reps, 0.05).pvalue > 0.001, rej_new
    assert rej_old > 0.5 * reps, rej_old
    # and the new one still sees a planted spread change within a stratum
    X = rng.normal(size=(N, 4))
    lab = np.where(strata == 0, rng.integers(0, 2, N), rng.integers(2, 4, N))
    Y = c.seed_effect(X, lab, 1, "scale", 2.0)
    assert c.permdisp_perm(Y, lab, 199, rng, strata)["p"] <= 0.01
