"""Known cases of the instrument (shared_world/score.py)."""
import numpy as np
from scipy.stats import ortho_group

from shared_world.score import alignment

# choice
N_ITEMS, DIM, K, N_PERM = 200, 20, 10, 500
# defaults: unmeasured
NULL_Z_TOLERANCE = 4.0   # |z| bound for an independent pair (N(0,1) exceeds 4 with p ~6e-5); settled by: z spread over many independent seeds


def test_rotated_scaled_copy_scores_one():
    rng = np.random.default_rng(0)
    A = rng.standard_normal((N_ITEMS, DIM))
    B = 3.0 * A @ ortho_group.rvs(DIM, random_state=1)
    r = alignment(A, B, K, N_PERM, np.random.default_rng(2))
    assert np.isclose(r.observed, 1.0)
    assert r.p == 1 / (1 + N_PERM)


def test_independent_spaces_score_at_null():
    rng = np.random.default_rng(0)
    A = rng.standard_normal((N_ITEMS, DIM))
    B = rng.standard_normal((N_ITEMS, DIM + 5))
    r = alignment(A, B, K, N_PERM, np.random.default_rng(3))
    assert abs(r.z) < NULL_Z_TOLERANCE
    # two unrelated k-NN graphs overlap by k/(n-1) in expectation
    assert abs(r.null_mean - K / (N_ITEMS - 1)) < NULL_Z_TOLERANCE * r.null_sd / np.sqrt(N_PERM)


def test_strata_null_absorbs_shared_group_structure():
    """Items share only a group label (two clusters). The full null calls that agreement;
    a null permuting within groups does not."""
    rng = np.random.default_rng(0)
    g = np.repeat([0, 1], N_ITEMS // 2)
    centres = 5 * rng.standard_normal((2, DIM))
    A = centres[g] + rng.standard_normal((N_ITEMS, DIM))
    B = centres[g] @ ortho_group.rvs(DIM, random_state=4) + rng.standard_normal((N_ITEMS, DIM))
    full = alignment(A, B, K, N_PERM, np.random.default_rng(5))
    strat = alignment(A, B, K, N_PERM, np.random.default_rng(5), strata=g)
    assert full.z > NULL_Z_TOLERANCE
    assert abs(strat.z) < NULL_Z_TOLERANCE
