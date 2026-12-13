"""The instrument: neighbourhood agreement between two embedding spaces over paired items.

Mutual k-nearest-neighbour alignment (Huh et al. 2024, arXiv 2405.07987): for each paired
item, the fraction of its k nearest neighbours (cosine) in space A that are also its k
nearest neighbours in space B, averaged over items. It is invariant to rotation and scale,
so the two spaces need not be mapped onto each other first.

Calibration is a permutation test: the pairing between A and B is shuffled, which keeps
each space's own neighbour graph and destroys only the correspondence. (Permutation
null-calibration of similarity scores: Groeger et al. 2026, arXiv 2602.14486.)

Contract (do not change signatures; both run_synth and run_real call this):
    alignment(A, B, k, n_permutations, rng, strata=None) -> Alignment
A and B are (n, dA) and (n, dB) arrays; row i of A and row i of B are the same item.

`strata` (optional, length n) restricts the permutation to within groups, e.g. frequency-rank
bins: the null then keeps whatever agreement frequency structure alone produces, and the
score reports agreement beyond it. Without strata the null removes all correspondence.
"""
from dataclasses import dataclass, asdict

import numpy as np

# defaults: unmeasured
K_NEIGHBORS = 10        # settled by: the k-sweep in run_synth (does the gate-1 verdict change with k?)
N_PERMUTATIONS = 1000   # settled by: rerun with a different seed; p and z must not move the verdict

# measured
# (none yet)

# choice
# (none yet)


@dataclass
class Alignment:
    n: int
    k: int
    observed: float      # mean neighbour overlap, 0..1
    null_mean: float
    null_sd: float
    z: float             # (observed - null_mean) / null_sd
    p: float             # (1 + #null >= observed) / (1 + n_permutations)

    def to_dict(self):
        return asdict(self)


def knn_graph(X, k):
    """Boolean (n, n) matrix: G[i, j] is True when j is one of i's k nearest by cosine, j != i."""
    X = X / np.linalg.norm(X, axis=1, keepdims=True)
    S = X @ X.T
    np.fill_diagonal(S, -np.inf)
    idx = np.argpartition(-S, k, axis=1)[:, :k]
    G = np.zeros(S.shape, dtype=bool)
    G[np.arange(len(X))[:, None], idx] = True
    return G


def alignment(A, B, k=K_NEIGHBORS, n_permutations=N_PERMUTATIONS, rng=None, strata=None):
    if len(A) != len(B):
        raise ValueError("A and B must have the same number of paired rows")
    if k >= len(A):
        raise ValueError("k must be smaller than the number of paired items")
    rng = np.random.default_rng() if rng is None else rng
    GA, GB = knn_graph(np.asarray(A, float), k), knn_graph(np.asarray(B, float), k)
    n = len(A)
    observed = (GA & GB).sum() / (n * k)
    null = np.empty(n_permutations)
    groups = None if strata is None else [np.flatnonzero(np.asarray(strata) == g) for g in np.unique(strata)]
    for t in range(n_permutations):
        if groups is None:
            perm = rng.permutation(n)
        else:
            perm = np.arange(n)
            for g in groups:
                perm[g] = rng.permutation(g)
        null[t] = (GA & GB[np.ix_(perm, perm)]).sum() / (n * k)
    sd = null.std(ddof=1)
    return Alignment(n=n, k=k, observed=float(observed), null_mean=float(null.mean()),
                     null_sd=float(sd), z=float((observed - null.mean()) / sd) if sd > 0 else float('nan'),  # sd == 0: every permutation scores the same (k too close to n); z is undefined
                     p=float((1 + (null >= observed).sum()) / (1 + n_permutations)))
