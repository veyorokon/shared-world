"""Gate 2c exhaustive estimator (SPEC "Gate 2c contract"; tests/contracts/test_gate2c.py).

  exhaustive_procrustes(A, B, anchors=())
      Enumerates every one-to-one pairing of the rows of A with the rows of B that keeps the given
      anchor pairs, scores each by the orthogonal-Procrustes fit
          score(P) = max_{Q orthogonal} <A, P B Q> = || A^T P B ||_*     (nuclear norm; Schonemann 1966)
      and returns the maximiser. Since ||A - P B Q||_F^2 = ||A||^2 + ||B||^2 - 2 <A, P B Q>, this is also
      the pairing with the smallest Procrustes residual. In Niu, Schramm & Xu 2026 (arXiv 2607.08538,
      sec. 2.5) this is the "approximate MLE arg max_P max_Q <Y, P X Q>" of [WWXY22] (Laplace's method on
      the Haar integral), i.e. the profile likelihood with the rotation treated as a fixed unknown; it is
      not the exact (Haar-integrated) MLE.

Exact: no permutation is sampled or pruned. Vectorised: the score depends on A and B only through
A^T P B; with thin SVDs A = U_A S_A V_A^T, B = U_B S_B V_B^T (r = min(n, D) components), ||A^T P B||_* =
||(U_A S_A)^T P (U_B S_B)||_*, an r x r matrix per pairing, so all pairings are scored by one batched
matmul and one batched singular-value call per chunk.

Conventions as shared_world/recover.py: pred[i] = row of B matched to row i of A; rows used as given,
no centring or scaling. Ties: the first maximiser in lexicographic order of the free rows of B
(deterministic). Returns (pred, info) with info = {"n_candidates", "best", "second"} where "second" is
the best score among the other candidates (None if there is only one), so the margin is on record.
"""
import itertools
import math
from functools import lru_cache

import numpy as np

# defaults: unmeasured
CHUNK = 40320            # candidates per batched SVD call (8!); memory/speed only, no effect on the result; settled by: none needed (result is identical for any chunk, tested)

# measured
# (none)

# choice
# (none)


@lru_cache(maxsize=None)
def _perms(m):
    """All permutations of range(m), lexicographic, as an (m!, m) int array."""
    if m == 0:
        return np.zeros((1, 0), np.int64)
    return np.fromiter(itertools.chain.from_iterable(itertools.permutations(range(m))),
                       np.int64, count=math.factorial(m) * m).reshape(-1, m)


def _thin(X):
    """U S of the thin SVD (all min(n, D) components kept; nothing is truncated)."""
    U, s, _ = np.linalg.svd(X, full_matrices=False)
    return U * s


def nuclear_score(A, B, pred):
    """|| A^T P B ||_* for one pairing (reference; full dimension)."""
    A, B = np.asarray(A, float), np.asarray(B, float)
    return float(np.linalg.svd(A.T @ B[np.asarray(pred)], compute_uv=False).sum())


def exhaustive_procrustes(A, B, anchors=(), chunk=CHUNK):
    A, B = np.asarray(A, float), np.asarray(B, float)
    if A.shape != B.shape or A.ndim != 2:
        raise ValueError("A and B must be (n, D) arrays of the same shape")
    n = len(A)
    anchors = np.asarray(anchors, int).reshape(-1, 2)
    ia, ib = anchors[:, 0], anchors[:, 1]
    if len(set(ia.tolist())) != len(ia) or len(set(ib.tolist())) != len(ib):
        raise ValueError("anchor pairs must be one-to-one")
    ra, rb = np.setdiff1d(np.arange(n), ia), np.setdiff1d(np.arange(n), ib)
    Ar, Br = _thin(A), _thin(B)                       # (n, r_a), (n, r_b)
    # A^T P B = sum_i A_i^T B_pred(i): anchored part is fixed, the free part is enumerated
    fixed = Ar[ia].T @ Br[ib]                         # (r_a, r_b)
    Af = Ar[ra].T                                     # (r_a, m)
    perms = _perms(len(ra))                           # (m!, m) indices into rb
    best, second, best_k = -np.inf, -np.inf, -1
    for s in range(0, len(perms), chunk):
        p = perms[s:s + chunk]
        M = fixed + np.matmul(Af, Br[rb][p])          # (c, r_a, r_b)
        sc = np.linalg.svd(M, compute_uv=False).sum(axis=1)
        k = int(np.argmax(sc))
        top = sc[k]
        rest = np.delete(sc, k).max() if len(sc) > 1 else -np.inf
        if top > best:
            second = max(best, rest)
            best, best_k = top, s + k
        else:
            second = max(second, top)
    pred = np.empty(n, int)
    pred[ia] = ib
    pred[ra] = rb[perms[best_k]]
    info = {"n_candidates": int(len(perms)), "best": float(best),
            "second": None if len(perms) == 1 else float(second)}
    return pred, info
