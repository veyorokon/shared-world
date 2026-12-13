"""Gate 2b matching methods (SPEC "Gate 2b contract"): recover an unknown item-to-item correspondence
between two item-embedding matrices whose rows are in unknown relative order.

Every function takes A (n, D) and B (n, D), rows = items, and returns `pred`, an int array of length
n with pred[i] = the row of B predicted to be item i of A (a permutation: one-to-one).

  anchored_procrustes(A, B, anchors)
      Orthogonal Procrustes on the known anchor pairs (Schonemann 1966; scipy.linalg.orthogonal_procrustes:
      "Minimizes the Frobenius norm of (A @ R) - B, subject to R.T @ R = I"), as used for embedding
      alignment from a seed dictionary (Xing et al. 2015; Conneau et al. 2018), then one-to-one
      assignment of the non-anchor items by the linear assignment problem on squared Euclidean
      distance between A @ R and B (Hungarian / LAPJV via scipy.optimize.linear_sum_assignment).
      Anchors keep their given pairing.
  ping_pong(A, B)
      Algorithm 1 of Even, Ganassali, Maier & Massoulie 2024 (arXiv 2405.14532v1, section 3.1):
      T Frank-Wolfe steps on the relaxed QAP  min_{P bistochastic} ||G_A P - P G_B||_F^2
      (G = Gram matrix) from P = 11^T/n with step gamma_k = 1/(2+k) as printed, then K alternations
      Q <- orthogonal Procrustes given P ("Ping"), P <- LAP maximising <P, A (B Q)^T> ("Pong").
  gromov_wasserstein_match(A, B)
      Gromov-Wasserstein coupling between the two within-view distance matrices with uniform
      marginals, POT ot.gromov.gromov_wasserstein (conditional gradient; Memoli 2011, Peyre, Cuturi &
      Solomon 2016), rounded to a permutation by the LAP maximising the coupling mass.
  procrustes_all_pairs(A, B, pairs)   REFERENCE, not a method: uses the whole true pairing to fit
      the rotation (the "Q known" case of Kunisky & Niles-Weed 2022 as summarised by Even et al.),
      then assigns every item by LAP. Upper reference for what any rotation-then-assign method can do.

Conventions: rows of A and B are the item embeddings as given; no centring or scaling (the gate 2
generator has no offset and both views have the same scale, shared_world/synth_items.py).
"""
import numpy as np
from scipy.linalg import orthogonal_procrustes
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist

# defaults: unmeasured
PINGPONG_FW_STEPS = 1000     # Even et al. 2024 sec. 3.3 used T = 1000 "enough for convergence" on their model; settled by: rerun a sample of cells at T = 2000, accuracy must not change beyond world-to-world sd
PINGPONG_ALT_STEPS = 100     # Even et al. 2024 sec. 3.3 used K = 100; the loop also stops when P repeats (a fixed point: further steps are identical); settled by: rerun at K = 200, same criterion
GW_DISTANCE = "euclidean"    # within-view cost matrices for GW (POT docs: "Metric cost matrix"); settled by: rerun the d = 16 map with "sqeuclidean" and cosine distance, edges must not move by more than one grid step
GW_MAX_ITER = 10000          # POT 0.9.7 default for gromov_wasserstein; settled by: rerun a sample of cells at 10x, accuracy must not change
GW_TOL = 1e-9                # POT 0.9.7 default tol_rel = tol_abs; settled by: rerun at 1e-12, accuracy must not change

# measured
# (none)

# choice
# (none)


def _lap_max(S):
    """Permutation maximising sum_i S[i, pred[i]]."""
    r, c = linear_sum_assignment(S, maximize=True)
    pred = np.empty(S.shape[0], int)
    pred[r] = c
    return pred


def _check(A, B):
    A, B = np.asarray(A, float), np.asarray(B, float)
    if A.shape != B.shape or A.ndim != 2:
        raise ValueError("A and B must be (n, D) arrays of the same shape")
    return A, B


def anchored_procrustes(A, B, anchors):
    """anchors: sequence of (row in A, row in B) known pairs, at least one."""
    A, B = _check(A, B)
    anchors = np.asarray(anchors, int).reshape(-1, 2)
    if len(anchors) == 0:
        raise ValueError("anchored_procrustes needs at least one anchor pair")
    ia, ib = anchors[:, 0], anchors[:, 1]
    if len(set(ia)) != len(ia) or len(set(ib)) != len(ib):
        raise ValueError("anchor pairs must be one-to-one")
    R, _ = orthogonal_procrustes(A[ia], B[ib])        # A[ia] @ R ~ B[ib]
    n = len(A)
    ra, rb = np.setdiff1d(np.arange(n), ia), np.setdiff1d(np.arange(n), ib)
    pred = np.empty(n, int)
    pred[ia] = ib
    if len(ra):
        cost = cdist(A[ra] @ R, B[rb], "sqeuclidean")
        r, c = linear_sum_assignment(cost)
        pred[ra[r]] = rb[c]
    return pred


def _procrustes_given_P(A, B, P):
    """Q minimising ||A - P B Q||_F over orthogonal Q (P may be bistochastic)."""
    Q, _ = orthogonal_procrustes(P @ B, A)
    return Q


def ping_pong(A, B, fw_steps=PINGPONG_FW_STEPS, alt_steps=PINGPONG_ALT_STEPS):
    """Even et al. 2024, Algorithm 1, in row convention: P[i, j] = 1 means A_i <-> B_j, so the
    planted P satisfies G_A ~ P G_B P^T, i.e. G_A P ~ P G_B, and A ~ P B Q."""
    A, B = _check(A, B)
    n = len(A)
    GA, GB = A @ A.T, B @ B.T
    P = np.full((n, n), 1.0 / n)
    E = GA @ P - P @ GB                                 # residual of f(P) = ||E||_F^2
    for k in range(fw_steps):
        grad = 2.0 * (GA @ E - E @ GB)                  # GA, GB symmetric
        r, c = linear_sum_assignment(grad)              # S_k = argmin_{S permutation} <S, grad>
        gamma = 1.0 / (2.0 + k)                         # as printed in Algorithm 1, line 3
        S_perm = np.empty(n, int)
        S_perm[r] = c                                   # S[i, S_perm[i]] = 1
        # GA @ S: column j of (GA S) = GA[:, i] where S_perm[i] = j;  S @ GB: row i = GB[S_perm[i], :]
        inv = np.empty(n, int)
        inv[S_perm] = np.arange(n)
        ES = GA[:, inv] - GB[S_perm, :]
        E = (1.0 - gamma) * E + gamma * ES
        P = (1.0 - gamma) * P
        P[np.arange(n), S_perm] += gamma
    pred = None
    for _ in range(alt_steps):
        Q = _procrustes_given_P(A, B, P)                # Ping
        new = _lap_max(A @ (B @ Q).T)                   # Pong
        if pred is not None and np.array_equal(new, pred):
            break                                       # fixed point: every further step repeats
        pred = new
        P = np.zeros((n, n))
        P[np.arange(n), pred] = 1.0
    return pred


def gromov_wasserstein_match(A, B, distance=GW_DISTANCE, max_iter=GW_MAX_ITER, tol=GW_TOL):
    import ot
    A, B = _check(A, B)
    C1, C2 = cdist(A, A, distance), cdist(B, B, distance)
    n = len(A)
    p = np.full(n, 1.0 / n)
    T = ot.gromov.gromov_wasserstein(C1, C2, p, p, loss_fun="square_loss", symmetric=True,
                                     max_iter=max_iter, tol_rel=tol, tol_abs=tol)
    return _lap_max(np.asarray(T))


def procrustes_all_pairs(A, B, pairs):
    """REFERENCE: rotation fitted on every true pair, then LAP over all items."""
    A, B = _check(A, B)
    pairs = np.asarray(pairs, int).reshape(-1, 2)
    R, _ = orthogonal_procrustes(A[pairs[:, 0]], B[pairs[:, 1]])
    r, c = linear_sum_assignment(cdist(A @ R, B, "sqeuclidean"))
    pred = np.empty(len(A), int)
    pred[r] = c
    return pred


METHODS_UNPAIRED = {"ping_pong": ping_pong, "gromov_wasserstein": gromov_wasserstein_match}
