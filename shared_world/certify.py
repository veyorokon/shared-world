"""Gate 3a certifier: PERMANOVA pseudo-F with a permutation p-value, pseudo-groupings, seeded effects,
and a multivariate dispersion test (SPEC "Gate 3a contract"; contract tests/contracts/test_gate3a.py).

Score (Anderson 2001, Austral Ecology 26:32-46): on Euclidean distances the pseudo-F equals
    F = (SS_between / (k - 1)) / (SS_within / (N - k)),   SS_between = sum_g ||sum_{i in g} x_i||^2 / n_g
with X centred; computed here from coordinates (identical to the distance form for Euclidean distances).
p-value: (1 + #{permuted F >= observed F}) / (1 + n_perm); permutations shuffle the group labels, either
freely or within strata only (restricted permutation; Anderson & ter Braak 2003; Good 2000 ch. 3).

  permanova(X, labels, n_perm, rng, strata=None) -> {"F", "p", "R2", "k", "N"}
  pseudo_grouping(labels, rng, strata=None) -> labels shuffled (within strata if given)
  seed_effect(X, labels, group, shape, dose, direction=None) -> X with the effect planted in one group
      shift_random / shift_pc1: X[group] += dose * u * s_u, u a unit vector (random, or the first principal
          component of X) and s_u = pooled within-group SD of the projections X @ u under `labels`
      scale: X[group] = m_g + (1 + dose) * (X[group] - m_g)
  dose_schedule(start, cap) -> [0, start, 2 start, ...] (generator, cap doublings after `start`)
  permdisp(X, labels, n_perm, rng, strata=None) -> PERMDISP (Anderson 2006, Biometrics 62:245-253):
      z_i = Euclidean distance of call i to its group centroid; F = one-way ANOVA F of z by group;
      p by permuting the residuals z_i - mean_g(z) (within strata if given), as vegan permutest.betadisper.
"""
import numpy as np

# defaults: unmeasured
PERM_CHUNK = 200   # permutations per matrix product (memory/speed only; does not change any result)

# measured
# (none)

# choice
# (none)


def _codes(labels):
    uniq, codes = np.unique(np.asarray(labels), return_inverse=True)
    return uniq, codes.ravel()


def _permutations(n, n_perm, rng, strata=None):
    """(n_perm, n) index arrays; row b gives, for each position, the call whose label it takes."""
    if strata is None:
        return np.argsort(rng.random((n_perm, n)), axis=1)
    strata = np.asarray(strata)
    out = np.empty((n_perm, n), dtype=np.int64)
    for s in np.unique(strata):
        idx = np.flatnonzero(strata == s)
        out[:, idx] = idx[np.argsort(rng.random((n_perm, len(idx))), axis=1)]
    return out


def _ssb_batch(Xc, code_rows, k):
    """SS_between for each row of codes (B, N); Xc centred float32 (N, d)."""
    B, N = code_rows.shape
    O = np.zeros((B * k, N), dtype=Xc.dtype)
    O[(code_rows + k * np.arange(B)[:, None]).ravel(), np.tile(np.arange(N), B)] = 1.0
    S = O @ Xc                                        # (B k, d) group sums
    n = O.sum(1)
    ss = (S.astype(np.float64) ** 2).sum(1)
    with np.errstate(invalid="ignore", divide="ignore"):
        term = np.where(n > 0, ss / np.where(n > 0, n, 1), 0.0)
    return term.reshape(B, k).sum(1)


def pseudo_F_from_ss(ssb, sst, k, N):
    return (ssb / (k - 1)) / ((sst - ssb) / (N - k))


def permanova(X, labels, n_perm, rng, strata=None):
    X = np.asarray(X, dtype=np.float64)
    Xc = (X - X.mean(0)).astype(np.float32)
    sst = float((Xc.astype(np.float64) ** 2).sum())
    _, codes = _codes(labels)
    k, N = int(codes.max()) + 1, len(codes)
    ssb_obs = float(_ssb_batch(Xc, codes[None, :], k)[0])
    F_obs = pseudo_F_from_ss(ssb_obs, sst, k, N)
    ge = 0
    done = 0
    while done < n_perm:
        b = min(PERM_CHUNK, n_perm - done)
        P = _permutations(N, b, rng, strata)
        Fp = pseudo_F_from_ss(_ssb_batch(Xc, codes[P], k), sst, k, N)
        # observed and permuted F computed by the same arithmetic path (_ssb_batch), so ties compare exactly
        ge += int((Fp >= F_obs - 1e-12 * abs(F_obs)).sum())
        done += b
    return {"F": float(F_obs), "p": (1 + ge) / (1 + n_perm), "R2": ssb_obs / sst, "k": k, "N": N}


def pseudo_F(X, labels):
    """pseudo-F only (no permutations)."""
    X = np.asarray(X, dtype=np.float64)
    Xc = X - X.mean(0)
    sst = float((Xc ** 2).sum())
    _, codes = _codes(labels)
    k, N = int(codes.max()) + 1, len(codes)
    S = np.zeros((k, X.shape[1]))
    np.add.at(S, codes, Xc)
    n = np.bincount(codes, minlength=k)
    ssb = float(((S ** 2).sum(1) / n).sum())
    return pseudo_F_from_ss(ssb, sst, k, N)


def pseudo_grouping(labels, rng, strata=None):
    labels = np.asarray(labels)
    return labels[_permutations(len(labels), 1, rng, strata)[0]]


def first_pc(X):
    Xc = np.asarray(X, float) - np.mean(X, 0)
    _, _, Vt = np.linalg.svd(Xc, full_matrices=False)
    return Vt[0]


def _pooled_sd_along(X, labels, u):
    z = np.asarray(X, float) @ u
    _, codes = _codes(labels)
    k = codes.max() + 1
    m = np.bincount(codes, weights=z, minlength=k) / np.bincount(codes, minlength=k)
    return float(np.sqrt(((z - m[codes]) ** 2).sum() / (len(z) - k)))


SHAPES = ("shift_random", "shift_pc1", "scale")


def seed_effect(X, labels, group, shape, dose, direction=None):
    """Return a copy of X with an effect of size `dose` planted in the calls whose label == group.
    direction: unit vector for the shift shapes (random direction, or the first PC); unused for scale."""
    X = np.array(X, dtype=np.float64, copy=True)
    members = np.asarray(labels) == group
    if dose == 0:
        return X
    if shape in ("shift_random", "shift_pc1"):
        u = np.asarray(direction, float)
        u = u / np.linalg.norm(u)
        X[members] += dose * _pooled_sd_along(X, labels, u) * u
    elif shape == "scale":
        m = X[members].mean(0)
        X[members] = m + (1.0 + dose) * (X[members] - m)
    else:
        raise ValueError(shape)
    return X


def dose_schedule(start, cap):
    yield 0.0
    for i in range(cap + 1):
        yield start * 2.0 ** i


def permdisp(X, labels, n_perm, rng, strata=None):
    X = np.asarray(X, float)
    uniq, codes = _codes(labels)
    k, N = int(codes.max()) + 1, len(codes)
    n = np.bincount(codes, minlength=k)
    C = np.zeros((k, X.shape[1]))
    np.add.at(C, codes, X)
    C /= n[:, None]
    z = np.linalg.norm(X - C[codes], axis=1)

    def anova_F(v):
        m = np.bincount(codes, weights=v, minlength=k) / n
        ssb = float((n * (m - v.mean()) ** 2).sum())
        ssw = float(((v - m[codes]) ** 2).sum())
        return (ssb / (k - 1)) / (ssw / (N - k))

    F_obs = anova_F(z)
    mz = np.bincount(codes, weights=z, minlength=k) / n
    # NOTE (gate 3a-prime verdict): residual permutation removes between-strata spread differences that the
    # observed F contains; its null fails when labels are nested in strata. Kept for the record; the certifier
    # uses permdisp_perm.
    resid = z - mz[codes]
    ge = 0
    done = 0
    while done < n_perm:
        b = min(PERM_CHUNK, n_perm - done)
        for row in _permutations(N, b, rng, strata):
            ge += anova_F(resid[row]) >= F_obs - 1e-12 * abs(F_obs)
        done += b
    return {"F": float(F_obs), "p": (1 + int(ge)) / (1 + n_perm),
            "groups": [{"label": int(g) if np.issubdtype(type(g), np.integer) else str(g),
                        "n": int(n[i]), "mean_dist_to_centroid": float(mz[i])} for i, g in enumerate(uniq)],
            "sizes": {"min": int(n.min()), "median": float(np.median(n)), "max": int(n.max())}}


def _permdisp_F_batch(Xc, xx, code_rows, k):
    """PERMDISP F for each row of group codes (B, N), statistic recomputed from scratch per row:
    centroids C_g = group means, z_i = ||x_i - C_g(i)||, F = one-way ANOVA F of z by group.
    Exact: ||x_i - c||^2 = ||x_i||^2 - 2 x_i.c + ||c||^2 with all products in float64 (Xc centred to
    keep the cancellation small)."""
    B, N = code_rows.shape
    flat = (code_rows + k * np.arange(B)[:, None]).ravel()
    O = np.zeros((B * k, N))
    O[flat, np.tile(np.arange(N), B)] = 1.0
    n = O.sum(1)
    C = (O @ Xc) / np.where(n > 0, n, 1)[:, None]          # (B k, d) centroids
    G = Xc @ C.T                                            # (N, B k) x_i . c
    own = G[np.tile(np.arange(N), B), flat].reshape(B, N)   # x_i . c_g(i)
    cc = (C ** 2).sum(1)[flat].reshape(B, N)
    z = np.sqrt(np.maximum(xx[None, :] - 2 * own + cc, 0.0))
    s = np.bincount(flat, weights=z.ravel(), minlength=B * k).reshape(B, k)
    nn = n.reshape(B, k)
    m = np.where(nn > 0, s / np.where(nn > 0, nn, 1), 0.0)
    zbar = z.mean(1, keepdims=True)
    ssb = (nn * (m - zbar) ** 2).sum(1)
    ssw = ((z - np.take_along_axis(m, code_rows, 1)) ** 2).sum(1)
    return (ssb / (k - 1)) / (ssw / (N - k))


def permdisp_perm(X, labels, n_perm, rng, strata=None):
    """PERMDISP with the certifier's shuffle (gate 3a-double-prime contract): p from permuting the labels
    (within strata if given) and recomputing centroids, distances and F for every permutation.
    p = (1 + #{F_perm >= F_obs}) / (1 + n_perm). Returns the same fields as permdisp."""
    X = np.asarray(X, float)
    Xc = X - X.mean(0)
    xx = (Xc ** 2).sum(1)
    uniq, codes = _codes(labels)
    k, N = int(codes.max()) + 1, len(codes)
    F_obs = float(_permdisp_F_batch(Xc, xx, codes[None, :], k)[0])
    ge = 0
    done = 0
    while done < n_perm:
        b = min(PERM_CHUNK, n_perm - done)
        P = _permutations(N, b, rng, strata)
        Fp = _permdisp_F_batch(Xc, xx, codes[P], k)
        ge += int((Fp >= F_obs - 1e-12 * abs(F_obs)).sum())
        done += b
    n = np.bincount(codes, minlength=k)
    C = np.zeros((k, X.shape[1]))
    np.add.at(C, codes, X)
    C /= n[:, None]
    mz = np.bincount(codes, weights=np.linalg.norm(X - C[codes], axis=1), minlength=k) / n
    return {"F": F_obs, "p": (1 + ge) / (1 + n_perm),
            "groups": [{"label": int(g) if np.issubdtype(type(g), np.integer) else str(g),
                        "n": int(n[i]), "mean_dist_to_centroid": float(mz[i])} for i, g in enumerate(uniq)],
            "sizes": {"min": int(n.min()), "median": float(np.median(n)), "max": int(n.max())}}
