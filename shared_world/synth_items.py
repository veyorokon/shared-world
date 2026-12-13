"""Seeded item-level two-view world (SPEC "Gate 2 contract", Design).

  * n items; item i has latent a_i ~ N(0, I_d) in view A's world and, as in gate 1
    (shared_world/synth.py),  b_i = sqrt(alpha) * a_i + sqrt(1 - alpha) * g_i,  g_i ~ N(0, I_d)
    independent, so alpha is the shared fraction: Corr(<a_i, a_j>, <b_i, b_j>) = alpha for i != j.
  * Each view sees its items through its own random linear map M_v (d -> D). M_v is a random
    isometry (orthonormal rows of a Haar-random D x D orthogonal matrix) scaled by sqrt(D / d), so
    that the mean over output coordinates of the between-item variance is exactly 1 and cosine
    geometry is preserved: at alpha = 1 and zero noise both views have identical neighbour graphs
    (the instrument's "rotated copy scores 1.0" case). A general Gaussian map would distort angles
    and break that identity.
  * Each call of item i in view v is  x = latent_i @ M_v + noise * signal_sd * e,  e ~ N(0, I_D),
    independent across calls and views; signal_sd = sqrt(trace(M_v^T M_v) / D) = 1 (the between-item
    per-coordinate sd), so `noise` is the per-call noise sd relative to between-item signal sd.
  * Calls per item are passed in as a vector (`counts`, the same profile in both views unless
    `counts_b` is given), never drawn from a fitted distribution.
  * An item's embedding is the mean of its calls (meters.item_means), computed by the caller from
    the observations alone.

Observations: (item_ids_a, calls_a, item_ids_b, calls_b). Truth (dials, seed, the counts, the
pairing item i <-> item i) is returned separately and written to its own sealed JSON.
"""
from dataclasses import dataclass, asdict
import json

import numpy as np

# defaults: unmeasured
LATENT_DIM = 16   # dimension of the situation latent; settled by: rerun the map at d = 8 and 32, detection limits must not move by more than one grid step
VIEW_DIM = 64     # dimension of each view's call embedding; settled by: rerun the map at D = 32 and 256, same criterion

# measured
# (none)

# choice
# (none)

STREAMS = ["latent", "mix", "map_a", "map_b", "noise_a", "noise_b"]


@dataclass
class ItemDials:
    seed: int
    counts: list                 # calls per item, view A (and view B unless counts_b is given)
    alpha: float = 1.0
    noise: float = 0.0           # per-call noise sd / between-item signal sd
    counts_b: list = None
    latent_dim: int = LATENT_DIM
    view_dim: int = VIEW_DIM

    def to_dict(self):
        return asdict(self)


def _streams(seed):
    return dict(zip(STREAMS, (np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(len(STREAMS)))))


def _isometry(rng, d, D):
    Q, R = np.linalg.qr(rng.standard_normal((D, D)))
    Q *= np.sign(np.diag(R))          # Haar measure (Mezzadri 2007, "How to generate random matrices...")
    return Q[:d, :] * np.sqrt(D / d)  # (d, D), orthogonal rows of norm sqrt(D/d): trace(M^T M)/D = 1


def _calls(view_vectors, counts, noise, rng):
    counts = np.asarray(counts, int)
    if (counts < 1).any():
        raise ValueError("every item needs at least one call")
    ids = np.repeat(np.arange(len(counts)), counts)
    X = view_vectors[ids]
    if noise:
        X = X + noise * rng.standard_normal(X.shape)   # signal_sd = 1 by construction of the map
    return ids, X


def generate(dials: ItemDials):
    """Returns (observations, truth). observations = dict(item_ids_a, calls_a, item_ids_b, calls_b)."""
    if not 0.0 <= dials.alpha <= 1.0 or dials.noise < 0:
        raise ValueError("alpha must lie in [0, 1] and noise must be >= 0")
    r = _streams(dials.seed)
    n, d, D = len(dials.counts), dials.latent_dim, dials.view_dim
    counts_b = dials.counts if dials.counts_b is None else dials.counts_b
    if len(counts_b) != n:
        raise ValueError("both views need a count for every item")
    a = r["latent"].standard_normal((n, d))
    g = r["mix"].standard_normal((n, d))
    b = np.sqrt(dials.alpha) * a + np.sqrt(1.0 - dials.alpha) * g
    Ma, Mb = _isometry(r["map_a"], d, D), _isometry(r["map_b"], d, D)
    ids_a, Xa = _calls(a @ Ma, dials.counts, dials.noise, r["noise_a"])
    ids_b, Xb = _calls(b @ Mb, counts_b, dials.noise, r["noise_b"])
    obs = {"item_ids_a": ids_a, "calls_a": Xa, "item_ids_b": ids_b, "calls_b": Xb}
    return obs, truth_dict(dials)


def truth_dict(dials: ItemDials) -> dict:
    return {"generator": "item-level two-view world (shared_world/synth_items.py)",
            "dials": dials.to_dict(), "seed": dials.seed,
            "pairing": "item i in view A <-> item i in view B",
            "latent_vectors": "not stored (size); generate(ItemDials(**dials)) reproduces them exactly from the seed"}


def write_truth(truths, path):
    with open(path, "w") as f:
        json.dump(truths, f)
