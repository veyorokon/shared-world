"""Generator properties (shared_world/synth.py)."""
import builtins
import inspect
import json

import numpy as np

from shared_world import synth
from shared_world.synth import Dials, generate, make_world, emit_concepts, train_embeddings

# choice
SMALL = dict(n_vocab=60, n_tokens=20_000, latent_dim=8, doc_mean_len=200)


def test_seed_determinism():
    a1, b1, w1 = generate(Dials(seed=7, alpha=0.5, coverage=0.5, **SMALL))
    a2, b2, w2 = generate(Dials(seed=7, alpha=0.5, coverage=0.5, **SMALL))
    assert a1 == a2 and b1 == b2
    assert synth.truth_dict(w1) == synth.truth_dict(w2)
    a3, _, _ = generate(Dials(seed=8, alpha=0.5, coverage=0.5, **SMALL))
    assert a3 != a1


def test_token_count_and_vocab():
    d = Dials(seed=1, coverage=0.5, **SMALL)
    a, b, w = generate(d)
    assert sum(map(len, a)) == d.n_tokens == sum(map(len, b))
    assert len(w.shared) == 30
    shared_named = np.intersect1d(w.lang_a.concepts, w.lang_b.concepts)
    assert np.array_equal(shared_named, w.shared)


def test_alpha_one_full_coverage_identical_statistics_up_to_renaming():
    d = Dials(seed=3, alpha=1.0, coverage=1.0, **SMALL)
    w = make_world(d)
    la, lb = w.lang_a, w.lang_b
    assert np.array_equal(la.concepts, lb.concepts)
    assert np.array_equal(la.vectors, lb.vectors)
    assert np.array_equal(la.bias, lb.bias)
    assert la.symbols != lb.symbols                       # different private symbols
    # same emission randomness -> same concept sequence -> corpora equal after renaming
    da = emit_concepts(la, d, np.random.default_rng(11))
    db = emit_concepts(lb, d, np.random.default_rng(11))
    assert len(da) == len(db) and all(np.array_equal(x, y) for x, y in zip(da, db))
    rename = dict(zip(la.symbols, lb.symbols))
    ca, cb = synth.to_symbols(da, la), synth.to_symbols(db, lb)
    assert [[rename[s] for s in sent] for sent in ca] == cb


def test_alpha_zero_world_b_is_the_independent_draw():
    w0 = make_world(Dials(seed=3, alpha=0.0, **SMALL))
    w1 = make_world(Dials(seed=3, alpha=1.0, **SMALL))
    assert np.array_equal(w0.latent_a, w1.latent_a)       # A does not depend on alpha
    mix_stream = np.random.SeedSequence(3).spawn(9)[1]
    g = np.random.default_rng(mix_stream).standard_normal(w0.latent_b.shape)
    assert np.array_equal(w0.latent_b, g)


def test_embedding_step_reads_no_truth(tmp_path, monkeypatch):
    params = list(inspect.signature(train_embeddings).parameters)
    assert params[:3] == ["corpus", "dim", "seed"]
    a, _, w = generate(Dials(seed=2, **SMALL))
    synth.write_truth(w, tmp_path / "truth.json")

    real_open = builtins.open

    def guarded_open(file, *args, **kw):
        if str(file).endswith(".json") or str(tmp_path) in str(file):
            raise AssertionError(f"embedding step opened {file}")
        return real_open(file, *args, **kw)

    def refuse(*args, **kw):
        raise AssertionError("embedding step parsed JSON")
    monkeypatch.setattr(builtins, "open", guarded_open)
    monkeypatch.setattr(json, "load", refuse)
    monkeypatch.setattr(json, "loads", refuse)
    wv = train_embeddings(a, 8, seed=1)
    monkeypatch.undo()
    assert sorted(wv.index_to_key) == sorted(w.lang_a.symbols)


def test_embedding_deterministic():
    a, _, _ = generate(Dials(seed=2, **SMALL))
    w1, w2 = train_embeddings(a, 8, seed=1), train_embeddings(a, 8, seed=1)
    assert np.array_equal(w1.vectors, w2.vectors)


def test_pairing_roundtrip(tmp_path):
    _, _, w = generate(Dials(seed=4, coverage=0.5, **SMALL))
    synth.write_truth(w, tmp_path / "t.json")
    pairs = synth.read_pairing(tmp_path / "t.json")
    ia = dict(zip(w.lang_a.concepts.tolist(), w.lang_a.symbols))
    ib = dict(zip(w.lang_b.concepts.tolist(), w.lang_b.symbols))
    assert pairs == [(ia[c], ib[c]) for c in w.shared.tolist()]


def test_full_vocab_alignment_equals_instrument_at_full_coverage():
    from run_synth import alignment_full_vocab
    from shared_world.score import alignment
    rng = np.random.default_rng(0)
    A, B = rng.standard_normal((80, 6)), rng.standard_normal((80, 6))
    B[:, :3] += A[:, :3]
    ref = alignment(A, B, 5, 300, np.random.default_rng(1))
    full = alignment_full_vocab(A, B, np.arange(80), np.arange(80), 5, 300, np.random.default_rng(1))
    assert ref == full


def test_full_vocab_alignment_counts_unpaired_neighbours_as_misses():
    from run_synth import alignment_full_vocab
    # items 0..3 paired; in A, item 0's nearest neighbour is unpaired item 4
    A = np.array([[1, 0], [0, 1], [-1, 0], [0, -1], [1, 0.01]], float)
    B = A[:4].copy()
    r = alignment_full_vocab(A, B, [0, 1, 2, 3], [0, 1, 2, 3], 1, 10, np.random.default_rng(0))
    assert r.observed < 1.0
