import numpy as np
import pytest
from shared_world import real


def test_one_to_one_drops_both_directions():
    pairs = [("and", "y"), ("and", "e"), ("cat", "gato"), ("kitten", "gato"), ("dog", "perro"), ("dog", "perro")]
    assert real.one_to_one(pairs) == [("dog", "perro")]


def test_build_pairs_vocab_filter_and_order():
    pairs = [("dog", "perro"), ("cat", "gato"), ("fish", "pez")]
    out = real.build_pairs(pairs, ["cat", "dog"], ["perro", "gato", "pez"])
    assert out == [("cat", "gato", 0, 1), ("dog", "perro", 1, 0)]


def test_draw_deterministic_and_distinct():
    items = list(range(100))
    a, b = real.draw(items, 10, 3), real.draw(items, 10, 3)
    assert a == b and len(set(a)) == 10 and real.draw(items, 10, 4) != a
    with pytest.raises(ValueError):
        real.draw(items, 101, 0)


def _vec(w, vals):
    return w + " " + " ".join(str(v) for v in vals)


def test_parse_vec_lines():
    lines = ["5 4", _vec("a", [1, 0, 0, 0]), _vec("a", [0, 1, 0, 0]), _vec("zero", [0, 0, 0, 0]),
             _vec("nan", [float("nan"), 1, 1, 1]), "short 1 2", _vec("b", [0, 1, 0, 0]), _vec("c", [0, 0, 1, 0])]
    words, X, dropped = real.parse_vec_lines(lines, 2, dim=4)
    assert words == ["a", "b"] and X.shape == (2, 4)
    assert dropped == {"duplicate": 1, "bad_width": 1, "nonfinite_or_zero": 2}


def test_parse_vec_rejects_wrong_header():
    with pytest.raises(ValueError):
        real.parse_vec_lines(["3 5", "a 1 2 3 4 5"], 1, dim=4)


def test_read_dictionary(tmp_path):
    p = tmp_path / "d.txt"
    p.write_text("and y\nbad line here\ncat gato\n", encoding="utf-8")
    pairs, skipped = real.read_dictionary(p)
    assert pairs == [("and", "y"), ("cat", "gato")] and skipped == 1


def test_save_load_roundtrip(tmp_path):
    X = np.eye(3, dtype=np.float32)
    real._save(tmp_path, "x", ["a", "b", "c"], X, {})
    w, Y = real.load_vectors(tmp_path, "x")
    assert w == ["a", "b", "c"] and (Y == X).all()


def test_safe_pickle_accepts_str_list_and_refuses_globals():
    import io
    import pickle
    assert real.safe_load_word_list(io.BytesIO(pickle.dumps(["a", "b"], protocol=2))) == ["a", "b"]

    class Evil:
        def __reduce__(self):
            return (print, ("pwned",))
    with pytest.raises(pickle.UnpicklingError):
        real.safe_load_word_list(io.BytesIO(pickle.dumps(Evil())))
    with pytest.raises(ValueError):
        real.safe_load_word_list(io.BytesIO(pickle.dumps([1, 2])))


def test_k_rule_and_freq_bins():
    import run_real
    assert [run_real.k_for(n) for n in (3, 4, 5, 10, 21, 1000)] == [1, 1, 2, 4, 10, 10]
    b = run_real.freq_bins([50, 10, 30, 20], n_bins=2)
    assert list(b) == [1, 0, 1, 0]


def test_parse_headerless_glove():
    w, X, _ = real.parse_vec_lines(["a 1 0", "b 0 1"], 5, dim=2, header=False)
    assert w == ["a", "b"] and X.shape == (2, 2)
