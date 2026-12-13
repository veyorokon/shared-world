"""Gate 3a-double-prime contract. Gate 3a-prime failed its null check for the spread score:
PERMDISP rejected 22 to 200 of 200 pure-shuffle pseudo-groupings because it used residual
permutation, not the certifier's shuffle. Lead's settling test (scratchpad settle_pd.py,
AVES native, emitter within channel): with label permutation within strata and the statistic
recomputed, 8 of 100 rejections. Committed before the rerun.

One change from gate 3a-prime: every score's p-value comes from the same shuffle, labels
permuted within strata with the statistic recomputed from scratch. Same checks, same
embeddings, same queries, shapes, repeats and level; new seeds.
"""
import json
from pathlib import Path

import pytest
from scipy.stats import binomtest, fisher_exact

SUMMARY = Path(__file__).resolve().parents[2] / "results" / "gate3a_dprime" / "summary.json"

# choice: fixed by this contract
TEST_SIZE = 0.05
ALPHA = 0.05
SEED_FLOOR = 800000       # gate 3a-prime seeds end at 704407; the settling test used 900000 as one generator seed
REPEATS = 200
QUERIES = {"emitter_within_channel", "context_within_emitter_channel"}
DETECTOR = {"shift_random": "permanova", "shift_pc1": "permanova", "scale": "permdisp"}
SPEEDS = {"native", "slow3"}
SCORES = {"permanova", "permdisp"}

pytestmark = pytest.mark.skipif(not SUMMARY.exists(), reason="gate 3a-double-prime has not been run")


@pytest.fixture(scope="module")
def summary():
    return json.loads(SUMMARY.read_text())


def cells(summary):
    return [(v, q) for v in summary["views"] for q in v["queries"]]


def test_record(summary):
    assert summary["seeds"]["unique"] and summary["seeds"]["min"] >= SEED_FLOOR
    assert summary["repeats"] == REPEATS and summary["alpha"] == ALPHA
    by_encoder = {}
    for v in summary["views"]:
        by_encoder.setdefault(v["encoder"], set()).add(v["speed"])
        assert {q["query"] for q in v["queries"]} == QUERIES, v["view"]
        for q in v["queries"]:
            assert {(d["shape"], d["score"]) for d in q["dose"]} == set(DETECTOR.items())
    assert len(by_encoder) >= 2 and all(s == SPEEDS for s in by_encoder.values())


def test_null_calibrated_both_scores(summary):
    tests = [(v, q, sc) for v, q in cells(summary) for sc in SCORES]
    bad = []
    for v, q, sc in tests:
        rej = q["null"][sc]["rejections"]
        if binomtest(rej, REPEATS, ALPHA, alternative="greater").pvalue < TEST_SIZE / len(tests):
            bad.append((v["view"], q["query"], sc, rej))
    assert not bad, bad


def test_dose_response(summary):
    curves = [(v, q, d) for v, q in cells(summary) for d in q["dose"]]
    n_pairs = sum(len(d["detections"]) - 1 for _, _, d in curves)
    bad = []
    for v, q, d in curves:
        det = d["detections"]
        assert d["doses"] == sorted(d["doses"]) and len(det) == len(d["doses"])
        if det[-1] != REPEATS:
            bad.append((v["view"], q["query"], d["shape"], "largest dose not always detected", det[-1]))
        for a, b in zip(det, det[1:]):
            if fisher_exact([[a, REPEATS - a], [b, REPEATS - b]], alternative="greater")[1] < TEST_SIZE / n_pairs:
                bad.append((v["view"], q["query"], d["shape"], "detection falls as dose rises", a, b))
    assert not bad, bad
