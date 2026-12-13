"""Gate 3a-prime contract. Written after gate 3a failed its dose check: the pseudo-F score
never detected a seeded change of spread (0 of 200 at every dose, all 8 cells), and emitter
was found nearly nested in recording channel. Committed before the rerun.

Changes from gate 3a, and nothing else:
- the certificate pairs two scores: PERMANOVA pseudo-F (location) and PERMDISP F (spread);
  each seeded shape names the score that must detect it: shifts -> permanova, scale -> permdisp;
- the emitter query is permuted within recording channel; the context query within
  emitter x channel;
- same embeddings (no re-encoding), same call list, same repeats and level; new seeds.
"""
import json
from pathlib import Path

import pytest
from scipy.stats import binomtest, fisher_exact

SUMMARY = Path(__file__).resolve().parents[2] / "results" / "gate3a_prime" / "summary.json"

# choice: fixed by this contract
TEST_SIZE = 0.05
ALPHA = 0.05
SEED_FLOOR = 600000       # gate 3a seeds end at 507207
REPEATS = 200
QUERIES = {"emitter_within_channel", "context_within_emitter_channel"}
DETECTOR = {"shift_random": "permanova", "shift_pc1": "permanova", "scale": "permdisp"}
SPEEDS = {"native", "slow3"}
SCORES = {"permanova", "permdisp"}

pytestmark = pytest.mark.skipif(not SUMMARY.exists(), reason="gate 3a-prime has not been run")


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
