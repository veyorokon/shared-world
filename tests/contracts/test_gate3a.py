"""Gate 3a contract: first certificate on real animal data (Egyptian fruit bat calls).

Committed before any bat audio is encoded. The verdict is this file's output.
Pipeline under test: audio -> frozen encoder (a view) -> vectors -> score -> certifier.
Score: PERMANOVA pseudo-F (Anderson 2001) on a grouping of the calls.
Certifier: (null) pseudo-groupings with no effect must be rejected at the nominal rate;
(dose) a synthetic effect seeded into pseudo-groupings at doubling doses must be detected
more often as the dose rises and always at the largest dose; (views) every encoder is run
on native-rate and time-expanded audio.
"""
import json
from pathlib import Path

import pytest
from scipy.stats import binomtest, fisher_exact

SUMMARY = Path(__file__).resolve().parents[2] / "results" / "gate3a" / "summary.json"

# choice: fixed by this contract
TEST_SIZE = 0.05          # size of every check in this file, Bonferroni within a check
ALPHA = 0.05              # nominal level of the permutation test being certified
SEED_FLOOR = 400000       # gate 3a seeds start here; earlier gates end at 371999
REPEATS = 200             # pseudo-groupings per null check and per dose
SUBSET_FOLDER = "files220"  # figshare folder with the most calls having a known emitter and context
QUERIES = {"emitter", "context_within_emitter"}
SHAPES = {"shift_random", "shift_pc1", "scale"}   # more than one effect shape (arXiv 2609.26186)
SPEEDS = {"native", "slow3"}                      # plain resample vs 3x time expansion

pytestmark = pytest.mark.skipif(not SUMMARY.exists(), reason="gate 3a has not been run")


@pytest.fixture(scope="module")
def summary():
    return json.loads(SUMMARY.read_text())


def cells(summary):
    return [(v, q) for v in summary["views"] for q in v["queries"]]


def test_record(summary):
    assert summary["seeds"]["unique"] and summary["seeds"]["min"] >= SEED_FLOOR
    assert summary["subset"]["folder"] == SUBSET_FOLDER
    assert summary["repeats"] == REPEATS and summary["alpha"] == ALPHA


def test_views_and_queries_complete(summary):
    by_encoder = {}
    for v in summary["views"]:
        by_encoder.setdefault(v["encoder"], set()).add(v["speed"])
        assert {q["query"] for q in v["queries"]} == QUERIES, v["view"]
        for q in v["queries"]:
            assert {d["shape"] for d in q["dose"]} == SHAPES, (v["view"], q["query"])
    assert len(by_encoder) >= 2, "at least two encoders"
    for enc, speeds in by_encoder.items():
        assert speeds == SPEEDS, enc


def test_null_calibrated(summary):
    tests = cells(summary)
    bad = []
    for v, q in tests:
        p = binomtest(q["null"]["rejections"], REPEATS, ALPHA, alternative="greater").pvalue
        if p < TEST_SIZE / len(tests):
            bad.append((v["view"], q["query"], q["null"]["rejections"]))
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
            p = fisher_exact([[a, REPEATS - a], [b, REPEATS - b]], alternative="greater")[1]
            if p < TEST_SIZE / n_pairs:
                bad.append((v["view"], q["query"], d["shape"], "detection falls as dose rises", a, b))
    assert not bad, bad
