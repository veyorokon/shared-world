"""Gate 2c contract, committed before the run. Pass conditions as tests over results/gate2c/summary.json.

Question: at small item counts (4 to 9), what fraction of an unknown pairing does the best
available estimator recover, as a function of shared fraction alpha, latent dimension, noise and
number of known anchor pairs? "Best available" = exhaustive search over all pairings consistent
with the anchors, scoring each by the orthogonal-Procrustes fit (nuclear norm of the cross-product
of the two item-mean matrices), so no result here can be blamed on a search heuristic.

This is a map of that estimator. It is reported next to the two method maps of gate 2b′.

summary.json schema (written by run_gate2c.py --analyze):
  seeds: {"min": int, "max": int, "unique": bool}
  worlds_per_cell: int
  null_tests:  [{"cell": str, "hits": int, "n_eval": int, "chance": float}]   every alpha = 0 cell
  known_tests: [{"cell": str, "min_accuracy": float}]   every alpha = 1, noise = 0 cell
  curves: free-form (reported, not tested)
"""
import json
from pathlib import Path

import pytest
from scipy.stats import binomtest

SUMMARY = Path(__file__).resolve().parents[2] / "results" / "gate2c" / "summary.json"

# choice: fixed by this contract
TEST_SIZE = 0.05             # conventional test size (Cohen 1988), Bonferroni-divided by the number of null tests
SEED_FLOOR = 300000          # seeds of record start here; lower seeds were used by earlier gates
WORLDS_PER_CELL = 100        # small worlds are cheap; 100 gives a standard error of at most 0.05 on a rate

pytestmark = pytest.mark.skipif(not SUMMARY.exists(), reason="gate 2c has not been run")


@pytest.fixture(scope="module")
def summary():
    return json.loads(SUMMARY.read_text())


def test_seeds_of_record(summary):
    assert summary["seeds"]["unique"] and summary["seeds"]["min"] >= SEED_FLOOR
    assert summary["worlds_per_cell"] == WORLDS_PER_CELL


def test_null_cells_at_chance(summary):
    """C-null: with nothing shared, pooled hits are not above 1 / (number of unanchored items)."""
    tests = summary["null_tests"]
    assert tests, "no null cells reported"
    threshold = TEST_SIZE / len(tests)
    failures = [t["cell"] for t in tests
                if binomtest(t["hits"], t["n_eval"], t["chance"], alternative="greater").pvalue < threshold]
    assert not failures, f"{len(failures)} of {len(tests)} null cells above chance: {failures[:5]}"


def test_known_answer(summary):
    """C-known: full sharing and zero noise give the true pairing in every world."""
    tests = summary["known_tests"]
    assert tests, "no known-answer cells reported"
    bad = [t["cell"] for t in tests if t["min_accuracy"] < 1.0]
    assert not bad, f"known-answer cells below 1.0: {bad[:5]}"
