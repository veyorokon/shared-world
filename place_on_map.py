"""Compute the map's meters for your own dataset. Nothing is uploaded; it prints a small JSON summary.

usage:
  uv run python place_on_map.py --items items.txt --emb calls.npy [--emb context.npy]

  items.txt   one line per call: any label naming the situation / call type / context that call belongs to
  calls.npy   float array, one row per call (same order as items.txt): any embedding of the call
  (a second --emb, e.g. an embedding of the surroundings at each call, is measured the same way)

output: number of items, calls per item (min / median / max), and per embedding the split-half
reliability of item means and a within/between noise ratio. Those are the axes of the detectability map.
"""
import argparse
import json

import numpy as np

from shared_world.meters import meters


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--items", required=True)
    ap.add_argument("--emb", action="append", default=[])
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    with open(a.items) as f:
        labels = [line.rstrip("\n") for line in f if line.strip()]
    _, ids = np.unique(np.asarray(labels), return_inverse=True)
    embs = [np.load(p) for p in a.emb] or None
    out = meters(ids, embs, seed=a.seed)
    out["counts"].pop("sorted", None)   # keep the summary small; per-item counts are not needed to place a dataset
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
