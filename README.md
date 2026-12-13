# shared-world: a detectability map for call–context structure

**Question.** If two communication systems share a world but no ancestor, does shared structure show up in their representation spaces, and could it be used to recover what signals mean? This repository is the groundwork: an instrument, and a map of when it can see anything.

**Status (December 2026): work in progress.** Everything below is on human-language embeddings and synthetic worlds. No animal recordings have been analysed yet.

## What is here

| Piece | What it does |
|---|---|
| `shared_world/score.py` | Neighbourhood-overlap score between two paired spaces, with a permutation null and a stratified (frequency- or count-matched) null |
| `shared_world/synth.py`, `run_synth.py` | Synthetic two-language worlds with a dial for how much structure is shared |
| `shared_world/real.py`, `run_real.py` | The same score on public word embeddings for nine languages |
| `shared_world/synth_items.py`, `run_gate2.py` | The detectability map: items × calls per item × per-call noise × shared fraction |
| `shared_world/meters.py`, `place_on_map.py` | The meters that place a real dataset on the map |
| `shared_world/recover.py`, `run_gate2b.py` | Recovery of an unknown pairing with two published matching methods (see caveats) |

## Results so far

**1. The score works on human languages.** 1,435 paired words, 10 neighbours, chance 0.007, same-language ceiling 0.57.

| vs English | es | fr | de | ru | fi | ja | zh | vi |
|---|---|---|---|---|---|---|---|---|
| overlap | 0.44 | 0.41 | 0.30 | 0.30 | 0.30 | 0.27 | 0.26 | 0.25 |

**2. Frequency alone can look like alignment.** In synthetic worlds with nothing shared, the plain permutation null is rejected (z ≈ 18 with small, noisy corpora). A frequency-stratified null removes this. The stratified null is the null of record throughout.

**3. Detectability map** (`results/gate2/`). Largest per-call noise, in units of between-item signal, at which planted structure is detected with power ≥ 0.8 (full sharing; 20 worlds per cell; 648 null cells, none rejected after correction).

| items \ calls per item | 1 | 4 | 16 | 64 | 256 | 1024 |
|---|---|---|---|---|---|---|
| 4 | never | never | never | never | never | never |
| 8 | 0.5 | 2 | 2 | 4 | 8 | 16 |
| 16 | 1 | 2 | 4 | 8 | 16 | 32 |
| 64 | 2 | 4 | 8 | 16 | 16 | 64 |
| 256 | 2 | 4 | 8 | 16 | 32 | 64 |

Tolerable noise doubles with each fourfold increase in calls per item. With the uneven call counts of a real corpus (Egyptian fruit bat annotations, 26–131 situations), the limit is 16–32.

## Caveats

- One generator family (isometric views of a shared Gaussian latent, independent per-call noise); limits are resolved to a factor of two.
- The recovery results are a map of two specific methods, not of what is recoverable. The generator at zero observation noise is the model of Niu, Schramm & Xu (2026, arXiv:2607.08538), who prove recovery is possible at lower shared fractions than those methods reach. Detection being easier than recovery, and anchors ≈ dimension, are known results (Dai, Cullina & Kiyavash 2019; Even et al. 2024, arXiv:2405.14532).
- With uneven call counts, matching methods beat plain chance even when nothing is shared. Any recovery claim on real data needs a count-matched chance level.
- Related calibration work: Gröger, Wen & Brbić (2026, arXiv:2602.14486).

## Place your dataset on the map

No data leaves your machine; the script prints a short JSON summary.

```
uv sync
uv run python place_on_map.py --items items.txt --emb calls.npy
```

`items.txt` has one line per call naming the situation or call type it belongs to; `calls.npy` has one embedding row per call in the same order. The output gives the number of items, calls per item, and a split-half noise estimate: the axes of the map above.

## Reproduce

```
uv sync
uv run pytest -q
uv run python run_gate2.py --workers 12     # about 35 minutes
uv run python run_gate2.py --analyze
```

`run_real.py` downloads public embeddings (about 2 GB) on first use.

## Contact

Vahid Eyorokon. Issues and pull requests welcome.
