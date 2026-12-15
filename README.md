# shared-world: a detectability map for call–context structure

**Question.** If two communication systems share a world but no ancestor, does shared structure show up in their representation spaces, and could it be used to recover what signals mean? This repository is the groundwork: an instrument, and a map of when it can see anything.

**Status (December 2026): work in progress.** Results 1 to 4 are on human-language embeddings and synthetic worlds. Result 5 is the first check of the instrument on real animal recordings; it certifies the instrument and is not a claim about what the calls mean.

## What is here

| Piece | What it does |
|---|---|
| `shared_world/score.py` | Neighbourhood-overlap score between two paired spaces, with a permutation null and a stratified (frequency- or count-matched) null |
| `shared_world/synth.py`, `run_synth.py` | Synthetic two-language worlds with a dial for how much structure is shared |
| `shared_world/real.py`, `run_real.py` | The same score on public word embeddings for nine languages |
| `shared_world/synth_items.py`, `run_gate2.py` | The detectability map: items × calls per item × per-call noise × shared fraction |
| `shared_world/meters.py`, `place_on_map.py` | The meters that place a real dataset on the map |
| `shared_world/recover.py`, `run_gate2b.py` | Recovery of an unknown pairing with two published matching methods (see caveats) |
| `shared_world/exhaustive.py`, `run_gate2c.py` | Recovery by exhaustive search over pairings, for 4 to 9 items |
| `shared_world/certify.py`, `shared_world/bat_calls.py`, `run_gate3a*.py` | Certification on real recordings: shuffled labels (known zero) and seeded effects (known dose) |
| `tests/contracts/` | Pass conditions for each run, written as tests and committed before the run |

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

**4. Recovery by exhaustive search** (`results/gate2c/`). Share of worlds in which the whole pairing is recovered exactly, with no known pairs, no observation noise and a 16-dimensional latent, against the shared fraction (100 worlds per cell).

| items \ shared fraction | 0.4 | 0.6 | 0.7 | 0.8 | 0.9 | 1 |
|---|---|---|---|---|---|---|
| 7 | 0.05 | 0.25 | 0.49 | 0.85 | 0.99 | 1.00 |
| 8 | 0.02 | 0.23 | 0.46 | 0.87 | 1.00 | 1.00 |
| 9 | 0.01 | 0.16 | 0.65 | 0.90 | 0.99 | 1.00 |

The published matching method tested earlier recovers far less on the same worlds, so the earlier "recovery fails at partial sharing" was a property of that method.

**5. The instrument on real calls** (`results/gate3a_dprime/`). 3,357 Egyptian fruit bat calls from one folder of the public corpus (Prat et al. 2017), ten bats, embedded with two frozen audio encoders at two playback speeds. Two scores are used: one for a difference in location between groups (PERMANOVA pseudo-F) and one for a difference in spread (PERMDISP). Labels are shuffled within recording channel.

| Check | Result |
|---|---|
| Shuffled groupings flagged at the 5% level (10 of 200 expected) | 5 to 14 of 200 (location), 7 to 12 of 200 (spread) |
| Seeded shift in location | detected in 200 of 200 at the largest dose, in every view |
| Seeded change in spread | detected in 200 of 200 at the largest dose, in every view |

Three contracts were needed. The first failed because the location score cannot see a change in spread. The second failed because the spread score used a different shuffle from the one being certified. All three contracts and their results are in the repository.

Two observations from the certified instrument, neither new: calls differ by bat within a recording channel, and by annotated context within bat and channel, in every view. An apparent difference between bats in how variable their calls are disappeared in two of four views once the shuffle respected the recording channel; without that, it would have been reported as a finding about bats when it was a difference between microphones.

## Caveats

- The bat result covers one folder, ten bats and two sets of recording channels. Effects were seeded in the encoders' output, not in the audio, so the certificate says nothing about what the encoders discard. Sensitivity is certified only for the three seeded shapes. Within a channel, bat identity is still mixed with position and recording date.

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
uv run pytest -q tests/contracts/test_gate3a_dprime.py   # checks the stored bat results against their contract
```

`run_real.py` downloads public embeddings (about 2 GB) on first use.

`tests/contracts/test_gate3a.py` and `test_gate3a_prime.py` each have one failing test on purpose: they are the record of the two contracts that did not pass.

## Contact

Vahid Eyorokon. Issues and pull requests welcome.
