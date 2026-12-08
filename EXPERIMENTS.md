# Experiment log — 2026-10-31

Goal: classify the unlabeled hits in `Data/261029/20261021 LTOLi GF real/CH1` (1000 random files, seed 42)
with models trained on `Data/260928` (normal / gassing / cracking), fixing two problems of the previous
best run (`result/2026-10-31_01-52-42 wavelet 3 min_max aic`, XGBoost):

1. **False negatives**: 522 / 1000 hits predicted *Normal*, although every file is an abnormal AE hit.
2. **Gassing band too broad**: predicted *Gassing* has high values between 100 and 250 kHz, whereas gassing
   is expected below 100 kHz.

## How to replicate

```bash
bash main.sh                  # all experiments, run sequentially on this computer
bash main.sh 9                # run only experiment 9 (indices are zero-based)
```

`main.sh` prefers a project-local `.venv`, `bat_ae`, or `mini_env` environment if present; otherwise it
uses the active Python environment. Set `PYTHON` to an interpreter path to choose a different environment.

The recommended run is equivalent to:

```bash
python main.py --N 500 --pulse-detection --unlabel 1000 --cnn_kernel 10 --cnn-patience 5 \
    --method wavelet --no-aic --classes normal gassing cracking --min_max_scale \
    --snr-gate 4.5 --reject-quantile 0.99 --run-name "wavelet 3 min_max no-aic gate reject99"
```

Each run writes `result/<timestamp> <run name>/`. New outputs per run:

- `dataset-new/summary.csv`: files per model × predicted class, with the mean share of onset-window power in
  the 0–100 / 100–300 / 300–600 / 600–1000 kHz bands. This puts a number on "where the energy of the
  predicted gassing hits sits".
- `dataset-new/predictions.csv`: per file and model, the predicted class, SNR and band-power shares.
- `dataset-new/class_spectra/*_by_class.png`: now has an extra **Unknown** column when rejection is on.
- In the SLURM log: SNR percentiles per training class and for the unlabeled data, and the rejector's
  thresholds and acceptance rate on the labeled test split.

## What was changed in `main.py`

| Option | What it does |
|---|---|
| `--run-name NAME` | Appended to the result folder name, so parallel runs don't collide and folders are self-describing. |
| `--snr-gate G` | **Fix for problem 1.** SNR = peak \|amplitude\| of the onset window / std of all samples recorded before it. An unlabeled hit with SNR ≥ G cannot be predicted Normal; it gets its most probable non-Normal class. Hits below G keep the model's prediction. `--snr-gate 0` forbids Normal entirely. |
| `--reject-quantile q` (`--reject-k 5`) | **Fix for problem 2: open-set rejection.** Each onset window is described by its *spectral shape*: log of the normalized power in 50 kHz bands from 0 to 1 MHz, independent of amplitude. For each training class, a threshold is the q-quantile of the leave-one-out 5th-nearest-neighbour distance among that class's training files. An unlabeled hit whose distance to its predicted class exceeds the threshold becomes **Unknown**. The labeled test split checks the rejector: with q = 0.99, 93–100% of labeled test files are accepted. |

The gate and the rejector only post-process the unlabeled predictions. Training, the labeled test accuracy
(XGBoost 0.987) and the held-out *mixed* results do not change.

**Choosing the gate value (4.5):** the training data (log, AIC onsets) gives these SNR percentiles (1 / 10 / 50 / 90 / 99):

| class | 1% | 10% | 50% | 90% | 99% |
|---|---|---|---|---|---|
| Normal | 2.2 | 2.4 | 2.9 | 3.6 | 5.0 |
| Gassing | 8.0 | 9.3 | 11.4 | 14.6 | 18.3 |
| Cracking | 7.2 | 9.2 | 12.3 | 19.5 | 27.8 |

So 4.5 lies between Normal and the abnormal classes. It is taken from the training data, not from knowing the answer on the new data.

## Results (XGBoost, 1000 unlabeled files)

| # | Run name | Normal | Gassing | Cracking | Unknown | Gassing power < 100 kHz |
|---|---|---|---|---|---|---|
| 0 | wavelet 3 min_max aic (previous best, reproduced) | 522 | 98 | 380 | – | 0.34 |
| 1 | … aic gate | 248 | 219 | 533 | – | 0.32 |
| 2 | … aic gate reject95 | 231 | 0 | 224 | 545 | – |
| 3 | … aic gate reject99 | 248 | 2 | 391 | 359 | 0.61 |
| 4 | … no-aic gate reject95 | 2 | 0 | 127 | 871 | – |
| 5 | mel … aic gate reject95 | 232 | 0 | 236 | 532 | – |
| 6 | wavelet 4 (with mixed) aic gate reject95 | 231 | 0 | 129 (+91 mixed) | 549 | – |
| 7 | … aic no-normal (gate 0) reject95 | 0 | 0 | 227 | 773 | – |
| 8 | … no-aic gate | 3 | 385 | 612 | – | 0.30 |
| **9** | **… no-aic gate reject99** | **2** | **1** | **390** | **607** | 0.21 |

For reference, training gassing hits have a median of 0.91 of their power below 100 kHz.

**Recommended: #9** (`wavelet 3 min_max no-aic gate reject99`):

- Normal drops from 522 to 2.
- Cracking is a clean ~480 kHz band.
- The 100–300 kHz energy (including the ~250 kHz line) moves to Unknown instead of widening Gassing.

Run #3 gives the cleanest-looking Gassing panel: 2 hits, a band below 100 kHz. But it keeps 248 Normal, because AIC
places the onset after the trigger spike of weak hits, so their SNR drops to noise level. Without AIC
the window starts at the trigger (t = 0) and 99% of hits have SNR ≥ 4.7.

## Why the target picture cannot be fully reached with this training data

1. **No new hit looks like training gassing.** Training gassing has a median of 91% of its power
   below 100 kHz, and 90% of its hits have more than 79%. Of the 1000 new hits, **none** reaches 79% and only 43 exceed 50%
   (median 19%). The new hits' dominant band is 100–300 kHz for 444 files, 300–600 kHz for 323, and below
   100 kHz for 225, but those 225 are broadband rather than narrow-band. The old Gassing column was therefore
   "hits closer to gassing than to cracking", not gassing-like hits. Once the model may say "Unknown",
   Gassing becomes (almost) empty in every configuration. The model was not too lax; the data simply contains
   (almost) no hits of the training-gassing type.
2. **The 100–300 kHz events have no class in the training data.** Gassing has almost none there (4 / 300
   files dominant in 100–300 kHz), and neither does cracking (~480 kHz). The plating data `Data/261012` was
   checked as a possible label. It is itself a mixture (<100 kHz: 134, 400–600 kHz: 93, 100–200 kHz: 9 of 300 files), so
   it does not explain this band. The ~250 kHz line appears in *every* predicted class of the new data,
   including Normal. That points to the new setup (sensor / coupling / LTO–Li cell resonance) more than a
   failure mechanism. Either way, a classifier can only assign it to a known class if a labeled example exists.
3. **Domain shift between datasets.** The two datasets differ in record layout (3000 samples starting at 0 vs
   6144 samples with 200 µs pre-trigger), cell chemistry (training cell vs LTO/Li), and amplitude: new hits
   have a median peak of 0.021 V vs 0.025 (gassing) and 0.029 V (cracking), close to training Normal (0.013 V).
   The models use absolute scalogram magnitudes, so weaker hits whose energy sits in a band the P90 mask
   barely covers look "quiet", and that is what used to make them Normal.
4. **A small part of the new files really is noise-like.** With AIC, ~20% of files have SNR < 3. Their
   plots show only a single spike at the trigger and no burst, e.g. `LTOLi 2026 10 21_1_47610453586`. The
   hardware fired on them, but the waveform cannot be told apart from training Normal. Forcing them abnormal
   (run #7, `--snr-gate 0`) adds them to Unknown, not to Gassing.

## Suggested next steps

- Label a few dozen new hits from the 100–300 kHz group (Unknown in #9, `predictions.csv`) and add them as a
  class, or relabel them as gassing if domain knowledge says LTO/Li gassing sits higher in frequency in this setup.
- Record a gassing-only (and normal-noise) reference with the new sensor / cell setup, so the band shift caused by the
  setup can be measured instead of guessed.
