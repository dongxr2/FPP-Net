# Reproducing the 2048-bin results

[Project](../README.md) · [Validation](VALIDATION.md) · [Checkpoints](checkpoints.csv) · [Reference arrays](reference) · [Results](results)

All commands below run from the **repository root**. The CLI uses one CPU core. GPU training is opt-in through `train-cuda`. The feature cache and outputs are separate from the archived checkpoints. CPython 3.12 is recommended. Use the pinned versions for strict checks of floating-point features.

## Check the included predictions and weights

```bash
python -m pip install -r revision_2048/requirements.txt
python revision_2048/run.py verify
python revision_2048/audit.py
```

- `verify` checks the source manifests and partitions, validates SHA-256, fold, seed, epoch, shape and parameter count for all 72 selected checkpoints and recomputes run-level BA from the stored out-of-fold probabilities. It does not run the networks on waveforms.
- `audit.py` recomputes the comparison, single-model and ablation scores from window predictions, verifies the source-only epoch choices and checks grouped records, matched durations, the speed exclusions and paired order comparisons. External classifiers are provided as predictions for rescoring. This package includes a training implementation for the main FPP-Net.
- `evaluate` runs the networks on the features and prints the largest score discrepancy and all changes to window and record decisions. The archived scores remain separate. Use a fresh output folder to save local scores.

## Make the feature cache

**Option A.** Extract `kaist-xm-grid2048.zip` and `ceitec-xl-grid2048.zip` from [Releases](https://github.com/dongxr2/FPP-Net/releases) at the repository root. See [release_assets.json](release_assets.json) for file hashes and sizes.

**Option B.** Obtain [KAIST v5](https://doi.org/10.17632/rgn5brrgrn.5) and [CEITEC](https://doi.org/10.5281/zenodo.13889418). Extract the original TDMS and MAT files under separate directories. Replace the example paths below with those directories. Use a fresh cache directory.

```bash
python revision_2048/run.py prepare --dataset kaist --raw data/raw/kaist --cache data2048
python revision_2048/run.py prepare --dataset ceitec --raw data/raw/ceitec --cache data2048
python revision_2048/run.py evaluate --cache data2048 --output outputs/replay2048
```

Preparation matches the raw SHA-256 and all retained offsets. [Record manifests](../data/manifests) supply raw file names, labels and offsets. Their legacy `sha256_features` belongs to the 1024-bin workflow. For this version [features.csv](features.csv) contains the SHA-256 of each record's contiguous row-major little-endian float32 data, without an NPY header. Small changes in FFT or interpolation libraries can affect exact hashes.

| Array under data2048 | Shape | Source |
|---|---|---|
| kaist_grid2048.npy | 10800 × 2 × 2048 | 18 vibration records, 25.6 kHz, 5120 samples per window |
| ceitec_grid2048.npy | 6717 × 6 × 2048 | 56 three-phase current records, 10 kHz, 1710 samples per window |

For C input channels, the first C cache channels contain scaled relative log power. Another C channels contain the scaled local residual for generating the training copy. The model consumes only the first C channels. Per-window processing removes the channel mean, applies a symmetric Hann window, takes squared rFFT magnitude, interpolates on the positive grid through Nyquist, and divides by mean power across channels and bins. The mean and normalized power have floors of 1e-20 and 1e-8. Natural logs are scaled by 1/5 and clipped to [−8, 8]. The second training view halves deviations of a 50 Hz Gaussian-smoothed envelope from its channel mean. See [model.py](model.py). The main model never consumes measured speed. CEITEC uses measured speed to retain whole windows in 500–4000 rpm.

## Refit one fold and seed

```bash
python revision_2048/run.py train --dataset kaist --fold 0 --seed 20261014 --cache data2048 --output outputs/refit
python revision_2048/run.py train --dataset ceitec --fold 0 --seed 20261014 --cache data2048 --output outputs/refit
```

Repeat with folds 0–2 and seeds 20261014–20261025 for the full design. [train_cpu.py](train_cpu.py) implements a portable single-thread fit. Training draws a class, a record of that class and a window from that record. Each of 16 batches per epoch contains 96 windows and their 96 paired copies. The two losses receive equal weight. Adam starts at 0.001, with cosine decay over 120 epochs to 0.00001. Checkpoints are scored every ten epochs.

- KAIST-XM uses the two source motors alternately for validation. Select by mean record BA, break ties by window BA and then the earliest epoch. Refit on both source motors through that epoch.
- CEITEC-XL uses the designated source training and validation loads. Select by window BA, then record BA, then the earliest epoch. Keep those weights without refitting on validation loads.

GPU and CPU training can differ because of dropout, numerical kernels and optimization. Rerunning CPU training is a test of the protocol. The released checkpoints and held-out probabilities reproduce the archived evaluation. The separate fixed-120 analysis uses the ends of the original trajectories.

### Original GPU execution path

With the tested CUDA build (PyTorch 2.8.0+cu129) and one visible GPU, use the following command. Substitute `ceitec` for the other dataset.

```bash
python revision_2048/run.py train-cuda --dataset kaist --fold 0 --seed 20261014 --cache data2048 --output outputs/gpu_refit
```

[train_cuda.py](train_cuda.py) preserves the original training loop, CUDA graph capture, optimizer math, seed reset and single computation stream. It uses PyTorch 2.8 foreach operations. Expose a single GPU with `CUDA_VISIBLE_DEVICES` if necessary. This path saves both the selected checkpoint and the epoch-120 checkpoint. After training, it checks the selected tensors against the archive and reports the outcome. Use an empty output location for repeated fits. The two sampled CUDA fits in [VALIDATION.md](VALIDATION.md) matched exactly. Other hardware or library versions can give different results.

## Read the scores

`reference/kaist.npz` and `reference/ceitec.npz` contain `probability` in seed × window order, `seeds`, binary `label`, `record` identifiers, outer target `domain` and raw zero-based sample `start`. CEITEC includes load and speed metadata. All arrays load with `allow_pickle=False`. For each window, only the weights from its outer test fold were used. Each record stays within one fold. No healthy target reference is used.

| Group | Seeds |
|---|---|
| A | 20261014, 20261015, 20261016 |
| B | 20261017, 20261018, 20261019 |
| C | 20261020, 20261021, 20261022 |
| D | 20261023, 20261024, 20261025 |

Average fault probabilities first over the three members of each group and then over the observation windows. A fault requires a score strictly above 0.5. For each target fold, BA averages sensitivity and specificity. Average all three folds equally. Report the mean and sample SD for 12 seeds or four ensembles. A single fixed classifier has no seed SD. Intervals for pooled record counts in [conditional_intervals.csv](results/conditional_intervals.csv) are conditional on the record-independence assumption. They do not quantify uncertainty across new motors.

| File in results | Interpretation |
|---|---|
| [comparison.csv](results/comparison.csv) | Main comparison, single-model and ablation rows. The comparison includes 15 primary pipelines and five matched-input controls. |
| [runs.csv](results/runs.csv), [folds.csv](results/folds.csv), [records.csv](results/records.csv) | Primary 2048-bin results, including the individual record decisions. |
| [source_validation.csv](results/source_validation.csv) | Source scores in percent at each checkpoint and the selected epoch. |
| [duration.csv](results/duration.csv) | Continuous blocks, matched-window record scores and full records. CEITEC keeps 5600 windows in complete 25-window blocks for the matched analysis. |
| [by_load_summary.csv](results/by_load_summary.csv) | Per-load window scores. −1 pools nonzero loads. |
| [ceitec_0Nm_by_turns.csv](results/ceitec_0Nm_by_turns.csv) | Detected records at zero load for each turn count and each ensemble. One record per condition. |
| [ceitec_0Nm_duration_exploratory.csv](results/ceitec_0Nm_duration_exploratory.csv) | Exploratory matched-duration check for the 700 eligible zero-load windows. |
| [kaist_by_resistance_ohm.csv](results/kaist_by_resistance_ohm.csv) | Detected records at each resistance, mapped from fault type, motor and severity in the [source article](https://doi.org/10.1016/j.dib.2023.108952). |
| [speed_holdout.csv](results/speed_holdout.csv), [speed_joint.csv](results/speed_joint.csv) | Speed exclusions and fixed-Hz versus order results on identical low/high-speed windows. Deltas use unrounded BA. |
| [ceitec_order.csv](results/ceitec_order.csv) | Additional speed-assisted, load-only comparison. Here `fpp` denotes the order-input FPP-Net. |
| [weight_summary.csv](results/weight_summary.csv), [bands.csv](results/bands.csv), [mask_records.csv](results/mask_records.csv) | Position weights and perturbation sensitivity. A perturbation does not establish fault causality. |
| [kaist_current_anchors.csv](results/kaist_current_anchors.csv) | First, middle and last 2 s segments of 45 distinct current files. The 200 Hz line is an empirical reference. The source article lists four poles. |
| [kaist_current_ensemble_summary.csv](results/kaist_current_ensemble_summary.csv) | Five additional current representations on the 18 retained KAIST conditions, trained separately from the vibration models. |
| [latency.csv](results/latency.csv) | Three rounds of single-core timing. Report the mean of the three medians. |

The two `*_controls.npz` files use the model identifiers in [comparison.csv](results/comparison.csv). Main 2048 is `grid2048` in the primary arrays. `fpp` in the fixed-frequency comparison is the earlier 1024-bin, two-input variant. `global` and `sort` change the readout. `base` removes the second view and `duplicate` repeats an unmodified view. `grid512` and `grid1024` retain the attenuated copy. `cnn_select` and the four `*_matched*` models are the additional refits. Fixed classifiers have one output row. Other arrays contain 12. Speed-subset arrays beginning with `low_` or `high_` follow the ordered indices satisfying `rpm_max < 1000` or `rpm_min >= 3000`. The old and new models in the joint comparison are the earlier and revised architectures, respectively.

## Limits

The same small benchmark was examined during development. The revised configuration and the mean over tasks are exploratory. The results describe the retained records, with a single healthy KAIST record for each motor. CEITEC supplies one machine. Its cross-load results provide no direct evidence of cross-motor generalization to traction motors. The [source credits](../NOTICE.md) apply to all derived measurement data.
