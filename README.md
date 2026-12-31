# FPP-Net

**Cross-Domain Stator Fault Detection in Permanent-Magnet Synchronous Motors Using a Lightweight Frequency-Position-Preserving Network**

Chunpeng Liu, Xiaorui Dong, Yuze Guo, Shipeng Zhang, Huayu Wang and Zekai Lin

[中文说明](README_zh.md) · [2048-bin protocol](revision_2048/README.md) · [Result tables](revision_2048/results) · [Data credits](NOTICE.md) · [Earlier 1024-bin workflow](README_legacy.md)

## Revised study

This study asks whether a compact network can detect stator winding faults on a motor or load held out from training. KAIST-XM uses vibration on three motors. CEITEC-XL uses three currents from one motor at eight loads. The models are trained separately. They predict healthy versus faulty, without identifying the fault type or severity.

The revised [FPP-Net](revision_2048/model.py) reads relative log power on a fixed 2048-bin frequency grid. A second view with an attenuated spectral envelope is used during training. Inference needs only one view, with no speed channel. The readout retains 64 ordered frequency positions.

| Task | Records | Windows | Window BA (%) | Record BA (%) |
|---|---:|---:|---:|---:|
| KAIST-XM · unseen motor | 18 | 10,800 | 68.06 ± 1.34 | 69.44 ± 3.93 |
| CEITEC-XL · unseen loads | 56 | 6,717 | 94.38 ± 0.78 | 98.38 ± 1.39 |

Each value is a mean and sample standard deviation over four disjoint three-seed ensembles. Each run averages balanced accuracy (BA) equally across the three outer folds. Only three healthy records are available on KAIST-XM. On CEITEC-XL, zero-load window BA is 67.92 ± 4.27%. Seed variation describes training on the same records. Validation on independent acquisitions remains open.

## Reproduce the main results

Run these commands from the repository root in a Python 3.12 environment. The first two checks need no downloaded data.

```bash
python -m pip install -r revision_2048/requirements.txt
python revision_2048/run.py verify
python revision_2048/audit.py
```

To run the 72 selected checkpoints, extract both [processed data assets](revision_2048/release_assets.json) from [Releases](https://github.com/dongxr2/FPP-Net/releases) at the repository root, or [build them from the raw measurements](revision_2048/README.md#make-the-feature-cache).

```bash
python revision_2048/run.py evaluate --cache data2048
```

[Reproduction guide](revision_2048/README.md) · [Validation log](revision_2048/VALIDATION.md) · [Benchmark scores](revision_2048/results/comparison.csv) · [Checkpoints](revision_2048/checkpoints.csv)

## Version and data provenance

The revised workflow lives in `revision_2048/`. The root-level `run.py`, `fpp_net.py`, `checkpoints/`, `results/` and the v1 feature assets remain available for the [original 1024-bin study](README_legacy.md). The two versions share record manifests and outer splits. Their input tensors and checkpoints differ.

Please credit [Jung et al., KAIST v5](https://doi.org/10.17632/rgn5brrgrn.5) and [Kozovsky et al., CEITEC](https://doi.org/10.5281/zenodo.13889418) along with the [software](CITATION.cff). The code is under the [MIT license](LICENSE). Derived measurement data retain the original CC BY 4.0 terms described in [NOTICE.md](NOTICE.md).
