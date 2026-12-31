# Validation of the fixed-frequency revision

The reference arrays were checked against the archived experiments before packaging. Reproduction used CPython 3.12.11, NumPy 2.1.2, SciPy 1.16.2, npTDMS 1.12.1 and PyTorch 2.8.0+cu129. CPU numerical libraries and PyTorch used one logical CPU and one thread. Only the explicit GPU training test used an RTX 5090, with one computation stream.

## End-to-end inference

| Check | KAIST-XM | CEITEC-XL |
|---|---:|---:|
| Raw files checked by SHA-256 | 18 | 56 |
| Rebuilt windows | 10,800 | 6,717 |
| Matching per-record feature hashes | 18/18 | 56/56 |
| Source-selected weight files checked and evaluated | 36/36 | 36/36 |
| Maximum CPU vs. archived absolute probability difference | 2.623 × 10⁻⁶ | 2.742 × 10⁻⁶ |
| Different single-model window decisions | 0 / 129,600 | 0 / 80,604 |
| Different single-model record decisions | 0 / 216 | 0 / 672 |
| Different ensemble window decisions | 0 / 43,200 | 0 / 26,868 |
| Different ensemble record decisions | 0 / 72 | 0 / 224 |

The rebuilt feature arrays matched the original array files byte for byte. Each of the 12 seed rows contains held-out predictions, in the record manifest order. [audit.py](audit.py) also verified all 50 comparison, single-model and ablation rows per dataset, all 72 epoch selections, matched observation durations, the CEITEC speed holdouts and the joint comparisons with order normalization. Baseline results were rescored from archived predictions.

## Training tests

Full refits on fold 0, seed 20261014, were tested once per device path and dataset.

| Training path | KAIST-XM epoch | CEITEC-XL epoch |
|---|---:|---:|
| Archived source selection | 110 | 90 |
| Single-stream CUDA | 110 | 90 |
| Portable CPU | 70 | 90 |

Both sampled CUDA runs exactly matched the original source-validation histories, selected model tensors and epoch-120 tensors. The CPU path illustrates protocol-level reproducibility. Its KAIST choice differed. The other 70 released weights were tested by inference and source-history checks. A complete 72-model retraining was outside these packaging checks.

## Timing and storage

The [timing table](results/latency.csv) contains three rounds on a fixed logical CPU of an Intel Core i7-14700K. Each round used 20 warm-ups and 100 calls. Times include preprocessing once per raw window and exclude sensor transfer, model loading and file access. The means of the three medians are specific to the test system.

| Dataset | Parameters per model | Three-model FP32 weights | Three selected .pt files | Single / ensemble ms |
|---|---:|---:|---:|---:|
| KAIST-XM | 17,154 | 205,848 B | 216,483 B | 0.274 / 0.512 |
| CEITEC-XL | 17,266 | 207,192 B | 217,827 B | 0.323 / 0.583 |

File sizes include serialization overhead. Neither column measures process memory. The complete evaluation archive holds 12 seeds for each of three folds per dataset, while a single ensemble uses three checkpoints from the same fold.
