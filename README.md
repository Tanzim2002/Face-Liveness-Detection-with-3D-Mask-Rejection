# Face liveness detection with 3D-mask rejection

BRAC University · CSE425 Neural Networks

This project studies whether a face presentation is live. A single CNN scores each face crop. The evaluation uses one threshold selected on validation recordings and frozen before test scoring.

**Status** — The WMCA metadata audit, RGB preparation code and CNN pipeline are ready for team review. The tests exercise public metadata and synthetic arrays. Real RGB data requires Idiap approval. No WMCA performance numbers have been measured.

## Reproduce the dataset table

Use Python 3.10 or later in the repository root. The first run retrieves eight public text files from a pinned GitHub revision and checks their SHA-256 digests. It uses only the Python standard library.

```sh
python -m src.protocol
```

| Grandtest split | Live | All attacks | Total | Rigid masks | Flexible masks | 3D masks | Print | Replay |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Train | 124 | 441 | 565 | 26 | 111 | 137 | 68 | 152 |
| Validation | 108 | 449 | 557 | 62 | 131 | 193 | 66 | 116 |
| Test | 115 | 442 | 557 | 49 | 137 | 186 | 66 | 80 |
| **Total** | **347** | **1,332** | **1,679** | **137** | **379** | **516** | **200** | **348** |

The attack columns are subsets of all attacks. The 3D subset combines rigid and flexible masks. Paper masks, glasses and fake heads have their own categories in [the complete table](results/protocol_counts.csv). Every row represents a recording, even when several frames are sampled. See [data sources and checks](docs/data.md) before interpreting these counts.

The local manifest is `data/manifest.csv`. The public summary is `results/protocol_counts.csv`.

## Prepare approved RGB data

1. Request the free preprocessed RGB version from [Idiap on Zenodo](https://zenodo.org/records/4580313). Use only the files and machines covered by the authorization. Keep the assigned data, credentials, agreement and any face examples outside the public repository.
2. Extract **only the preprocessed RGB files** to a local directory, for example `data/rgb/`. Retain the original HDF5 file names. The reader expects already aligned face crops. It rejects missing or duplicate recordings.
3. In a Python environment run the following commands. On Windows, replace `python` with `py` if required.

```sh
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python -m src.prepare --rgb data/rgb --frames 8 --export
```

When the official CSV is available, add `--official data/PROTOCOL-grandtest.csv` to the last command to compare all 1,679 labels and split assignments. Resolve any discrepancy against the official files before training. Omit `--export` to validate inputs without saving any arrays.

The default export writes about 1.88 GiB of float32 arrays under `data/prepared_8/`. Its `index.csv` records the sampled frame keys. Existing export directories are left intact. Each array has shape `[8, 3, 112, 112]` with RGB values in [0, 1]. The test suite checks the data loader, model, threshold selection, error counts and reporting without using restricted data.

## Train and validate

After verifying the official protocol and the approved local crops, run from the project root.

```sh
python -m src.train
```

The defaults use eight frames per recording, four recordings per batch, Adam at 0.001, a 50-epoch cap, patience 10 and seed 425. The default folder is `data/prepared_8`. Use the same `--data` directory for training and evaluation if you change the sample count. CPU and CUDA are supported. The implementation uses PyTorch and was exercised with CPU PyTorch 2.8.0.

| Layer | Output per crop | Trainable parameters |
|---|---|---:|
| RGB input | 3 × 112 × 112 | 0 |
| Conv 3 × 3, ReLU, 2 × 2 max pooling | 16 × 56 × 56 | 448 |
| Conv 3 × 3, ReLU, 2 × 2 max pooling | 32 × 28 × 28 | 4,640 |
| Conv 3 × 3, ReLU, 2 × 2 max pooling | 64 × 14 × 14 | 18,496 |
| Flatten, linear layer | 1 logit | 12,545 |
| **Total** | **1 live score after sigmoid** | **36,129** |

Each convolution has stride 1, padding 1 and a bias. The loss is binary cross-entropy with logits, averaged over training frames. The model receives only pixels. Training targets are 1 for live and 0 for attack. At inference, take the average of the sigmoid probabilities for each recording. Accept when that mean is at least the threshold.

After each epoch the code minimizes validation ACER on 1,001 thresholds from 0 through 1 in increments of 0.001. Ties go to the cutoff closest to 0.5, then the lower cutoff. An equal ACER in a later epoch keeps the earlier weights. The checkpoint `checkpoints/frozen.pt` stores the selected weights, threshold, settings and index checksum. The history in `results/training.csv` records validation errors and training loss. Training never loads the test pixel arrays.

## Score the held-out test split once

First verify the training history and selected epoch. Keep the private checkpoint and prediction files together. Run this command only when the primary experiment is fixed.

```sh
python -m src.evaluate
```

The evaluator validates the prepared index, uses the frozen model and saves one score per test recording. It creates a local marker before inference and refuses a second scoring pass. If scoring is interrupted, preserve the marker and review the failure with the team. An existing result or prediction cache also blocks repeated scoring.

- `results/metrics.json` holds aggregate counts and rates. BPCER is the live rejection fraction. APCER is the fraction of all attacks accepted. ACER is their mean. The 3D subset, its complement and each attack family are reported separately. The 3D rejection rate is one minus 3D APCER.
- `results/error_curve.png` plots BPCER against APCER and marks the frozen cutoff. It is descriptive only.
- `private/test_predictions.json` contains per-recording predictions. Keep it local.
- `private/review.csv` selects four rejected live recordings and four accepted 3D masks when available. When too few errors exist, the closest correct decisions fill the remaining slots and carry the label `nearest_correct`. Check the recordings and the agreement before choosing frames for the private course report.

## Reprint the test table

```sh
python -m src.table
```

This command reads only `results/metrics.json`. To regenerate the graph and review list from the saved scores, run `python -m src.evaluate --render-only`. Neither command scores images or changes the operating threshold.

**Project review** — The code follows the three procedures in the CSE425 assignment. Before using it in coursework, check the instructor's authorship rules, review each implementation choice and record actual contributions. Keep personal data, credentials, restricted examples and weights outside the public repository.
