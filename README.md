# Face liveness detection with 3D-mask rejection

BRAC University · CSE425 Neural Networks

This project studies whether a face presentation is live. A single CNN will give each crop a live score. The evaluation will use one threshold selected on validation data and frozen before test scoring.

**Current milestone** — The WMCA Grandtest metadata audit is complete. The official RGB files require permission from Idiap. This repository contains data preparation tools and aggregate protocol counts. There are no model results yet.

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

The default export writes about 1.88 GiB of float32 arrays under `data/prepared_8/`. Its `index.csv` records the sampled frame keys. Existing export directories are left intact. Each array has shape `[8, 3, 112, 112]` with RGB values in [0, 1]. The ten automated tests use public metadata and artificial arrays with solid color channels. They do not exercise the restricted release.

## Evaluation plan

Use only the crop and binary label (`1` live, `0` attack) in training. Keep all frames from a recording together. Compute one score per recording by averaging its frame scores. Tune on validation ACER and freeze the model and threshold before scoring test once. Report BPCER, pooled APCER, ACER, 3D-mask APCER and rejection, with separate print and replay rows. Use stored scores for the descriptive error curve.

No test scores, identity documents, student IDs, dataset images or trained weights are included.
