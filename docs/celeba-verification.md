# CelebA-Spoof dataset verification

**31 December 2026 · CSE 425 · Face Liveness Detection with 3D-Mask Rejection**

All 8,400 prepared images matched their index entries. The three splits shared no folder IDs, and the index contained no exact duplicate hashes for source files, decoded images or resized crops. The checks cover the custom image subset before training. The separate [WMCA protocol](data.md) counts recordings.

## Split counts

Each row in the private index represents one original still image. The counts below come from grouping the index by split and attack type, then comparing the totals with the preparation summary.

| Split | Live | Print | Replay | 3D mask | All images | Distinct folder IDs |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Train | 3,000 | 1,000 | 1,000 | 1,000 | 6,000 | 4,485 |
| Validation | 600 | 200 | 200 | 200 | 1,200 | 863 |
| Test | 600 | 200 | 200 | 200 | 1,200 | 784 |
| **Total** | **4,200** | **1,400** | **1,400** | **1,400** | **8,400** | **6,132** |

Each split contains equal numbers of live and attack images. The network uses target 1 for live and 0 for attacks. In the [CelebA-Spoof annotations](https://github.com/ZhangYuanhan-AI/CelebA-Spoof#annotation-detail), type 0 means live. The course subset groups types 1–3 as print, 7–9 as replay and 10 as 3D mask. It excludes paper-cut types 4–6.

## Split and duplicate checks

The preparation log recorded three folder IDs in both source lists. The script removed those IDs from the development pool before splitting it into training and validation. It reserved the source test pool for test images only. With seed 425, it set aside about 15% of eligible training folder IDs for validation within each group defined by the availability of 3D masks.

| Check | Observed result |
| --- | --- |
| Folder ID intersections | Train ∩ validation = 0, train ∩ test = 0, validation ∩ test = 0 |
| Repeated SHA-256 values in the selected index | Source files = 0, full RGB images = 0, resized crops = 0 |
| Candidates skipped during sampling | Train skipped one duplicate and one image with invalid dimensions. Validation skipped one duplicate. Test skipped none. |
| Index and array integrity | The index and all three array files matched the SHA-256 values in the preparation summary. |
| Crop order and content | All 8,400 row positions and recomputed crop hashes matched the index. |

## Image format

The script mapped the supplied face boxes from a 224 × 224 reference grid to each source image. It clipped each box to the frame, selected a square crop with a target side of 1.2 times the longer box dimension and resized it using bilinear interpolation. The stored crops contain no random augmentation.

| Split | Array shape (images, channels, height, width) | Data type | Observed pixel range |
| --- | --- | --- | --- |
| Train | (6000, 3, 112, 112) | uint8 | 0–255 |
| Validation | (1200, 3, 112, 112) | uint8 | 0–255 |
| Test | (1200, 3, 112, 112) | uint8 | 0–255 |

## Interpretation

The 200 test images labeled 3D mask came from 100 folder IDs. These counts do not establish how many physical masks were used. Exact hashes cannot detect every near-duplicate or related shot. The check compared source and full RGB hashes recorded in the index and recomputed hashes for the saved crops. It did not assess model accuracy or visually inspect every crop.

<details>
<summary>Repeat the checks locally with Python 3.12 and NumPy</summary>

Save the code below as `verify_subset.py` outside the data folder. Run `python verify_subset.py "path/to/prepared"` in the project environment. The script reads the saved arrays, index and summary. It prints only aggregate results and runs no model. Keep the data and per-image records on the research PC.

```python
import csv
import hashlib
import json
import sys
from collections import Counter
from itertools import combinations
from pathlib import Path

import numpy as np

root = Path(sys.argv[1])
summary = json.loads((root / "summary.json").read_text(encoding="utf-8"))
expected = {"train": 1000, "validation": 200, "test": 200}


def check(ok, description):
    if not ok:
        raise SystemExit("FAIL | " + description)


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


index = root / "index.csv"
check(digest(index) == summary["index_sha256"], "Index checksum")
with index.open(encoding="utf-8", newline="") as stream:
    rows = list(csv.DictReader(stream))
check(len(rows) == 8400, "Index length")

for field in ("source_sha256", "rgb_sha256", "crop_sha256"):
    hashes = [row[field] for row in rows]
    check(all(hashes) and len(set(hashes)) == len(rows), field)

ids = {}
for split, n in expected.items():
    part = [row for row in rows if row["split"] == split]
    meta = summary["splits"][split]
    counts = Counter(row["kind"] for row in part)
    target = {"live": 3*n, "print": n, "replay": n, "mask_3d": n}
    check(counts == target == meta["counts"], split + " class counts")
    check(len(part) == meta["total"] == 6*n, split + " total")
    ids[split] = {row["folder_id"] for row in part}
    check("" not in ids[split] and len(ids[split]) == meta["folder_ids"],
          split + " folder count")

    path = root / (split + ".npy")
    check(digest(path) == meta["sha256"], split + " array checksum")
    x = np.load(path, mmap_mode="r", allow_pickle=False)
    check(x.shape == (6*n, 3, 112, 112) and x.dtype == np.uint8,
          split + " image format")
    for i, row in enumerate(part):
        check(int(row["row"]) == i, split + " row order")
        check(hashlib.sha256(x[i].tobytes()).hexdigest() == row["crop_sha256"],
              split + " crop content")
    print(split, dict(counts), "IDs", len(ids[split]), "range", x.min(), x.max())

for a, b in combinations(ids, 2):
    check(ids[a].isdisjoint(ids[b]), a + " / " + b + " folder overlap")
print("PASS | 8400 crops | zero shared folder IDs | zero exact duplicate hashes")
```

</details>
