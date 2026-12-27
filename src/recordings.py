"""Read the prepared index. Only load pixels for the explicitly requested split."""
import csv
import hashlib
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from .protocol import EXPECTED, build, fetch, require


def checked_index(folder):
    index = folder / "index.csv"
    require(index.is_file(), f"Missing {index}. Run src.prepare with approved RGB data first.")
    cache = Path("data/protocol")
    fetch(cache)
    reference, _, _ = build(cache)
    with index.open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    require(len(rows) == len(reference), "Incomplete prepared index")
    by_id = {r["recording"]: r for r in rows}
    frame_counts = set()
    for expected in reference:
        key = expected["recording"]
        row = by_id.get(key)
        require(row and all(row[k] == str(v) for k, v in expected.items()),
                f"Metadata mismatch for {key}")
        require(row["array"] == f"{row['split']}/{key}.npy", f"Invalid array path for {key}")
        frames = row["frames"].split()
        require(frames and len(frames) == len(set(frames)), f"Bad frame list for {key}")
        frame_counts.add(len(frames))
    require(len(frame_counts) == 1, "Inconsistent frame counts")
    return rows, hashlib.sha256(index.read_bytes()).hexdigest()


class Recordings(Dataset):
    def __init__(self, folder, rows, split):
        require(split in EXPECTED, f"Unknown split {split}")
        self.folder = folder
        self.rows = [r for r in rows if r["split"] == split]
        require(self.rows, f"Empty split {split}")

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        row = self.rows[i]
        frames = np.load(self.folder / row["array"], allow_pickle=False)
        expected = (len(row["frames"].split()), 3, 112, 112)
        require(frames.shape == expected and frames.dtype == np.float32 and
                np.isfinite(frames).all() and frames.min() >= 0 and frames.max() <= 1,
                f"Invalid crops for {row['recording']}")
        return torch.from_numpy(frames), int(row["y"])


def loader(folder, rows, split, batch_size):
    dataset = Recordings(folder, rows, split)
    return DataLoader(dataset, batch_size=batch_size, shuffle=(split == "train"))


@torch.inference_mode()
def score(model, batches, device):
    """Apply sigmoid to each frame, then take the arithmetic mean within each video."""
    model.eval()
    labels, scores = [], []
    for frames, targets in batches:
        b, n = frames.shape[:2]
        logits = model(frames.flatten(0, 1).to(device))
        probs = logits.sigmoid().reshape(b, n)
        labels.extend(targets.tolist())
        scores.extend(probs.double().mean(1).cpu().tolist())
    return labels, scores
