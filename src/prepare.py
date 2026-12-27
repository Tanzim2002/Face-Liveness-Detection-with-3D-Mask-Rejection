"""Check local WMCA RGB files and export uniform samples of pre-aligned faces."""
import argparse
import csv
from pathlib import Path
import re
import shutil
import tempfile

import h5py
import numpy as np
from PIL import Image

from .protocol import build, fetch, require, write_table


def check_official(path, rows):
    """If Idiap supplies PROTOCOL-grandtest.csv, compare every split and label."""
    split = {"train": "train", "dev": "validation", "eval": "test",
             "validation": "validation", "test": "test"}
    truth = {r["recording"]: (r["split"], r["y"]) for r in rows}
    seen = {}
    with path.open(encoding="utf-8-sig", newline="") as f:
        for item in csv.DictReader(f):
            key = Path(item["filepath"].replace("\\", "/")).stem
            require(key not in seen, f"Duplicate in official protocol: {key}")
            label = {"bonafide": 1, "attack": 0}[item["label"].strip().lower()]
            seen[key] = split[item["group"].strip()], label
    require(seen == truth, "Official Grandtest differs from cached metadata. Review before training.")


def index_rgb(base, rows):
    expected = {r["recording"] for r in rows}
    paths = {}
    for path in base.rglob("*"):
        if path.suffix.lower() not in {".h5", ".hdf5"} or not path.is_file():
            continue
        key = path.stem
        if key not in expected:
            continue
        require(key not in paths, f"Duplicate {key}. Use only one RGB directory.")
        paths[key] = path
    missing = expected - paths.keys()
    require(not missing, f"Missing {len(missing)} of {len(expected)} recordings. "
            f"First missing IDs: {', '.join(sorted(missing)[:4])}. Check the RGB folder.")
    return paths


def frame_keys(h5):
    keys = {}
    for key in h5.keys():
        match = re.fullmatch(r"(?:frame[_-]?)?(\d+)", key, flags=re.I)
        if match:
            number = int(match[1])
            require(number not in keys, f"Duplicate frame number {number}")
            keys[number] = key
    require(keys, "Expected Frame_<n>/array RGB data")
    return [keys[i] for i in sorted(keys)]


def resize_rgb(array):
    image = np.asarray(array)
    require(image.ndim == 3, f"Expected RGB, found {image.shape}")
    if image.shape[0] == 3 and image.shape[2] != 3:
        image = image.transpose(1, 2, 0)
    require(image.shape[2] == 3 and image.shape[0] > 3 and image.shape[1] > 3,
            f"Expected a three-channel RGB face crop, found {image.shape}")
    if image.dtype != np.uint8:
        require(np.issubdtype(image.dtype, np.floating) and np.isfinite(image).all()
                and image.min() >= 0 and image.max() <= 1,
                "Expected uint8 RGB or a normalized floating-point array")
        image = np.rint(image * 255).astype(np.uint8)
    resized = Image.fromarray(image).resize((112, 112), Image.Resampling.BILINEAR)
    return np.asarray(resized, dtype=np.float32).transpose(2, 0, 1) / np.float32(255)


def read_faces(path, n):
    with h5py.File(path, "r") as h5:
        keys = frame_keys(h5)
        require(1 <= n <= len(keys), f"Requested {n} of {len(keys)} frames in {path.name}")
        indices = np.floor((np.arange(n) + 0.5) * len(keys) / n).astype(int)
        chosen = [keys[i] for i in indices]
        faces = []
        for key in chosen:
            node = h5[key]
            if isinstance(node, h5py.Group):
                node = node["array"]
            faces.append(resize_rgb(node[()]))
    return np.stack(faces), chosen


def prepare(rows, files, n, destination=None):
    """Only write a usable index after every selected recording passes."""
    index = []
    for i, row in enumerate(rows, 1):
        key = row["recording"]
        try:
            batch, keys = read_faces(files[key], n)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            raise ValueError(f"Invalid recording {key}: {exc}") from exc
        rel = Path(row["split"]) / f"{key}.npy"
        if destination:
            path = destination / rel
            path.parent.mkdir(parents=True, exist_ok=True)
            np.save(path, batch, allow_pickle=False)
        index.append({**row, "array": rel.as_posix(), "frames": " ".join(keys)})
        if i % 100 == 0:
            print(f"Checked {i}/{len(rows)} recordings", flush=True)
    if destination:
        write_table(destination / "index.csv", index)
    return index


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--rgb", required=True, type=Path, help="Extracted preprocessed RGB folder")
    p.add_argument("--official", type=Path, help="Optional Idiap Grandtest CSV with filepath,group,label")
    p.add_argument("--frames", type=int, default=8, help="Uniform frames per recording")
    p.add_argument("--export", action="store_true", help="Also save local normalized arrays")
    args = p.parse_args()
    require(args.frames > 0, "Choose at least one frame")
    cache = Path("data/protocol")
    fetch(cache)
    rows, _, _ = build(cache)
    if args.official:
        check_official(args.official, rows)
    files = index_rgb(args.rgb, rows)
    if args.export:
        out = Path("data") / f"prepared_{args.frames}"
        require(not out.exists(), f"{out} already exists. Move it aside if rebuilding.")
        size = len(rows) * args.frames * 112 * 112 * 3 * 4
        require(shutil.disk_usage("data").free > size * 1.05, "Insufficient space for arrays")
        with tempfile.TemporaryDirectory(dir="data") as tmp:
            temp = Path(tmp) / "prepared"
            prepare(rows, files, args.frames, temp)
            temp.rename(out)
        print(f"Saved {len(rows)} recordings to {out} with index.csv")
    else:
        prepare(rows, files, args.frames)
        print(f"Verified {len(rows)} recordings at {args.frames} sampled frames each. No arrays saved.")


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError, KeyError) as error:
        raise SystemExit(str(error)) from error
