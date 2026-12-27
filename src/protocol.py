"""Build a presentation-level WMCA Grandtest manifest from pinned, public metadata."""
import argparse
import csv
import hashlib
import itertools
import json
import re
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import urlopen

COMMIT = "a80d13caf691aed753a7acd4ebf3258fc83d302c"
BASE = f"https://raw.githubusercontent.com/liuajian/CASIA-FAS-Dataset/{COMMIT}/IDIAP_WMCA/"
GRAND = "WMCA_Grandtest.txt"
SPLITS = {"train": "train", "dev": "validation", "eval": "test"}
# Idiap WMCA Tables 1.3 and 1.4. Each attack family has a unique total.
TOTALS = {"fake_head": 122, "flexible_mask": 379, "glasses": 75,
          "paper_mask": 71, "print": 200, "replay": 348, "rigid_mask": 137}
EXPECTED = {"train": (124, 441), "validation": (108, 449), "test": (115, 442)}
MASKS = {"rigid_mask", "flexible_mask"}
HASHES = json.loads(Path(__file__).with_name("protocol_hashes.json").read_text())
TOKEN = re.compile(r"(\d{3})_\d{2}_(\d{3})_(\d)_(\d{2,3})")

def require(condition, reason):
    if not condition:
        raise ValueError(reason)

def download(root, name):
    path = root / name
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        with urlopen(BASE + name, timeout=60) as response:
            data = response.read(1_000_000)
        require(hashlib.sha256(data).hexdigest() == HASHES[name],
                f"Unexpected download for {name}. No file written.")
        path.write_bytes(data)
    require(hashlib.sha256(path.read_bytes()).hexdigest() == HASHES[name],
            f"Checksum mismatch in {path}. Move the altered copy and rerun.")

def fetch(root):
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(lambda name: download(root, name), HASHES))

def attack_mapping(root, live):
    categories = {}
    for number in range(1, 8):
        path = root / f"protocol/p2@{number}_video_test.txt"
        labels = {}
        for line in path.read_text(encoding="utf-8").splitlines():
            name, flag = line.split()
            key = name.rsplit("/", 1)[-1]
            require(key not in labels and flag in {"0", "1"}, f"Bad protocol row in {path}")
            labels[key] = flag
        # In this auxiliary index 0 means live. Never use its split assignments.
        require({k for k, v in labels.items() if v == "0"} == live, "Live lists disagree")
        attacks = {k for k, v in labels.items() if v == "1"}
        match = [key for key, size in TOTALS.items() if size == len(attacks)]
        require(len(match) == 1 and match[0] not in categories.values(), "Unknown attack family")
        require(not attacks.intersection(categories), "Ambiguous attack family")
        categories.update(dict.fromkeys(attacks, match[0]))
    return categories

def audit(rows):
    ids = set()
    clients = {s: set() for s in EXPECTED}
    presenters = {s: set() for s in EXPECTED}
    counts = {s: Counter() for s in EXPECTED}
    for row in rows:
        key, who, split, kind = (row[x] for x in ("recording", "client_id", "split", "kind"))
        require(key not in ids, f"Duplicate recording {key}")
        ids.add(key)
        require(split in clients, f"Invalid partition {split}")
        require(kind in TOTALS or kind == "live", f"Invalid family {kind}")
        require(int(row["y"]) == int(kind == "live"), f"Label mismatch for {key}")
        require(int(row["is_3d_mask"]) == int(kind in MASKS), f"Mask mismatch for {key}")
        clients[split].add(who)
        if row["presenter_id"] != "000":
            presenters[split].add(row["presenter_id"])
        counts[split][kind] += 1
    overlaps = {}
    for a, b in itertools.combinations(EXPECTED, 2):
        require(clients[a].isdisjoint(clients[b]), f"Client overlap between {a} and {b}")
        overlaps[f"{a}_{b}"] = len(presenters[a] & presenters[b])
    table = []
    for s, counter in counts.items():
        live = counter["live"]
        attacks = sum(counter.values()) - live
        masks = sum(counter[k] for k in MASKS)
        require((live, attacks) == EXPECTED[s], f"Wrong Grandtest size for {s}")
        require(masks > 0, f"No masks in {s}")
        table.append(dict(split=s, live=live, attacks=attacks, total=live + attacks,
                          **{k: counter[k] for k in TOTALS}, masks_3d=masks,
                          clients=len(clients[s])))
    require(all(sum(t[k] for t in table) == v for k, v in TOTALS.items()),
            "Incorrect attack family totals")
    return table, overlaps

def build(root):
    with (root / GRAND).open(encoding="utf-8", newline="") as stream:
        meta = list(csv.DictReader(stream))
    live = {Path(r["filepath"]).name for r in meta if r["label"] == "bonafide"}
    types = attack_mapping(root, live)
    attacks = {Path(r["filepath"]).name for r in meta if r["label"] == "attack"}
    require(attacks == set(types) and not live.intersection(attacks), "Coverage mismatch")
    output = []
    for row in meta:
        path = row["filepath"]
        key = Path(path).name
        m = TOKEN.fullmatch(key)
        require(m is not None and int(m[1]) == int(row["client_id"]), f"Bad ID in {key}")
        real = row["label"] == "bonafide"
        require(row["label"] in {"bonafide", "attack"} and real == (m[3] == "0"),
                f"Invalid label for {key}")
        kind = "live" if real else types[key]
        output.append(dict(recording=key, path=path, split=SPLITS[row["group"]],
                           client_id=m[1], presenter_id=m[2], y=int(real),
                           kind=kind, is_3d_mask=int(kind in MASKS)))
    table, overlap = audit(output)
    return output, table, overlap

def write_table(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=Path("data/protocol"))
    args = parser.parse_args()
    fetch(args.cache)
    rows, table, overlap = build(args.cache)
    write_table(Path("data/manifest.csv"), rows)
    write_table(Path("results/protocol_counts.csv"), table)
    print("WMCA Grandtest metadata only. No face images or model scores.")
    print("split        live  attacks  total   3D masks  print  replay")
    for r in table:
        print("{split:11} {live:5} {attacks:8} {total:6} {masks_3d:10} {print:6} {replay:7}".format(**r))
    print("Client overlap: 0. Nonzero presenter overlaps:", overlap)
    print("Manifest saved in data/manifest.csv (local only).")

if __name__ == "__main__":
    main()
