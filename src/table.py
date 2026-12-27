"""Print the stored primary test table without loading data or a model."""
import json
from pathlib import Path


def print_table(result):
    print(f"Frozen threshold {result['threshold']:.3f} | "
          f"selected epoch {result['selected_epoch']} | stopped epoch {result['settings']['stopped_epoch']}")
    print(f"{'Group':20} {'Count':>6} {'Errors':>7} {'Rate':>9}")
    print("-" * 45)
    live = result["live"]
    print(f"{'Live (BPCER)':20} {live['n']:6} {live['false_rejects']:7} {result['BPCER']:9.2%}")
    groups = {"All attacks (APCER)": result["attacks"], "3D masks": result["masks_3d"],
              "Other attacks": result["non_3d_attacks"], **result["by_attack"]}
    for name, group in groups.items():
        rate = "n/a" if not group["n"] else f"{group['APCER']:.2%}"
        print(f"{name:20} {group['n']:6} {group['false_accepts']:7} {rate:>9}")
    print(f"ACER {result['ACER']:.2%} | 3D mask rejection {result['mask_rejection']:.2%}")


if __name__ == "__main__":
    path = Path("results/metrics.json")
    if not path.is_file():
        raise SystemExit("No test results yet. This command only reads results/metrics.json.")
    print_table(json.loads(path.read_text(encoding="utf-8")))
