"""Score the test split once, then draw and review from cached predictions."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from .metrics import error_rates, metrics
from .model import LivenessCNN
from .protocol import MASKS, require, write_table
from .recordings import checked_index, loader, score
from .table import print_table
from .train import FROZEN, RESULT, SCORES


def score_once(folder):
    require(not SCORES.exists() and not RESULT.exists(),
            "Test outputs already exist. Run python -m src.table or use --render-only.")
    require(FROZEN.is_file(), "Train and freeze the model before testing.")
    checkpoint = torch.load(FROZEN, map_location="cpu", weights_only=True)
    rows, digest = checked_index(folder)
    require(digest == checkpoint["index_sha256"], "Prepared index changed after training")
    selected = checkpoint["validation"]
    settings = checkpoint["settings"]
    model = LivenessCNN()
    model.load_state_dict(checkpoint["state"])
    device = settings["device"]
    test = loader(folder, rows, "test", settings["batch_size"])
    SCORES.parent.mkdir(parents=True, exist_ok=True)
    # Reserve the run before inference. An interrupted run requires explicit review.
    marker = SCORES.with_suffix(".started")
    with marker.open("x", encoding="utf-8") as f:
        f.write(hashlib.sha256(FROZEN.read_bytes()).hexdigest())
    labels, scores = score(model.to(device), test, device)
    require(labels == [int(r["y"]) for r in test.dataset.rows], "Test order mismatch")
    cache = dict(
        threshold=selected["threshold"], selected_epoch=selected["epoch"],
        parameters=checkpoint["parameters"], settings=settings, index_sha256=digest,
        weights_sha256=marker.read_text(encoding="utf-8"),
        predictions=[{"recording": r["recording"], "kind": r["kind"], "score": s}
                     for r, s in zip(test.dataset.rows, scores, strict=True)],
    )
    with SCORES.open("x", encoding="utf-8") as f:
        json.dump(cache, f, allow_nan=False)


def draw_curve(kinds, scores, result, path):
    from matplotlib.figure import Figure
    from matplotlib.ticker import PercentFormatter

    labels = [int(k == "live") for k in kinds]
    # Sweep only stored scores. Include the two endpoint decisions and the locked cutoff.
    thresholds = np.unique([0, *scores, result["threshold"], np.nextafter(1.0, 2.0)])
    x, y = error_rates(labels, scores, thresholds)
    fig = Figure(figsize=(6.5, 5), layout="constrained")
    ax = fig.subplots()
    ax.grid(color="#e1e7ed", linewidth=0.7)
    ax.plot(x, y, color="#176475", lw=2.1, label="Test error curve")
    ax.scatter([result["APCER"]], [result["BPCER"]], s=82, color="#c95118",
               edgecolors="white", linewidths=1.2, zorder=5,
               label=f"Frozen threshold {result['threshold']:.3f}")
    ax.set(xlim=(-0.025, 1.025), ylim=(-0.025, 1.025),
           xlabel="Attacks accepted (APCER)", ylabel="Live presentations rejected (BPCER)")
    ax.set_title("WMCA Grandtest · Presentation errors", loc="left", pad=14, weight="bold")
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.legend(frameon=False, loc="upper right")
    fig.savefig(path, dpi=180)


def review_candidates(predictions, threshold):
    """Pick errors first, then clearly flag nearest correct decisions if needed."""
    candidates = []
    for name, allowed in (("live", {"live"}), ("mask_3d", MASKS)):
        group = [p for p in predictions if p["kind"] in allowed]
        reverse = name == "mask_3d"
        ranked = sorted(group, key=lambda p: p["score"], reverse=reverse)
        for row in ranked[:4]:
            accepted = row["score"] >= threshold
            error = accepted if reverse else not accepted
            candidates.append(dict(group=name, **row, threshold=threshold,
                                   decision="accept" if accepted else "reject",
                                   status="error" if error else "nearest_correct"))
    return candidates


def render():
    require(SCORES.exists(), "No cached test predictions available.")
    cache = json.loads(SCORES.read_text(encoding="utf-8"))
    predictions = cache.pop("predictions")
    kinds = [p["kind"] for p in predictions]
    scores = [p["score"] for p in predictions]
    result = {**cache, **metrics(kinds, scores, cache["threshold"])}
    RESULT.parent.mkdir(parents=True, exist_ok=True)
    if RESULT.exists():
        require(json.loads(RESULT.read_text(encoding="utf-8")) == result,
                "Existing metrics disagree with cached predictions. Refusing to overwrite.")
    else:
        with RESULT.open("x", encoding="utf-8") as f:
            json.dump(result, f, indent=2, allow_nan=False)
            f.write("\n")
    write_table(SCORES.parent / "review.csv", review_candidates(predictions, result["threshold"]))
    draw_curve(kinds, scores, result, RESULT.parent / "error_curve.png")
    print_table(result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/prepared_8"))
    parser.add_argument("--render-only", action="store_true", help="Reuse local test scores")
    args = parser.parse_args()
    if not args.render_only:
        score_once(args.data)
    render()


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError) as exc:
        raise SystemExit(str(exc)) from exc
