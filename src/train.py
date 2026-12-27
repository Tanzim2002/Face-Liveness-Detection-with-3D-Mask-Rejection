"""Train on binary labels and retain the best validation epoch and threshold."""
import argparse
from pathlib import Path

import torch
from torch import nn

from .metrics import select_threshold
from .model import LivenessCNN
from .protocol import require, write_table
from .recordings import checked_index, loader, score

FROZEN = Path("checkpoints/frozen.pt")
SCORES = Path("private/test_predictions.json")
RESULT = Path("results/metrics.json")


def fit(train, validation, device, epochs, patience, lr):
    model = LivenessCNN().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    loss_function = nn.BCEWithLogitsLoss()
    history, best = [], None
    for epoch in range(1, epochs + 1):
        model.train()
        loss_sum = 0.0
        for frames, labels in train:
            targets = labels.float().repeat_interleave(frames.size(1)).to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(frames.flatten(0, 1).to(device))
            loss = loss_function(logits, targets)
            require(torch.isfinite(loss).item(), "Nonfinite training loss")
            loss.backward()
            optimizer.step()
            loss_sum += loss.item() * len(labels)

        selection = select_threshold(*score(model, validation, device))
        record = dict(epoch=epoch, train_loss=loss_sum / len(train.dataset), **selection)
        history.append(record)
        print(f"Epoch {epoch:02} | loss {record['train_loss']:.5f} | "
              f"validation ACER {record['ACER']:.3%} | threshold {record['threshold']:.3f}",
              flush=True)
        if best is None or record["ACER"] < best["validation"]["ACER"] - 1e-12:
            best = {
                "state": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
                "validation": record, "parameters": model.parameter_count,
            }
        if epoch - best["validation"]["epoch"] >= patience:
            break
    return best, history


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/prepared_8"))
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=4, help="Recordings per batch")
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--seed", type=int, default=425)
    args = parser.parse_args()
    require(min(args.epochs, args.patience, args.batch_size, args.lr) > 0, "Invalid settings")
    require(not any(f.exists() for f in (FROZEN, SCORES, SCORES.with_suffix(".started"), RESULT)),
            "A frozen checkpoint or test result already exists. Refusing to overwrite this run.")
    rows, digest = checked_index(args.data)
    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    training = loader(args.data, rows, "train", args.batch_size)
    validation = loader(args.data, rows, "validation", args.batch_size)
    best, history = fit(training, validation, device, args.epochs, args.patience, args.lr)
    best["index_sha256"] = digest
    best["settings"] = dict(epochs=args.epochs, patience=args.patience, seed=args.seed,
                            lr=args.lr, batch_size=args.batch_size, stopped_epoch=len(history),
                            frames=len(rows[0]["frames"].split()), torch_version=str(torch.__version__),
                            device=device, optimizer="Adam", loss="BCEWithLogitsLoss")
    FROZEN.parent.mkdir(parents=True, exist_ok=True)
    write_table(Path("results/training.csv"), history)
    with FROZEN.open("xb") as stream:
        torch.save(best, stream)
    print(f"Frozen epoch {best['validation']['epoch']} saved to {FROZEN}. Test remains unscored.")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError) as exc:
        raise SystemExit(str(exc)) from exc
