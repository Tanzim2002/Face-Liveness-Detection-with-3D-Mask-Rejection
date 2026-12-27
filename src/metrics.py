"""Errors and validation selection, with one observation per presentation."""
import numpy as np

from .protocol import MASKS, TOTALS, require


def error_rates(labels, scores, thresholds):
    """Return APCER and BPCER. A score exactly at the threshold is accepted."""
    y = np.asarray(labels)
    s = np.asarray(scores, dtype=float)
    t = np.asarray(thresholds, dtype=float)
    require(y.shape == s.shape and s.ndim == 1, "Need one score per presentation")
    require(set(y.tolist()) == {0, 1}, "Both live and attack labels are required")
    require(np.isfinite(s).all() and np.all((0 <= s) & (s <= 1)), "Invalid score")
    require(np.isfinite(t).all(), "Invalid threshold")
    live, attacks = np.sort(s[y == 1]), np.sort(s[y == 0])
    rejected = np.searchsorted(live, t, side="left")
    accepted = len(attacks) - np.searchsorted(attacks, t, side="left")
    return accepted / len(attacks), rejected / len(live)


def select_threshold(labels, scores):
    """Use only validation data. Resolve equal ACER by proximity to 0.5, then smaller t."""
    ticks = np.arange(1001)
    thresholds = ticks / 1000
    apcer, bpcer = error_rates(labels, scores, thresholds)
    acer = (apcer + bpcer) / 2
    tied = np.flatnonzero(np.isclose(acer, acer.min(), atol=1e-12, rtol=0))
    i = tied[np.argmin(abs(ticks[tied] - 500))]
    return dict(threshold=float(thresholds[i]), APCER=float(apcer[i]),
                BPCER=float(bpcer[i]), ACER=float(acer[i]))


def metrics(kinds, scores, threshold):
    require(0 <= threshold <= 1, "Bad frozen threshold")
    require(set(kinds) <= set(TOTALS) | {"live"}, "Unknown presentation family")
    kinds = np.asarray(kinds)
    live = kinds == "live"
    apcer, bpcer = error_rates(live.astype(int), scores, threshold)
    accepted = np.asarray(scores) >= threshold
    masks = np.isin(kinds, sorted(MASKS))
    require(masks.any(), "No 3D masks in this evaluation")

    def subset(mask):
        n, fa = int(mask.sum()), int((accepted & mask).sum())
        return {"n": n, "false_accepts": fa, "APCER": fa / n if n else None}

    masked = subset(masks)
    return {
        "threshold": float(threshold),
        "live": {"n": int(live.sum()), "false_rejects": int((live & ~accepted).sum())},
        "attacks": subset(~live), "non_3d_attacks": subset(~live & ~masks),
        "masks_3d": masked,
        "BPCER": float(bpcer), "APCER": float(apcer), "ACER": float((apcer + bpcer) / 2),
        "APCER_3D": masked["APCER"], "mask_rejection": 1 - masked["APCER"],
        "by_attack": {family: subset(kinds == family) for family in TOTALS},
    }
