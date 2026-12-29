"""Metrik, pemilihan threshold, dan selang kepercayaan."""
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

GRID = np.round(np.arange(0.05, 0.951, 0.01), 2)


def _cost_vector(y, prob, thr, c_fn=5, c_fp=1):
    y, pred = np.asarray(y), np.asarray(prob) >= thr
    return c_fn * ((y == 1) & ~pred) + c_fp * ((y == 0) & pred)


def expected_cost(y, prob, thr, c_fn=5, c_fp=1) -> float:
    """Biaya per 100 ulasan."""
    return float(_cost_vector(y, prob, thr, c_fn, c_fp).mean() * 100)


def best_threshold(y, prob, c_fn=5, c_fp=1) -> float:
    """Threshold berbiaya terendah. Bila seri, pilih yang terdekat ke 0,5."""
    costs = np.array([_cost_vector(y, prob, t, c_fn, c_fp).sum() for t in GRID])
    ties = GRID[costs == costs.min()]
    return float(ties[np.abs(ties - 0.5).argmin()])


def _group_sums(values, groups):
    codes = pd.factorize(np.asarray(groups))[0]
    return np.bincount(codes, weights=values), np.bincount(codes)


def bootstrap_ci(stat, groups, n=2000, seed=42):
    """Selang 95% untuk stat(index), dengan mengambil ulang grup (produk)."""
    codes = pd.factorize(np.asarray(groups))[0]
    members = [np.flatnonzero(codes == g) for g in range(codes.max() + 1)]
    rng = np.random.default_rng(seed)
    values = [stat(np.concatenate([members[g] for g in rng.integers(0, len(members), len(members))]))
              for _ in range(n)]
    return tuple(float(v) for v in np.percentile(values, [2.5, 97.5]))


def paired_bootstrap(y, prob_a, thr_a, prob_b, thr_b, groups, n=2000, seed=42, c_fn=5, c_fp=1):
    """Selisih biaya per 100 ulasan (b - a) dan selang 95%, mengambil ulang produk."""
    diff = _cost_vector(y, prob_b, thr_b, c_fn, c_fp) - _cost_vector(y, prob_a, thr_a, c_fn, c_fp)
    sums, counts = _group_sums(diff.astype(float), groups)
    pick = np.random.default_rng(seed).integers(0, len(sums), (n, len(sums)))
    boot = sums[pick].sum(1) / counts[pick].sum(1) * 100
    low, high = np.percentile(boot, [2.5, 97.5])
    return float(diff.mean() * 100), float(low), float(high)


def ece(y, prob, bins=10) -> float:
    """Expected Calibration Error dengan bin selebar sama."""
    y, prob = np.asarray(y, float), np.asarray(prob, float)
    idx = np.minimum((prob * bins).astype(int), bins - 1)
    return float(sum(abs(y[idx == b].mean() - prob[idx == b].mean()) * (idx == b).mean() for b in np.unique(idx)))


def wilson(k, n, z=1.96):
    p, d = k / n, 1 + z * z / n
    mid, half = (p + z * z / (2 * n)) / d, z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return float(max(mid - half, 0)), float(min(mid + half, 1))


def metrics(y, prob, thr) -> dict:
    y, pred = np.asarray(y), np.asarray(prob) >= thr
    tp, fp = int((pred & (y == 1)).sum()), int((pred & (y == 0)).sum())
    fn, tn = int((~pred & (y == 1)).sum()), int((~pred & (y == 0)).sum())
    return {
        "cost": expected_cost(y, prob, thr), "recall": tp / (tp + fn), "precision": tp / max(tp + fp, 1),
        "f1": 2 * tp / (2 * tp + fp + fn), "pr_auc": float(average_precision_score(y, prob)),
        "ece": ece(y, prob), "tp": tp, "fp": fp, "fn": fn, "tn": tn,
    }


def slice_table(df, prob, thr, by) -> pd.DataFrame:
    """Kesalahan per subkelompok dengan selang Wilson 95%."""
    rows = []
    for name, idx in df.groupby(by, observed=True).indices.items():
        y, pred = df["y"].to_numpy()[idx], np.asarray(prob)[idx] >= thr
        wrong, pos = int((pred != y).sum()), int((y == 1).sum())
        low, high = wilson(wrong, len(idx))
        rows.append({"slice": name, "n": len(idx), "n_keluhan": pos,
                     "recall": float(pred[y == 1].mean()) if pos else np.nan,
                     "precision": float(y[pred].mean()) if pred.any() else np.nan,
                     "error_rate": wrong / len(idx), "ci_low": low, "ci_high": high})
    return pd.DataFrame(rows)
