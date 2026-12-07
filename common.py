"""Shared loading, evaluation and plotting helpers for the project notebooks."""
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

DATA = Path(__file__).parent / "data"
LABELS = ["OTHER", "FIX", "STABLE"]
SPLITS = ["train", "val", "test"]
COLORS = {"STABLE": "#2a78d6", "FIX": "#eb6834", "OTHER": "#1baf7a"}
INK = {"primary": "#0b0b0b", "secondary": "#52514e", "muted": "#8a8984", "grid": "#e6e5e0"}


def load_commits(columns=None):
    """Load data/commits.parquet with label and split as ordered categoricals."""
    df = pd.read_parquet(DATA / "commits.parquet", columns=columns)
    if "label" in df:
        df["label"] = pd.Categorical(df["label"], LABELS, ordered=True)
    if "split" in df:
        df["split"] = pd.Categorical(df["split"], SPLITS, ordered=True)
    return df


def set_style():
    """Quiet matplotlib defaults: thin marks, recessive axes and grid."""
    plt.rcParams.update({
        "figure.figsize": (8, 4),
        "figure.dpi": 110,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": INK["muted"],
        "axes.labelcolor": INK["secondary"],
        "axes.titlecolor": INK["primary"],
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.color": INK["grid"],
        "grid.linewidth": 0.8,
        "xtick.color": INK["secondary"],
        "ytick.color": INK["secondary"],
        "lines.linewidth": 2,
        "legend.frameon": False,
        "legend.labelcolor": INK["secondary"],
    })


def evaluate(y, pred):
    """Macro-F1 plus per-class precision, recall and F1, as one row."""
    from sklearn.metrics import f1_score, precision_recall_fscore_support

    p, r, f, _ = precision_recall_fscore_support(y, pred, labels=LABELS, zero_division=0)
    row = {"macro_f1": f1_score(y, pred, labels=LABELS, average="macro", zero_division=0)}
    for i, label in enumerate(LABELS):
        row |= {f"{label}_P": p[i], f"{label}_R": r[i], f"{label}_F1": f[i]}
    return row


def precision_at_k(y, scores, ks):
    """Share of true STABLE among the k highest-scored rows, for each k."""
    import numpy as np

    hits = np.asarray(y)[np.argsort(-np.asarray(scores))] == "STABLE"
    return pd.Series({k: hits[:k].mean() for k in ks})


def plot_confusion(y, pred, title):
    """Row-normalized confusion matrix: each row shows where a true class's commits went."""
    from sklearn.metrics import confusion_matrix

    cm = confusion_matrix(y, pred, labels=LABELS)
    share = cm / cm.sum(axis=1, keepdims=True)
    fig, ax = plt.subplots(figsize=(4.6, 3.8))
    ax.imshow(share, cmap="Blues", vmin=0, vmax=1)
    for i in range(3):
        for j in range(3):
            ax.text(j, i, f"{share[i, j]:.0%}\n{cm[i, j]:,}", ha="center", va="center", fontsize=9,
                    color="white" if share[i, j] > 0.55 else INK["primary"])
    ax.set_xticks(range(3), LABELS)
    ax.set_yticks(range(3), LABELS)
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    ax.grid(False)
    ax.spines[:].set_visible(False)
    ax.set_title(title)
    plt.show()


def plot_precision_at_k(p_at_k, base_rate, styles):
    """Precision@k curve per model (columns of `p_at_k`) against the random-queue base rate."""
    fig, ax = plt.subplots()
    for name in p_at_k:
        ax.plot(p_at_k.index, p_at_k[name], marker="o", ms=4, label=name, **styles[name])
        ax.annotate(name, (p_at_k.index[-1], p_at_k[name].iloc[-1]), xytext=(6, 0), textcoords="offset points",
                    va="center", color=INK["secondary"], fontsize=9)
    ax.axhline(base_rate, color=COLORS["STABLE"], lw=1, ls=":")
    ax.text(p_at_k.index[-1], base_rate, f"base rate {base_rate:.1%} ", ha="right", va="bottom",
            color=INK["secondary"], fontsize=9)
    ax.set_xscale("log")
    ax.set_xticks(p_at_k.index, [f"{k:,}" for k in p_at_k.index])
    ax.minorticks_off()
    ax.set_ylim(0, 1)
    ax.yaxis.set_major_formatter("{x:.0%}")
    ax.set_xlabel("k (top-ranked commits, log scale)")
    ax.set_ylabel("share truly STABLE")
    ax.set_title("STABLE precision@k on test")
    ax.legend(loc="upper right")
    plt.show()


def load_preds(name):
    """Load data/preds_<name>.parquet with columns in LABELS order and label as a categorical."""
    df = pd.read_parquet(DATA / f"preds_{name}.parquet")
    df["label"] = pd.Categorical(df["label"], LABELS, ordered=True)
    return df[["sha", "split", "seen_before", "label", "pred"] + [f"p_{c}" for c in LABELS]]


def two_stage_predict(proba, t_fix, t_stable):
    """Fix if p_FIX + p_STABLE > t_fix, then STABLE if p_STABLE / (p_FIX + p_STABLE) > t_stable."""
    import numpy as np

    p = np.asarray(proba)
    fix = p[:, 1] + p[:, 2]
    share = p[:, 2] / np.maximum(fix, 1e-12)
    return np.where(fix <= t_fix, "OTHER", np.where(share > t_stable, "STABLE", "FIX"))


def tune_two_stage(y, proba, grid):
    """Val macro-F1 for every (t_fix, t_stable) pair in `grid` x `grid`, best first."""
    rows = [{"t_fix": a, "t_stable": b, "macro_f1": evaluate(y, two_stage_predict(proba, a, b))["macro_f1"]}
            for a in grid for b in grid]
    return pd.DataFrame(rows).sort_values("macro_f1", ascending=False, ignore_index=True)


def bootstrap_macro_f1(y, preds, n_boot=1000, seed=0):
    """Paired bootstrap of test macro-F1: one row per resample, one column per model in `preds`."""
    import numpy as np

    codes = {c: i for i, c in enumerate(LABELS)}
    y = pd.Series(y).map(codes).to_numpy()
    p = {name: pd.Series(v).map(codes).to_numpy() for name, v in preds.items()}
    rng = np.random.default_rng(seed)
    k = len(LABELS)
    rows = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(y), len(y))
        row = {}
        for name, v in p.items():
            cm = np.bincount(y[idx] * k + v[idx], minlength=k * k).reshape(k, k)
            tp = np.diag(cm)
            denom = cm.sum(0) + cm.sum(1)
            row[name] = np.mean(np.where(denom > 0, 2 * tp / np.maximum(denom, 1), 0))
        rows.append(row)
    return pd.DataFrame(rows)
