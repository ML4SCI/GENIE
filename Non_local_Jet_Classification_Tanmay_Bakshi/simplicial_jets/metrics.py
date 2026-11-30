"""Classification metrics (no sklearn dependency)."""
import numpy as np


def roc_auc(y, score):
    """Area under ROC = P(score_signal > score_background), ties count 1/2."""
    y = np.asarray(y).astype(bool)
    s = np.asarray(score, dtype=np.float64)
    n_pos, n_neg = y.sum(), (~y).sum()
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(s, kind="mergesort")
    ranks = np.empty(len(s))
    sorted_s = s[order]
    # average ranks for ties
    _, first, counts = np.unique(sorted_s, return_index=True, return_counts=True)
    avg = first + (counts - 1) / 2.0 + 1
    ranks[order] = np.repeat(avg, counts)
    return float((ranks[y].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def background_rejection(y, score, sig_eff=0.3):
    """1 / eps_B at the cut keeping `sig_eff` of signal (top-tagging standard)."""
    y = np.asarray(y).astype(bool)
    s = np.asarray(score)
    if y.sum() == 0 or (~y).sum() == 0:
        return float("nan")
    cut = np.quantile(s[y], 1 - sig_eff)
    eps_b = np.mean(s[~y] >= cut)
    return float("inf") if eps_b == 0 else float(1.0 / eps_b)


def accuracy(y, score, threshold=0.0):
    return float(np.mean((np.asarray(score) > threshold) == np.asarray(y).astype(bool)))


def summarize(y, logits):
    return dict(acc=accuracy(y, logits), auc=roc_auc(y, logits),
                rej30=background_rejection(y, logits, 0.3))
