"""Metric + noise tools. Balanced accuracy is invariant (in expectation) to class-mix shift; shift hurts through
priors baked into a model and through variance in rare classes, so we bootstrap rather than reweight."""
import numpy as np
import pandas as pd

from .config import CLUSTERS, K, L2I, LABELS


def per_class_recall(y, pred) -> np.ndarray:
    y, pred = np.asarray(y), np.asarray(pred)
    return np.array([(pred[y == k] == k).mean() if (y == k).any() else np.nan for k in range(K)])


def bal_acc(y, pred) -> float:
    return float(np.nanmean(per_class_recall(y, pred)))


def report(y, pred) -> pd.Series:
    """Per-class recall; a collapsed class costs up to 1/18 of the score."""
    return pd.Series(per_class_recall(y, pred), index=LABELS).round(3)


def confusion(y, pred) -> pd.DataFrame:
    m = np.zeros((K, K), int)
    np.add.at(m, (np.asarray(y), np.asarray(pred)), 1)
    return pd.DataFrame(m, index=LABELS, columns=LABELS)


def paired_sd(correct_a, correct_b, n_eval: int | None = None) -> float:
    """sd of the score gap between two submissions on the same rows ~ sqrt(f / n), f = share where exactly one is right.
    Use n_eval = public rows (~40% of test) to judge public-LB gaps."""
    a, b = np.asarray(correct_a, bool), np.asarray(correct_b, bool)
    return float(np.sqrt((a != b).mean() / (n_eval or len(a))))


def bootstrap(y, pred, groups, n: int = 500, keep=(0.3, 1.0), seed: int = 0) -> dict:
    """Resample prompts with replacement and keep a random fraction of each class: a stand-in for the
    different public/private class mixes. Returns mean/std/5th percentile of balanced accuracy."""
    rng = np.random.default_rng(seed)
    y, pred, groups = map(np.asarray, (y, pred, groups))
    gid = {g: np.flatnonzero(groups == g) for g in np.unique(groups)}
    keys = list(gid)
    out = []
    for _ in range(n):
        idx = np.concatenate([gid[g] for g in rng.choice(keys, len(keys))])
        frac = rng.uniform(*keep, K)
        idx = idx[rng.random(len(idx)) < frac[y[idx]]]
        out.append(bal_acc(y[idx], pred[idx]))
    return {"mean": float(np.mean(out)), "std": float(np.std(out)), "p05": float(np.percentile(out, 5))}


def subsample_layout(df, per_prompt: int, seed: int = 0) -> pd.DataFrame:
    """Keep `per_prompt` random rows per prompt: simulates sparse test layouts to stress test-time grouping."""
    return df.groupby("prompt_id", group_keys=False).apply(
        lambda g: g.sample(min(per_prompt, len(g)), random_state=seed))


def cluster_report(y, pred) -> pd.DataFrame:
    """Per sibling cluster: share of its true rows predicted inside the cluster (confusable) and exactly right."""
    y, pred = np.asarray(y), np.asarray(pred)
    rows = {}
    for name, labs in CLUSTERS.items():
        ids = [L2I[l] for l in labs]
        m = np.isin(y, ids)
        rows[name] = {"n": int(m.sum()), "recall": float((pred[m] == y[m]).mean()) if m.any() else np.nan,
                      "in_cluster": float(np.isin(pred[m], ids).mean()) if m.any() else np.nan}
    return pd.DataFrame(rows).T.round(3)


def layout_bal_acc(y, pred, groups, per_prompt: int = 2, n: int = 200, seed: int = 0) -> dict:
    """Balanced accuracy when only `per_prompt` random passages per prompt are kept (hidden test has 1-3 per prompt).
    For a per-row model this equals plain BA in expectation (only its variance rises); it matters for any
    transductive step, so every such step must be scored here."""
    rng = np.random.default_rng(seed)
    y, pred, groups = map(np.asarray, (y, pred, groups))
    gid = [np.flatnonzero(groups == g) for g in np.unique(groups)]
    out = [bal_acc(y[i], pred[i]) for i in (np.concatenate([rng.choice(g, min(per_prompt, len(g)), replace=False) for g in gid])
                                            for _ in range(n))]
    return {"mean": float(np.mean(out)), "std": float(np.std(out))}
