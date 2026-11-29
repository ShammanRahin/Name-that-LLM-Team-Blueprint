"""Run storage: per-fold probabilities + an append-only experiment log. Everything lives under the artifact root
(Drive on Colab) so a disconnect never loses results."""
import json
import time

import numpy as np
import pandas as pd

from . import config
from .metrics import bal_acc, per_class_recall

SPLITS = ["holdout"]


def run_dir(name: str):
    return config.path("runs", name, "x").parent


def save_pred(name: str, split, ids, probs):
    np.savez_compressed(run_dir(name) / f"pred_{split}.npz", ids=np.asarray(ids), probs=np.asarray(probs, np.float32))


def load_oof(name: str, df: pd.DataFrame) -> np.ndarray:
    """(len(df), 18) matrix aligned to df; NaN rows were not predicted by this run."""
    out = np.full((len(df), config.K), np.nan, np.float32)
    pos = {i: n for n, i in enumerate(df.id)}
    for f in sorted(run_dir(name).glob("pred_*.npz")):
        z = np.load(f, allow_pickle=True)
        out[[pos[i] for i in z["ids"]]] = z["probs"]
    return out


def score(df, probs, mask=None) -> dict:
    m = ~np.isnan(probs).any(1) if mask is None else mask & ~np.isnan(probs).any(1)
    pred = probs[m].argmax(1)
    pc = per_class_recall(df.y.to_numpy()[m], pred)
    return {"ba": float(np.nanmean(pc)), "min_class": float(np.nanmin(pc)), "n": int(m.sum())}


def log(name: str, cfg: dict, metrics: dict):
    rec = {"t": time.strftime("%Y-%m-%d %H:%M:%S"), "name": name, "cfg": cfg, "metrics": metrics}
    with open(config.path("logs", "experiments.jsonl"), "a") as f:
        f.write(json.dumps(rec, default=str) + "\n")
    print(json.dumps(rec, default=str))


def history() -> pd.DataFrame:
    p = config.path("logs", "experiments.jsonl")
    if not p.exists():
        return pd.DataFrame()
    rows = [json.loads(l) for l in open(p)]
    return pd.DataFrame([{"t": r["t"], "name": r["name"], **r["metrics"]} for r in rows])
