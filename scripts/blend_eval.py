"""Fit blend weights on OOF folds only, confirm on the locked holdout.   python scripts/blend_eval.py a b c
Members saved as logits are converted to probabilities here (their temperature is fitted by the blend)."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import sys

import numpy as np
import pandas as pd
from scipy.special import softmax

from ntl import blend, config, cv, metrics, runs

names = sys.argv[1:]
proc = config.path("data", "processed")
df = pd.read_parquet(proc / "train.parquet")
splits = cv.load(proc / "splits.json")
ho = df.prompt_id.isin(splits["holdout"]).to_numpy()
mem = []
for n in names:
    p = runs.load_oof(n, df)
    mem.append(np.where(np.isnan(p), np.nan, softmax(np.nan_to_num(p), 1)) if (p[~np.isnan(p)] < 0).any() or (p[~np.isnan(p)] > 1).any() else p)
ok = ~np.isnan(np.stack(mem)).any((0, 2))
fit, y = ok & ~ho, df.y.to_numpy()
temps, w = blend.fit_weights([m[fit] for m in mem], y[fit])
print("temps", np.round(temps, 2), "weights", np.round(w, 3))
for label, m in [("oof", fit), ("holdout", ok & ho)]:
    if m.any():
        pred = blend.apply([x[m] for x in mem], temps, w).argmax(1)
        print(label, "BA", round(metrics.bal_acc(y[m], pred), 4), metrics.bootstrap(y[m], pred, df.prompt_id[m], n=200))
        for n, x in zip(names, mem):
            print("   ", n, round(metrics.bal_acc(y[m], x[m].argmax(1)), 4))
