"""CPU baselines over every fold + the locked holdout (fold runs score the fold only; holdout is scored by a model
trained on all non-holdout prompts).
  python scripts/run_baseline.py --name tfidf                                  # train-only floor (0.325 OOF)
  python scripts/run_baseline.py --name ngram6k --model ngram --pool_per_class 6000   # external + train, the real CPU member
`--pool_per_class N` takes N rows per class from the FRONT of pool.parquet (same rows stage-1 LoRA would use)."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import argparse

import numpy as np
import pandas as pd

from ntl import baseline, config, cv, metrics, ngram, runs

ap = argparse.ArgumentParser()
ap.add_argument("--name", default="tfidf")
ap.add_argument("--pool_per_class", type=int, default=0)
ap.add_argument("--model", choices=["tfidf", "ngram"], default="tfidf")
ap.add_argument("--w_train", type=float, default=10.0)
ap.add_argument("--alpha", type=float, default=1e-6)
a = ap.parse_args()
if a.model == "ngram" and not a.pool_per_class:
    ap.error("--model ngram needs --pool_per_class")

proc = config.path("data", "processed")
df = pd.read_parquet(proc / "train.parquet")
splits = cv.load(proc / "splits.json")
pool = pd.read_parquet(proc / "pool.parquet") if a.pool_per_class else None
if pool is not None:
    pool = pool.groupby("y", sort=False).head(a.pool_per_class)

for fold in [*range(len(splits["folds"])), "holdout"]:
    tr = df[cv.train_mask(df, splits, None if fold == "holdout" else fold)]
    va = df[cv.val_mask(df, splits, fold)]
    xt, yt = tr.text, tr.y.to_numpy()
    if a.model == "ngram":
        p = ngram.fit_predict(pool.text, pool.y, xt, yt, va.text, a.w_train, a.alpha)
    else:
        if pool is not None:
            xt, yt = pd.concat([xt, pool.text]), np.r_[yt, pool.y.to_numpy()]
        p = baseline.fit_predict(xt, yt, va.text)
    runs.save_pred(a.name, fold, va.id, p)
    print(fold, round(metrics.bal_acc(va.y, p.argmax(1)), 4))

oof = runs.load_oof(a.name, df)
res = {"oof": runs.score(df, oof, ~df.prompt_id.isin(splits["holdout"]).to_numpy()),
       "holdout": runs.score(df, oof, df.prompt_id.isin(splits["holdout"]).to_numpy())}
runs.log(a.name, vars(a), res)
