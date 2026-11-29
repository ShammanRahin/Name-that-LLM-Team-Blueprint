"""Train/evaluate a LoRA classifier. Stages (any can be resumed after a disconnect by re-running the same command):

  # stage 1: external pool only, N rows per class from the FRONT of each label (Harvest first); scores the holdout
  python scripts/train_lora.py --name q17_s1 --data pool --model Qwen/Qwen3-1.7B --pool_per_class 600
  # stage 2: per fold, init from stage 1, train.csv x repeat + M fresh rows per class from the BACK (never in stage 1);
  # lower lr; scores the fold AND the 30-prompt holdout (both are unseen prompts)
  python scripts/train_lora.py --name q17_f0 --data train --fold 0 --init q17_s1 --repeat 5 --mix_per_class 150 --lr 3e-5
  # final model (all non-holdout prompts); scores the locked holdout
  python scripts/train_lora.py --name q17_final --data train --init q17_s1 --repeat 5 --mix_per_class 150 --lr 3e-5
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import argparse
import dataclasses

import numpy as np
import pandas as pd

from ntl import config, cv, data, lora, metrics, runs

ap = argparse.ArgumentParser()
ap.add_argument("--name", required=True)
ap.add_argument("--data", choices=["pool", "train"], required=True)
ap.add_argument("--fold", default=None, help="int fold index; omit for the final model")
ap.add_argument("--init", help="run name whose final.pt initialises this run")
ap.add_argument("--repeat", type=int, default=5, help="train.csv repeats (data=train)")
ap.add_argument("--pool_per_class", type=int, default=600, help="stage 1: rows per class (front of each label)")
ap.add_argument("--mix_per_class", type=int, default=0, help="stage 2: fresh rows per class (back of each label)")
for f in dataclasses.fields(lora.Cfg):
    if f.name in ("layers",):
        ap.add_argument("--layers", type=int, nargs="+", default=list(f.default))
    elif f.type is bool:
        ap.add_argument(f"--{f.name}", type=lambda s: s.lower() in "1 true yes", default=f.default)
    else:
        ap.add_argument(f"--{f.name}", type=f.type, default=f.default)
a = ap.parse_args()
cfg = lora.Cfg(**{f.name: getattr(a, f.name) for f in dataclasses.fields(lora.Cfg)})
cfg.layers = tuple(cfg.layers)

proc = config.path("data", "processed")
df = pd.read_parquet(proc / "train.parquet")
splits = cv.load(proc / "splits.json")
fold = None if a.fold is None else int(a.fold)
rng = np.random.default_rng(cfg.seed)


def pool_rows(n, back=False):
    """n rows per class, class-balanced. Front = Harvest first (stage 1); back = fresh rows disjoint from stage 1.
    match_weight is NOT used: its meaning is unverified and raking gave no measurable gain."""
    g = pd.read_parquet(proc / "pool.parquet").groupby("y", sort=False)
    return (g.tail(n) if back else g.head(n)).assign(w=1.0)


if a.data == "pool":
    tr = pool_rows(a.pool_per_class)
else:
    base = df[cv.train_mask(df, splits, fold)]
    fresh = pool_rows(a.mix_per_class, back=True) if a.mix_per_class else None
    if fresh is not None and a.init:                      # stage-1 rows must not reappear in stage 2
        fresh = fresh[~fresh.id.isin(pool_rows(a.pool_per_class).id)]
    tr = pd.concat([base.assign(w=1.0)] * a.repeat + ([fresh] if fresh is not None else []), ignore_index=True)
print(f"training rows {len(tr)}; per-class min/max {np.bincount(tr.y, minlength=config.K).min()}/"
      f"{np.bincount(tr.y, minlength=config.K).max()}")
cw = data.class_weights(tr.y.to_numpy())                 # class-balanced loss, mean 1, capped
sw = cw[tr.y.to_numpy()] * tr.w.to_numpy()

from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained(cfg.model)
pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
ids = lora.encode(tok, tr.text, cfg)

run = runs.run_dir(a.name)
model = lora.build(cfg)
if a.init:
    lora.load_trainable(model, runs.run_dir(a.init) / "final.pt")
lora.train(model, cfg, ids, tr.y.to_numpy(), sw, pad, str(run / "ckpt"))
lora.save_trainable(model, run / "final.pt")

splits_eval = ["holdout"] if fold is None else [fold, "holdout"]   # fold runs also score the unseen holdout prompts
parts = []
for sp in splits_eval:
    va = df[cv.val_mask(df, splits, sp)]
    logits = lora.predict(model, lora.encode(tok, va.text, cfg), pad)
    runs.save_pred(a.name, sp, va.id, logits)             # logits; temperature is fitted in blend
    parts.append((va, logits))
va, logits = pd.concat([p[0] for p in parts]), np.concatenate([p[1] for p in parts])
pred = logits.argmax(1)
pc = metrics.per_class_recall(va.y, pred)
res = {"ba": metrics.bal_acc(va.y, pred), "split": "+".join(map(str, splits_eval)), "n": len(va),
       **{f"boot_{k}": v for k, v in metrics.bootstrap(va.y, pred, va.prompt_id, n=200).items()},
       "min_class": float(np.nanmin(pc)), "recall": dict(zip(config.LABELS, np.round(pc, 3).tolist())),
       "clusters": metrics.cluster_report(va.y, pred).to_dict("index")}
runs.log(a.name, {**vars(a), **dataclasses.asdict(cfg)}, res)
print(metrics.report(va.y, pred).to_string()); print(metrics.cluster_report(va.y, pred).to_string())
