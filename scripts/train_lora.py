"""Train/evaluate a LoRA classifier. Stages (any can be resumed after a disconnect by re-running the same command):

  # stage 1: external pool only (once; prompts disjoint from train after de-dup)
  python scripts/train_lora.py --name q4b_pool --data pool --model Qwen/Qwen3-4B --pool_n 60000
  # stage 2: per fold, init from stage 1, train.csv x repeat + fresh pool rows; validates on that fold
  python scripts/train_lora.py --name q4b_f0 --data train --fold 0 --init q4b_pool --repeat 5 --mix_pool 20000
  # final model (all non-holdout prompts); validates on the locked holdout
  python scripts/train_lora.py --name q4b_final --data train --init q4b_pool --repeat 5 --mix_pool 20000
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
ap.add_argument("--mix_pool", type=int, default=0, help="fresh pool rows mixed into stage 2")
ap.add_argument("--pool_n", type=int, default=0, help="cap pool rows for stage 1 (0 = all)")
ap.add_argument("--match_cap", type=float, default=5.0)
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


def pool_rows(n):
    pool = pd.read_parquet(proc / "pool.parquet")
    pool["w"] = np.minimum(pool["match_weight"], a.match_cap) if "match_weight" in pool else 1.0
    return pool.sample(min(n, len(pool)), random_state=cfg.seed) if n else pool


if a.data == "pool":
    tr = pool_rows(a.pool_n)
else:
    base = df[cv.train_mask(df, splits, fold)]
    tr = pd.concat([base.assign(w=1.0)] * a.repeat + ([pool_rows(a.mix_pool)] if a.mix_pool else []), ignore_index=True)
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

split = "holdout" if fold is None else fold
va = df[cv.val_mask(df, splits, split)]
logits = lora.predict(model, lora.encode(tok, va.text, cfg), pad)
runs.save_pred(a.name, split, va.id, logits)             # logits; temperature is fitted in blend
pred = logits.argmax(1)
res = {"ba": metrics.bal_acc(va.y, pred), "split": str(split), **{f"boot_{k}": v for k, v in
       metrics.bootstrap(va.y, pred, va.prompt_id, n=200).items()},
       "min_class": float(np.nanmin(metrics.per_class_recall(va.y, pred)))}
runs.log(a.name, {**vars(a), **dataclasses.asdict(cfg)}, res)
