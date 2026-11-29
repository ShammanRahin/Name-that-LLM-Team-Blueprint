"""Build processed train + frozen splits (+ optional external pool). Run with --inspect first on any new external file.

  python scripts/prepare_data.py --train data/raw/competition/train.csv
  python scripts/prepare_data.py --inspect data/raw/pool/<file>.csv
  python scripts/prepare_data.py --train ... --pool data/raw/pool/<file>.csv --text_col text --label_col model \
      --query "model != 'kimi-k3' or gen_reasoning == 'high'"
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import argparse

from ntl import config, cv, data

ap = argparse.ArgumentParser()
ap.add_argument("--train")
ap.add_argument("--inspect")
ap.add_argument("--pool")
ap.add_argument("--text_col", default="text")
ap.add_argument("--label_col", default="model")
ap.add_argument("--query")
ap.add_argument("--no_flatten", action="store_true")
ap.add_argument("--k", type=int, default=5)
ap.add_argument("--n_holdout", type=int, default=30)
a = ap.parse_args()

if a.inspect:
    data.inspect(a.inspect)
    raise SystemExit

train = data.load_train(a.train)
out = config.path("data", "processed", "x").parent
splits_path = out / "splits.json"
if splits_path.exists():                       # frozen: never regenerate once experiments exist
    splits = cv.load(splits_path)
else:
    splits = cv.make_splits(train, a.k, a.n_holdout)
    cv.save(splits, splits_path)
cv.assert_disjoint(train, splits)
train.to_parquet(out / "train.parquet")
print(f"train {len(train)} rows, {train.prompt_id.nunique()} prompts; splits at {splits_path}")

if a.pool:
    pool = data.load_external(a.pool, a.text_col, a.label_col, flatten=not a.no_flatten, query=a.query)
    pool = data.drop_near_duplicates(pool, train.text)
    pool.to_parquet(out / "pool.parquet")
    print(pool.model.value_counts().to_string())
