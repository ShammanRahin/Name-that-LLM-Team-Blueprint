"""Frozen prompt-grouped splits. Test prompts are unseen, so every split is by prompt_id.
`holdout` is a locked confirmation set: never tune on it."""
import json

import numpy as np


def make_splits(df, k: int = 5, n_holdout: int = 30, seed: int = 0) -> dict:
    prompts = np.array(sorted(df.prompt_id.unique()))
    np.random.default_rng(seed).shuffle(prompts)
    rest = prompts[n_holdout:]
    return {"seed": seed, "holdout": prompts[:n_holdout].tolist(), "folds": [rest[i::k].tolist() for i in range(k)]}


def save(splits: dict, path):
    json.dump(splits, open(path, "w"))


def load(path) -> dict:
    return json.load(open(path))


def val_mask(df, splits: dict, fold):
    """fold: int index into folds, or 'holdout'."""
    ids = splits["holdout"] if fold == "holdout" else splits["folds"][fold]
    return df.prompt_id.isin(ids).to_numpy()


def train_mask(df, splits: dict, fold):
    """Rows usable for training when validating on `fold`: everything except that fold AND the locked holdout.
    fold=None -> all non-holdout rows (the final model; holdout stays untouched until confirmation)."""
    m = ~df.prompt_id.isin(splits["holdout"]).to_numpy()
    return m if fold is None else m & ~val_mask(df, splits, fold)


def assert_disjoint(df, splits: dict):
    groups = [set(splits["holdout"])] + [set(f) for f in splits["folds"]]
    assert sum(map(len, groups)) == len(set().union(*groups)), "prompt in two splits"
    assert set().union(*groups) == set(df.prompt_id), "splits do not cover all prompts"
