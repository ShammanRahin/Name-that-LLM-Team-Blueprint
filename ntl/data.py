"""Loading, normalising and de-duplicating data. The host's text is one paragraph with no markdown,
so external text is flattened to match (switchable, so it can be ablated)."""
import re

import pandas as pd

from .config import K, L2I, LABELS

_MD = re.compile(r"\*\*|__")
_WS = re.compile(r"\s+")


def normalize(text: str, strip_md: bool = True) -> str:
    """Flatten to a single paragraph; optionally drop bold markers. Punctuation is left untouched."""
    if strip_md:
        text = _MD.sub("", text)
    return _WS.sub(" ", text).strip()


def load_train(path) -> pd.DataFrame:
    df = pd.read_csv(path)
    assert {"id", "prompt_id", "text", "model"} <= set(df.columns), df.columns.tolist()
    assert set(df.model) <= set(LABELS), set(df.model) - set(LABELS)
    df["y"] = df.model.map(L2I)
    return df


def inspect(path, n: int = 3) -> pd.DataFrame:
    """Print schema first: never guess external column names."""
    df = pd.read_csv(path)
    print(df.dtypes.to_string(), f"\nrows={len(df)}")
    print(df.head(n).T.to_string()[:2000])
    return df


def load_external(path, text_col="text", label_col="model", flatten=True, strip_md=True,
                  query: str | None = None) -> pd.DataFrame:
    """External rows -> columns id, text, model, y (+ any extra columns kept for filtering).
    `query` is a pandas query string, e.g. "model != 'kimi-k3' or gen_reasoning == 'high'"."""
    df = pd.read_csv(path)
    df = df.rename(columns={text_col: "text", label_col: "model"})
    if query:
        df = df.query(query)
    bad = set(df.model) - set(LABELS)
    if bad:
        print(f"dropping {df.model.isin(bad).sum()} rows with labels outside the 18: {sorted(bad)[:5]}")
        df = df[df.model.isin(LABELS)]
    if flatten:
        df["text"] = df.text.map(lambda t: normalize(str(t), strip_md))
    df = df.drop_duplicates(["text", "model"]).reset_index(drop=True)
    df["y"] = df.model.map(L2I)
    return df


def _shingles(text: str, n: int):
    w = text.lower().split()
    return {hash(tuple(w[i:i + n])) for i in range(max(len(w) - n + 1, 0))}


def drop_near_duplicates(ext: pd.DataFrame, ref_texts, n: int = 8, max_shared: float = 0.2) -> pd.DataFrame:
    """Drop external rows sharing >= max_shared of their n-word shingles with any reference text
    (e.g. train.csv), so pooled data cannot leak validation prompts' answers."""
    ref = set().union(*(_shingles(t, n) for t in ref_texts))
    keep = [len(s := _shingles(t, n)) == 0 or len(s & ref) / len(s) < max_shared for t in ext.text]
    print(f"near-duplicate filter: kept {sum(keep)}/{len(ext)}")
    return ext[keep].reset_index(drop=True)


def class_weights(y, cap: float = 5.0):
    """Inverse-frequency weights, mean 1, capped, for a class-balanced loss."""
    import numpy as np
    cnt = np.bincount(y, minlength=K).astype(float)
    w = cnt.sum() / (K * np.maximum(cnt, 1))
    return np.minimum(w, cap)
