import numpy as np
import pandas as pd
import pytest

from ntl import baseline, blend, cv, data, metrics
from ntl.config import K, LABELS


def synth(n_prompts=60, per=K, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for p in range(n_prompts):
        for k, m in enumerate(LABELS[:per]):
            rows.append({"id": f"{p}_{k}", "prompt_id": p, "model": m, "y": k,
                         "text": f"topic {p} " + " ".join(f"w{k}_{rng.integers(0, 15)}" for _ in range(40))})
    return pd.DataFrame(rows)


def test_splits_disjoint_and_cover():
    df = synth()
    s = cv.make_splits(df, k=5, n_holdout=10)
    cv.assert_disjoint(df, s)
    for f in range(5):
        tr, va = cv.train_mask(df, s, f), cv.val_mask(df, s, f)
        assert not (tr & va).any()
        assert not df[tr].prompt_id.isin(s["holdout"]).any()
    assert not (cv.train_mask(df, s, None) & cv.val_mask(df, s, "holdout")).any()


def test_metrics():
    y = np.array([0, 0, 1, 1])
    assert metrics.bal_acc(y, np.array([0, 0, 1, 1])) == 1.0
    assert metrics.bal_acc(y, np.array([0, 0, 0, 0])) == pytest.approx(0.5)   # classes 2..17 absent -> ignored
    assert metrics.paired_sd([1, 1, 0, 0], [1, 0, 1, 0], 100) == pytest.approx(np.sqrt(0.5 / 100))


def test_normalize_and_dedupe():
    assert data.normalize("**Bold** line\n\nnext  para") == "Bold line next para"
    ext = pd.DataFrame({"text": ["a b c d e f g h i j k l", "totally different words here for sure yes no maybe"]})
    out = data.drop_near_duplicates(ext, ["a b c d e f g h i j k l"], n=8)
    assert len(out) == 1


def test_class_weights_balanced():
    w = data.class_weights(np.array([0] * 90 + [1] * 10))
    assert w[0] < w[1] <= 5.0


def test_baseline_beats_chance_ood():
    df = synth()
    s = cv.make_splits(df, 5, 10)
    tr, va = df[cv.train_mask(df, s, 0)], df[cv.val_mask(df, s, 0)]
    p = baseline.fit_predict(tr.text, tr.y.to_numpy(), va.text)
    assert p.shape == (len(va), K) and np.allclose(p.sum(1), 1)
    assert metrics.bal_acc(va.y, p.argmax(1)) > 0.8


def test_blend_not_worse_than_best_member():
    rng = np.random.default_rng(0)
    y = rng.integers(0, K, 600)

    def member(noise):
        lg = rng.normal(0, noise, (600, K)); lg[np.arange(600), y] += 2.0
        return np.exp(lg) / np.exp(lg).sum(1, keepdims=True)
    a, b = member(1.0), member(2.0)
    t, w = blend.fit_weights([a, b], y)
    assert w[0] > w[1]
    assert metrics.bal_acc(y, blend.apply([a, b], t, w).argmax(1)) >= metrics.bal_acc(y, b.argmax(1))


def test_batches_deterministic_and_resumable():
    pytest.importorskip("torch")
    from ntl.lora import batches
    lens = np.random.default_rng(0).integers(5, 50, 200)
    a, b = batches(lens, 8, 3, 1), batches(lens, 8, 3, 1)
    assert all((x == y).all() for x, y in zip(a, b))
    assert sorted(np.concatenate(a)) == list(range(200))


def test_cluster_report_and_layout():
    from ntl.config import CLUSTERS, L2I
    ids = [L2I[l] for l in CLUSTERS["gemini_flash"]]
    y = np.array(ids * 4); pred = np.array([ids[1], ids[1], ids[2]] * 4)
    r = metrics.cluster_report(y, pred)
    assert r.loc["gemini_flash", "in_cluster"] == 1.0 and r.loc["gemini_flash", "recall"] == pytest.approx(2 / 3, abs=1e-3)
    groups = np.repeat(np.arange(4), 3)
    lay = metrics.layout_bal_acc(y, y, groups, per_prompt=2, n=20)
    assert lay["mean"] == 1.0


def test_ngram_member_ood():
    from ntl import ngram
    df = synth()
    s = cv.make_splits(df, 5, 10)
    tr, va = df[cv.train_mask(df, s, 0)], df[cv.val_mask(df, s, 0)]
    ext = synth(n_prompts=30, seed=1)
    p = ngram.fit_predict(ext.text, ext.y, tr.text, tr.y.to_numpy(), va.text)
    assert p.shape == (len(va), K) and np.allclose(p.sum(1), 1, atol=1e-4)
    assert metrics.bal_acc(va.y, p.argmax(1)) > 0.8


def test_encode_keeps_head_and_tail():
    pytest.importorskip("torch")
    from ntl.lora import Cfg, encode

    class Tok:
        eos_token_id = 0
        def __call__(self, texts, add_special_tokens=False):
            return {"input_ids": [[int(t) for t in x.split()] for x in texts]}
    cfg = Cfg(max_len=20, head_tok=5)
    short, long = encode(Tok(), ["1 2 3", " ".join(map(str, range(1, 101)))], cfg)
    assert short == [1, 2, 3, 0]
    assert len(long) == 20 and long[:5] == [1, 2, 3, 4, 5] and long[-2:] == [100, 0] and long[5] == 87
