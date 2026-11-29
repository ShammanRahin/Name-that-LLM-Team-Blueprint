"""End-to-end LoRA path on a tiny random-init Qwen3 (CPU): train, checkpoint, resume, predict."""
import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("peft")
transformers = pytest.importorskip("transformers")

from ntl import lora
from ntl.config import K


def tiny():
    cfg = transformers.Qwen3Config(vocab_size=100, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                                   num_attention_heads=4, num_key_value_heads=2, head_dim=8, max_position_embeddings=64)
    torch.manual_seed(0)
    return transformers.Qwen3Model(cfg)


def data(n=64, seed=0):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 4, n)
    ids = [[int(t) for t in rng.integers(1, 50, rng.integers(5, 12))] + [int(50 + c)] for c in y]  # class-coded last token
    return ids, y


def test_train_resume_predict(tmp_path):
    cfg = lora.Cfg(bs=8, epochs=3, lr=3e-3, head_lr=1e-2, save_every=5, grad_ckpt=False, layers=(-1, 1))
    ids, y = data()
    sw = np.ones(len(y))
    m = lora.build(cfg, tiny())
    lora.train(m, cfg, ids, y, sw, 0, str(tmp_path))
    pred = lora.predict(m, ids, 0).argmax(1)
    assert (pred == y).mean() > 0.9                      # class is readable from the last token

    m2 = lora.build(cfg, tiny())                         # fresh model, same checkpoint dir -> resumes at final step
    lora.train(m2, cfg, ids, y, sw, 0, str(tmp_path))
    assert np.allclose(lora.predict(m2, ids, 0), lora.predict(m, ids, 0), atol=1e-4)
    assert lora.predict(m, ids, 0).shape == (len(ids), K)
