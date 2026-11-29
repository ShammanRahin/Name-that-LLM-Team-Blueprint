"""LoRA last-token classifier on a decoder backbone (Qwen family). Resumable: trainable weights + optimizer are
checkpointed (atomically) so a Colab disconnect costs at most `save_every` steps. Batch order is a pure function of
(seed, epoch), so a resumed run continues on exactly the next batch."""
import math
import os
import time
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import K


@dataclass
class Cfg:
    model: str = "Qwen/Qwen3-1.7B"
    max_len: int = 320          # ~250 words fit; longer passages keep head + tail
    head_tok: int = 64          # tokens kept from the start when truncating; the rest come from the END (most informative region)
    layers: tuple = (-1,)       # hidden layers whose last-token state feeds the head (multi-depth pooling)
    add_eos: bool = True        # append EOS so the pooled position is well defined
    r: int = 16
    alpha: int = 32
    dropout: float = 0.05
    lr: float = 1e-4
    head_lr: float = 1e-3
    wd: float = 0.01
    epochs: float = 1.0
    bs: int = 16
    accum: int = 1
    warmup: float = 0.03
    load_4bit: bool = False
    grad_ckpt: bool = True
    seed: int = 0
    save_every: int = 100       # ~20 min of T4 work between Drive checkpoints


def amp_dtype():
    if not torch.cuda.is_available():
        return torch.float32
    return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16   # T4 has no bf16


def encode(tok, texts, cfg: Cfg):
    """Token ids with EOS appended. Passages longer than max_len keep their first `head_tok` and last tokens:
    the ending is the most informative region (Every Model Leaves a Trace, 2610.28434), the start next."""
    ids = tok(list(texts), add_special_tokens=False)["input_ids"]
    room = cfg.max_len - int(cfg.add_eos)
    ids = [i if len(i) <= room else i[:cfg.head_tok] + i[len(i) - (room - cfg.head_tok):] for i in ids]
    eos = tok.eos_token_id
    return [i + [eos] for i in ids] if cfg.add_eos and eos is not None else ids


class Clf(nn.Module):
    def __init__(self, backbone, layers, k=K):
        super().__init__()
        self.backbone, self.layers = backbone, tuple(layers)
        self.head = nn.Linear(backbone.config.hidden_size * len(self.layers), k)

    def forward(self, ids, mask):
        multi = self.layers != (-1,)
        out = self.backbone(input_ids=ids, attention_mask=mask, output_hidden_states=multi)
        hs = [out.hidden_states[l] for l in self.layers] if multi else [out.last_hidden_state]
        last = mask.sum(1) - 1
        rows = torch.arange(len(last), device=ids.device)
        return self.head(torch.cat([h[rows, last] for h in hs], -1).float())


def build(cfg: Cfg, backbone=None) -> Clf:
    """Load the backbone (unless given), wrap with LoRA, attach the head."""
    from peft import LoraConfig, get_peft_model
    if backbone is None:
        from transformers import AutoModel
        kw = {}
        if cfg.load_4bit:
            from transformers import BitsAndBytesConfig
            kw["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=amp_dtype())
        try:
            backbone = AutoModel.from_pretrained(cfg.model, dtype=amp_dtype(), **kw)
        except TypeError:   # older transformers
            backbone = AutoModel.from_pretrained(cfg.model, torch_dtype=amp_dtype(), **kw)
        if cfg.load_4bit:
            from peft import prepare_model_for_kbit_training
            backbone = prepare_model_for_kbit_training(backbone, use_gradient_checkpointing=cfg.grad_ckpt)
        elif cfg.grad_ckpt:
            backbone.gradient_checkpointing_enable()
            backbone.enable_input_require_grads()
    lcfg = LoraConfig(r=cfg.r, lora_alpha=cfg.alpha, lora_dropout=cfg.dropout,
                      target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
    return Clf(get_peft_model(backbone, lcfg), cfg.layers)


def trainable(model):
    return {n: p for n, p in model.named_parameters() if p.requires_grad}


def save_trainable(model, path):
    _atomic({k: v.detach().cpu() for k, v in trainable(model).items()}, path)


def load_trainable(model, path):
    sd = torch.load(path, map_location="cpu")
    missing = set(trainable(model)) - set(sd)
    assert not missing, f"checkpoint lacks {len(missing)} trainable tensors, e.g. {sorted(missing)[:2]}"
    params = dict(model.named_parameters())
    with torch.no_grad():
        for k, v in sd.items():
            params[k].copy_(v)


def _atomic(obj, path):
    tmp = f"{path}.tmp"
    torch.save(obj, tmp)
    os.replace(tmp, path)


def batches(lens, bs, seed, epoch, shuffle=True):
    """Length-bucketed batches (big speedup from less padding); deterministic in (seed, epoch)."""
    n = len(lens)
    if not shuffle:
        order = np.argsort(lens)
        return [order[i:i + bs] for i in range(0, n, bs)]
    rng = np.random.default_rng(seed * 1000 + epoch)
    perm = rng.permutation(n)
    out = []
    for i in range(0, n, bs * 50):
        chunk = perm[i:i + bs * 50]
        chunk = chunk[np.argsort(np.asarray(lens)[chunk])]
        out += [chunk[j:j + bs] for j in range(0, len(chunk), bs)]
    return [out[i] for i in rng.permutation(len(out))]


def collate(ids, idx, pad, device):
    L = max(len(ids[i]) for i in idx)
    x = torch.full((len(idx), L), pad, dtype=torch.long)
    m = torch.zeros((len(idx), L), dtype=torch.long)
    for r, i in enumerate(idx):
        x[r, :len(ids[i])] = torch.tensor(ids[i])
        m[r, :len(ids[i])] = 1
    return x.to(device), m.to(device)


def train(model, cfg: Cfg, ids, y, sw, pad, ckpt_dir, log=print):
    """ids: list[list[int]]; y: int labels; sw: per-sample loss weights. Returns the model."""
    dev = next(model.parameters()).device
    dev = torch.device("cuda") if torch.cuda.is_available() else dev
    model.to(dev) if not cfg.load_4bit else None
    model.train()
    names = trainable(model)
    head = [p for n, p in names.items() if n.startswith("head.")]
    lora = [p for n, p in names.items() if not n.startswith("head.")]
    opt = torch.optim.AdamW([{"params": lora, "lr": cfg.lr}, {"params": head, "lr": cfg.head_lr}], weight_decay=cfg.wd)
    lens, y, sw = np.array([len(i) for i in ids]), np.asarray(y), np.asarray(sw, np.float32)
    per_epoch = math.ceil(len(ids) / cfg.bs / cfg.accum)       # optimizer steps per epoch
    total = int(cfg.epochs * per_epoch)
    base = [g["lr"] for g in opt.param_groups]
    use_scaler = amp_dtype() == torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)
    step, last = 0, os.path.join(ckpt_dir, "last.pt")
    os.makedirs(ckpt_dir, exist_ok=True)
    if os.path.exists(last):
        st = torch.load(last, map_location="cpu")
        load_trainable(model, os.path.join(ckpt_dir, "last_weights.pt"))
        opt.load_state_dict(st["opt"]); scaler.load_state_dict(st["scaler"]); step = st["step"]
        log(f"resumed at step {step}/{total}")
    t0, toks = time.time(), 0
    while step < total:
        ep, off = divmod(step, per_epoch)
        bl = batches(lens, cfg.bs, cfg.seed, ep)[off * cfg.accum:(off + 1) * cfg.accum]
        for idx in bl:
            x, m = collate(ids, idx, pad, dev)
            with torch.autocast(dev.type, dtype=amp_dtype(), enabled=dev.type == "cuda"):
                logits = model(x, m)
            w = torch.from_numpy(sw[idx]).to(dev)
            ce = F.cross_entropy(logits.float(), torch.from_numpy(y[idx]).to(dev), reduction="none")
            scaler.scale((ce * w).sum() / w.sum() / len(bl)).backward()
            toks += int(m.sum())
        frac = (step + 1) / total
        mult = frac / cfg.warmup if frac < cfg.warmup else 0.5 * (1 + math.cos(math.pi * (frac - cfg.warmup) / (1 - cfg.warmup)))
        for g, b in zip(opt.param_groups, base):
            g["lr"] = b * mult
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(list(names.values()), 1.0)
        scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True)
        step += 1
        if step % 25 == 0:
            log(f"step {step}/{total} loss {float(ce.detach().mean()):.3f} {toks / (time.time() - t0):.0f} tok/s")
        if step % cfg.save_every == 0 or step == total:
            save_trainable(model, os.path.join(ckpt_dir, "last_weights.pt"))
            _atomic({"opt": opt.state_dict(), "scaler": scaler.state_dict(), "step": step}, last)
    return model


@torch.no_grad()
def predict(model, ids, pad, bs: int = 32) -> np.ndarray:
    """Logits (n, K) in input order."""
    dev = torch.device("cuda") if torch.cuda.is_available() else next(model.parameters()).device
    model.eval()
    out = np.zeros((len(ids), K), np.float32)
    for idx in batches([len(i) for i in ids], bs, 0, 0, shuffle=False):
        x, m = collate(ids, idx, pad, dev)
        with torch.autocast(dev.type, dtype=amp_dtype(), enabled=dev.type == "cuda"):
            out[idx] = model(x, m).float().cpu().numpy()
    return out
