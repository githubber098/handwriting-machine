"""Train model A with checkpoints that resume after a stop (spec 3).

The batch order depends only on the step number, so a resumed run gives the same batches.
"""
import os
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch

from hw.model.data import VOCABS, Item, encode, split
from hw.model.net import Synthesis, loss

SEED = 0


@dataclass
class Config:
    lr: float
    batch: int
    steps: int
    val_every: int
    save_every: int
    patience: int | None  # validations with no improvement before an early stop
    sizes: dict = field(default_factory=dict)  # Synthesis sizes; empty means the defaults
    val_share: float = 0.1


PRETRAIN = Config(lr=1e-3, batch=32, steps=20_000, val_every=500, save_every=200, patience=None, val_share=0.05)
CPAR = Config(lr=5e-4, batch=32, steps=4000, val_every=250, save_every=250, patience=6, val_share=0.05)
# 56,000 traced font words: early stop at step 9,000 (2026-12-05), about 0.5 s per step on 2 CPU threads
FONTS = Config(lr=5e-4, batch=32, steps=20_000, val_every=500, save_every=500, patience=6, val_share=0.02)
# 1,004 self words (2026-12-06): best at step 800, then it memorised them. With 10,000+ words it can train longer.
SELF = Config(lr=2e-4, batch=32, steps=20_000, val_every=500, save_every=500, patience=6, val_share=0.02)
FINETUNE = Config(lr=1e-4, batch=16, steps=3_000, val_every=50, save_every=50, patience=10)


I_ORDER = "split"  # new model H runs: ि stem before its akshara, hook after (data.spans); the checkpoint records it


def _norm(items: list[Item]) -> list[float]:
    d = np.concatenate([i.offsets[:, :2] for i in items])
    return [float(v) for v in (*d.mean(0), *d.std(0))]  # mean x, mean y, std x, std y


def _batch(items: list[Item], norm: list[float], device: str, script: str = "roman"):
    t = max(len(i.offsets) for i in items)
    codes = [encode(i.text, script, i_order=I_ORDER if script == "devanagari" else "") for i in items]
    u = max(len(e) for e in codes)  # a split ि is 2 tokens for 1 character
    seq = np.zeros((len(items), t, 3), np.float32)
    mask = np.zeros((len(items), t - 1), bool)
    text = np.zeros((len(items), u), np.int64)
    for k, i in enumerate(items):
        o = i.offsets.copy()
        o[:, :2] = (o[:, :2] - norm[:2]) / norm[2:]
        seq[k, :len(o)] = o
        mask[k, :len(o) - 1] = True
        text[k, :len(codes[k])] = codes[k]
    seq, text = torch.from_numpy(seq).to(device), torch.from_numpy(text).to(device)
    return seq[:, :-1], seq[:, 1:], torch.from_numpy(mask).to(device), text


def _chunks(items: list[Item], size: int) -> list[list[Item]]:
    """Batches of items of near length, so little padding is computed."""
    s = sorted(items, key=lambda i: len(i.offsets))
    return [s[k:k + size] for k in range(0, len(s), size)]


def _batch_for_step(chunks, step: int):
    epoch, idx = divmod(step, len(chunks))
    order = torch.randperm(len(chunks), generator=torch.Generator().manual_seed(SEED + epoch))
    return chunks[int(order[idx])]


def _loss(net, items, norm, device, script="roman") -> torch.Tensor:
    x, y, mask, text = _batch(items, norm, device, script)
    return loss(net(x, text, text != 0), y, mask)


@torch.no_grad()
def _evaluate(net, items, norm, device, size=32, script="roman") -> float:
    net.eval()
    total, n = 0.0, 0
    for c in _chunks(items, size):
        x, y, mask, text = _batch(c, norm, device, script)
        total += loss(net(x, text, text != 0), y, mask).item() * mask.sum().item()
        n += mask.sum().item()
    net.train()
    return total / n


def _save(path: Path, data: dict):
    tmp = path.with_name(path.name + ".tmp")
    torch.save(data, tmp)
    os.replace(tmp, path)  # a stop during the save leaves the old file whole


def load_model(ckpt: Path, device: str = "cpu") -> tuple[Synthesis, dict]:
    data = torch.load(ckpt, map_location=device, weights_only=True)
    script = data.get("script", "roman")  # checkpoints from before model H have no script
    vocab = data["model"]["cell1.weight_ih"].shape[1] - 3  # a model H from before JOINED has fewer ids
    net = Synthesis(vocab, **data["sizes"]).to(device)
    net.load_state_dict(data["model"])
    from hw.model.data import JOINED, OLD_DEVA_VOCAB
    net.script = script
    net.joined = vocab == len(VOCABS[script]) + 1 or (script == "devanagari" and vocab >= len(OLD_DEVA_VOCAB) + len(JOINED) + 1)
    net.i_order = data.get("i_order", "first" if data.get("i_first") else "")  # older checkpoints read ि after its letter
    return net, {k: v for k, v in data.items() if k not in ("model", "optim")} | {"script": script}


def run(items: list[Item], ckpt: Path, cfg: Config, device: str, init: Path | None = None,
        script: str = "roman") -> dict:
    ckpt = Path(ckpt)
    best_path = ckpt.with_suffix(".best.ckpt")
    train_items, val_items = split(items, cfg.val_share)
    if not train_items or not val_items:
        raise ValueError(f"{len(items)} items are too few for a train and a validation set")
    if ckpt.exists():
        data = torch.load(ckpt, map_location=device, weights_only=True)
        sizes, norm = data["sizes"], data["norm"]
    elif init:
        data = torch.load(init, map_location=device, weights_only=True)
        sizes, norm = data["sizes"], data["norm"]  # a fine-tune keeps the units of its start model
        model = data["model"]
        if data.get("script", "roman") != script:  # model H from model A: new letter columns
            from hw.model.transfer import transfer
            model = transfer(model, len(VOCABS[script]) + 1, sizes)
        elif script == "devanagari":
            from hw.model.transfer import widen
            model = widen(model, sizes)
        data = {"model": model}
    else:
        data, sizes, norm = {}, dict(cfg.sizes), _norm(train_items)
    torch.manual_seed(SEED)
    net = Synthesis(len(VOCABS[script]) + 1, **sizes).to(device)
    opt = torch.optim.Adam(net.parameters(), lr=cfg.lr)
    if "model" in data:
        net.load_state_dict(data["model"])
    if "optim" in data:
        opt.load_state_dict(data["optim"])
    step, best, bad = data.get("step", 0), data.get("best_val_loss", float("inf")), data.get("bad", 0)
    val = data.get("val_loss", float("nan"))

    def state() -> dict:
        return {"model": net.state_dict(), "optim": opt.state_dict(), "step": step, "norm": norm,
                "sizes": sizes, "best_val_loss": best, "bad": bad, "val_loss": val, "script": script,
                "i_order": I_ORDER if script == "devanagari" else ""}

    chunks = _chunks(train_items, cfg.batch)
    t0, done = time.time(), step
    try:
        while step < cfg.steps:
            value = _loss(net, _batch_for_step(chunks, step), norm, device, script)
            opt.zero_grad()
            value.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 10.0)
            opt.step()
            step += 1
            stop = False
            if step % cfg.val_every == 0 or step == cfg.steps:
                val = _evaluate(net, val_items, norm, device, script=script)
                if val < best:
                    best, bad = val, 0
                    _save(best_path, state())
                else:
                    bad += 1
                    stop = cfg.patience is not None and bad >= cfg.patience
                sec = (time.time() - t0) / max(1, step - done)
                print(f"step {step}: train {value.item():.3f}, validation {val:.3f}, {sec:.2f} s per step", flush=True)
            if stop:
                print(f"Early stop: no better validation loss in {cfg.patience} checks")
                break
            if step % cfg.save_every == 0:
                _save(ckpt, state())
    except KeyboardInterrupt:
        print(f"Stopped at step {step}. Run the same command again to continue.")
    _save(ckpt, state())
    return {"step": step, "val_loss": val, "best_val_loss": best}


def pick_device(items: list[Item], sizes: dict, batch: int = 16, script: str = "roman") -> str:
    """The fastest of cpu, mps and cuda for 5 real training steps. Small LSTM steps can be slower on mps."""
    devices = ["cpu"] + (["mps"] if torch.backends.mps.is_available() else []) + (["cuda"] if torch.cuda.is_available() else [])
    chunks = _chunks(items, batch)
    norm, times = _norm(items), {}
    for d in devices:
        torch.manual_seed(SEED)
        net = Synthesis(len(VOCABS[script]) + 1, **sizes).to(d)
        opt = torch.optim.Adam(net.parameters())
        for s in range(6):  # step 0 warms up and is not timed
            if s == 1:
                t0 = time.time()
            v = _loss(net, _batch_for_step(chunks, s), norm, d, script)
            opt.zero_grad(); v.backward(); opt.step()
        if d == "mps":
            torch.mps.synchronize()
        if d == "cuda":
            torch.cuda.synchronize()
        times[d] = (time.time() - t0) / 5
        print(f"{d}: {times[d]:.2f} s per step")
    return min(times, key=times.get)
