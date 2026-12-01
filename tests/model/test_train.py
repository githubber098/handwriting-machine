from dataclasses import replace

import numpy as np
import pytest
import torch

from hw.model import train
from hw.model.data import Item
from hw.model.train import FINETUNE, PRETRAIN, load_model, run

TINY = {"hidden": 8, "k": 2, "m": 2}


def _items(n=40):
    rng = np.random.default_rng(0)
    out = []
    for i in range(n):
        off = rng.normal(0, 0.1, (int(rng.integers(5, 15)), 3)).astype(np.float32)
        off[:, 2] = rng.random(len(off)) < 0.2
        out.append(Item(["ab", "cab", "a b"][i % 3], off, f"p{i}"))
    return out


ITEMS = _items()
CFG = replace(FINETUNE, steps=6, save_every=3, val_every=3, batch=4, patience=None, sizes=TINY)


def test_resume_continues_same_step(tmp_path):
    run(ITEMS, tmp_path / "a.ckpt", replace(CFG, steps=3), "cpu")
    r = run(ITEMS, tmp_path / "a.ckpt", CFG, "cpu")  # continues at step 3
    full = run(ITEMS, tmp_path / "b.ckpt", CFG, "cpu")  # one run of 6 steps
    assert r["step"] == 6 and abs(r["val_loss"] - full["val_loss"]) < 1e-5


def test_save_is_atomic(tmp_path, monkeypatch):
    run(ITEMS, tmp_path / "a.ckpt", replace(CFG, steps=3), "cpu")

    def broken_save(obj, path):
        open(path, "wb").write(b"half a file")
        raise OSError("disk full")
    monkeypatch.setattr(train.torch, "save", broken_save)
    with pytest.raises(OSError):
        run(ITEMS, tmp_path / "a.ckpt", CFG, "cpu")
    monkeypatch.undo()
    _, meta = load_model(tmp_path / "a.ckpt")
    assert meta["step"] == 3


def test_finetune_starts_from_init_and_keeps_best(tmp_path):
    run(ITEMS, tmp_path / "pre.ckpt", replace(CFG, steps=3), "cpu")
    _, pre = load_model(tmp_path / "pre.best.ckpt")
    r = run(ITEMS[:20], tmp_path / "ft.ckpt", replace(CFG, sizes={}), "cpu", init=tmp_path / "pre.best.ckpt")
    net, ft = load_model(tmp_path / "ft.best.ckpt")
    assert ft["norm"] == pre["norm"] and ft["sizes"] == TINY and net.hidden == 8
    assert ft["val_loss"] == pytest.approx(r["best_val_loss"])


def test_early_stop(tmp_path):
    r = run(ITEMS, tmp_path / "a.ckpt", replace(CFG, steps=200, val_every=1, lr=0.0, patience=2), "cpu")
    assert r["step"] == 3  # lr 0: the validation loss never improves after the first check


def test_checkpoint_loads_on_cpu(tmp_path):
    run(ITEMS, tmp_path / "a.ckpt", replace(CFG, steps=3), "cpu")
    net, meta = load_model(tmp_path / "a.ckpt", "cpu")
    assert next(net.parameters()).device == torch.device("cpu") and len(meta["norm"]) == 4


def test_stage_configs():
    assert PRETRAIN.lr == 1e-3 and FINETUNE.lr == 1e-4 and FINETUNE.patience == 10


def test_run_devanagari_from_roman(tmp_path):
    from hw.model.data import VOCABS
    run(ITEMS, tmp_path / "pre.ckpt", replace(CFG, steps=3), "cpu")
    _, pre = load_model(tmp_path / "pre.best.ckpt")
    hindi = [Item(["घर", "कल", "आप"][i % 3], it.offsets, it.key) for i, it in enumerate(ITEMS)]
    run(hindi, tmp_path / "h.ckpt", replace(CFG, steps=3, sizes={}), "cpu", init=tmp_path / "pre.best.ckpt",
        script="devanagari")
    data = torch.load(tmp_path / "h.ckpt", weights_only=True)
    assert data["script"] == "devanagari" and data["norm"] == pre["norm"]
    net, meta = load_model(tmp_path / "h.best.ckpt")
    assert net.vocab == len(VOCABS["devanagari"]) + 1 and net.script == "devanagari" == meta["script"]


def test_load_old_ckpt_is_roman(tmp_path):
    run(ITEMS, tmp_path / "a.ckpt", replace(CFG, steps=3), "cpu")
    data = torch.load(tmp_path / "a.ckpt", weights_only=True)
    data.pop("script", None)
    torch.save(data, tmp_path / "old.ckpt")
    net, meta = load_model(tmp_path / "old.ckpt")
    assert net.script == "roman" == meta["script"]
