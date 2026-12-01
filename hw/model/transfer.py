"""Start model H from model A (Hindi spec 4): keep the pen motion, start the letter part new.

Three weights read the one-hot letters; their last `vocab` input columns start new:
cell1 reads [x(3), w(vocab)], lstm2 and lstm3 read [x(3), h(hidden), w(vocab)].
"""
import torch

from hw.model.net import Synthesis

KEEP = {"cell1.weight_ih": lambda h: 3, "lstm2.weight_ih_l0": lambda h: 3 + h, "lstm3.weight_ih_l0": lambda h: 3 + h}


def transfer(src: dict, dst_vocab: int, sizes: dict) -> dict:
    """A state dict for Synthesis(dst_vocab, **sizes) with src's weights except the letter columns."""
    torch.manual_seed(0)
    fresh = Synthesis(dst_vocab, **sizes)
    out = {k: v.clone() for k, v in src.items()}
    hidden = fresh.hidden
    for name, keep in KEEP.items():
        w = fresh.state_dict()[name].clone()
        n = keep(hidden)
        w[:, :n] = src[name][:, :n]
        out[name] = w
    return out
