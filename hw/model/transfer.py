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


def widen(src: dict, sizes: dict) -> dict:
    """src (a model H from before JOINED, or a current one) with a column for each joined letter.

    Each new column starts as a copy of its first letter's column (क for क्ष), so the model starts from that letter.
    """
    from hw.model.data import DEVA_VOCAB, JOINED, OLD_DEVA_VOCAB
    old = src["cell1.weight_ih"].shape[1] - 3
    seeds = [k[0] for k in JOINED] + ["ि", "र"]  # the letter each new column starts from: ि hook from ि, reph from र
    have = old - (len(OLD_DEVA_VOCAB) + 1)
    if have >= len(seeds):
        return src
    hidden = sizes.get("hidden", 400)
    out = dict(src)
    for name, keep in KEEP.items():
        w, at = src[name], keep(hidden)
        cols = [w[:, at + DEVA_VOCAB.index(c) + 1:at + DEVA_VOCAB.index(c) + 2] for c in seeds[have:]]
        out[name] = torch.cat([w] + cols, 1)
    return out
