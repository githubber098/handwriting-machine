import torch

from hw.model.net import Synthesis
from hw.model.transfer import transfer


def test_transfer_keeps_pen_motion():
    sizes = dict(hidden=8, k=2, m=3)
    a = Synthesis(10, **sizes)
    s = transfer(a.state_dict(), 20, sizes)
    b = Synthesis(20, **sizes)
    b.load_state_dict(s)  # the shapes fit
    assert torch.equal(s["cell1.weight_ih"][:, :3], a.cell1.weight_ih[:, :3])
    assert torch.equal(s["lstm2.weight_ih_l0"][:, :11], a.lstm2.weight_ih_l0[:, :11])
    assert torch.equal(s["lstm3.weight_ih_l0"][:, :11], a.lstm3.weight_ih_l0[:, :11])
    assert torch.equal(s["out.weight"], a.out.weight) and torch.equal(s["window.weight"], a.window.weight)


def test_widen_adds_a_column_for_each_joined_letter():
    from hw.model.data import DEVA_VOCAB, JOINED, OLD_DEVA_VOCAB
    from hw.model.transfer import widen
    sizes = {"hidden": 8, "k": 2, "m": 2}
    old = Synthesis(len(OLD_DEVA_VOCAB) + 1, **sizes).state_dict()
    new = widen(old, sizes)
    net = Synthesis(len(DEVA_VOCAB) + 1, **sizes)
    net.load_state_dict(new)
    ka = 3 + DEVA_VOCAB.index("क") + 1
    assert torch.equal(new["cell1.weight_ih"][:, -len(JOINED) - 2], old["cell1.weight_ih"][:, ka])
    i = 3 + DEVA_VOCAB.index("ि") + 1  # the ि hook column starts as ि
    assert torch.equal(new["cell1.weight_ih"][:, -2], old["cell1.weight_ih"][:, i])
    assert widen(new, sizes) is new


def test_transfer_makes_model_k_from_model_h():
    from hw.model.data import DEVA_VOCAB, KAN_VOCAB
    sizes = {"hidden": 8, "k": 2, "m": 2}
    h = Synthesis(len(DEVA_VOCAB) + 1, **sizes).state_dict()
    k = Synthesis(len(KAN_VOCAB) + 1, **sizes)
    k.load_state_dict(transfer(h, len(KAN_VOCAB) + 1, sizes))  # the shapes fit
    assert torch.equal(k.out.weight, h["out.weight"])
