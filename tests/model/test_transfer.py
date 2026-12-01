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
