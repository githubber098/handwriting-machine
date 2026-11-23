import torch

from hw.model.data import VOCAB
from hw.model.net import Synthesis, loss

ALL = lambda b, t: torch.ones(b, t, dtype=torch.bool)  # noqa: E731


def _seq(t=7, seed=0):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(1, t, 3, generator=g) * 0.3
    x[..., 2] = (torch.rand(1, t, generator=g) < 0.2).float()
    return x


def test_default_size_is_a_few_million():
    n = sum(p.numel() for p in Synthesis(len(VOCAB) + 1).parameters())
    assert 2_000_000 < n < 5_000_000


def test_shapes_and_finite_loss():
    net = Synthesis(10, hidden=16, k=2, m=3)
    x = torch.randn(2, 7, 3)
    text = torch.tensor([[1, 2, 3], [4, 5, 0]])
    out = net(x, text, text != 0)
    assert out.pi.shape == (2, 7, 3) and out.phi.shape == (2, 7, 4) and out.e.shape == (2, 7)
    assert torch.isfinite(loss(out, x, ALL(2, 7)))


def test_step_matches_forward():
    torch.manual_seed(0)
    net = Synthesis(10, hidden=16, k=2, m=3).eval()
    x, text = _seq(5), torch.tensor([[1, 2, 3]])
    full = net(x, text, text != 0)
    state, pis = None, []
    for t in range(5):
        out, state = net.step(x[:, t], state, text, text != 0)
        pis.append(out.pi[:, 0])
    assert torch.allclose(torch.stack(pis, 1), full.pi, atol=1e-5)


def test_padding_does_not_change_loss():
    torch.manual_seed(0)
    net = Synthesis(10, hidden=16, k=2, m=3)
    x, text = _seq(7), torch.tensor([[1, 2, 3]])
    padded = torch.cat([x, torch.zeros(1, 5, 3)], 1)
    mask = torch.cat([ALL(1, 6), torch.zeros(1, 5, dtype=torch.bool)], 1)
    a = loss(net(x[:, :-1], text, text != 0), x[:, 1:], ALL(1, 6))
    b = loss(net(padded[:, :-1], text, text != 0), padded[:, 1:], mask)
    assert torch.allclose(a, b, atol=1e-5)


def test_tiny_net_overfits_one_word():
    torch.manual_seed(0)
    net = Synthesis(10, hidden=16, k=2, m=3)
    x, text = _seq(20), torch.tensor([[1, 2, 3]])
    opt = torch.optim.Adam(net.parameters(), lr=1e-2)
    losses = []
    for _ in range(300):
        val = loss(net(x[:, :-1], text, text != 0), x[:, 1:], ALL(1, 19))
        opt.zero_grad(); val.backward(); opt.step()
        losses.append(val.item())
    assert losses[-1] < losses[0] - 1.0  # the loss is a log density, so it can go below 0
