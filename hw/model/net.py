"""Model A: a synthesis network after Graves 2013 (arXiv 1308.0850), section 5 (spec 6.1 A).

Layer 1 runs one step at a time, because the attention window needs its output at each step.
Layers 2 and 3 then run over the whole sequence at once, because all their inputs are known.
"""
import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import Tensor, nn

KAPPA_BIAS = -2.5  # the window starts slowly: about 0.08 characters per point


@dataclass
class Out:
    """Raw network outputs. Sampling with a bias needs the raw pi and sigma values."""
    e_hat: Tensor      # [B,T]
    pi_hat: Tensor     # [B,T,m]
    mu_x: Tensor
    mu_y: Tensor
    log_sx: Tensor
    log_sy: Tensor
    rho: Tensor
    phi: Tensor        # [B,T,U+1]; place U+1 is one place past the end of the text

    @property
    def e(self) -> Tensor:
        return torch.sigmoid(self.e_hat)

    @property
    def pi(self) -> Tensor:
        return torch.softmax(self.pi_hat, -1)

    @property
    def sigma_x(self) -> Tensor:
        return self.log_sx.exp()

    @property
    def sigma_y(self) -> Tensor:
        return self.log_sy.exp()


class Synthesis(nn.Module):
    def __init__(self, vocab: int, hidden: int = 400, k: int = 10, m: int = 20):
        super().__init__()
        self.vocab, self.hidden, self.k, self.m = vocab, hidden, k, m
        self.cell1 = nn.LSTMCell(3 + vocab, hidden)
        self.window = nn.Linear(hidden, 3 * k)
        with torch.no_grad():
            self.window.bias[2 * k:] = KAPPA_BIAS
        self.lstm2 = nn.LSTM(3 + hidden + vocab, hidden, batch_first=True)
        self.lstm3 = nn.LSTM(3 + hidden + vocab, hidden, batch_first=True)
        self.out = nn.Linear(3 * hidden, 1 + 6 * m)

    def forward(self, x: Tensor, text: Tensor, text_mask: Tensor) -> Out:
        return self._run(x, text, text_mask, None)[0]

    def step(self, x: Tensor, state, text: Tensor, text_mask: Tensor) -> tuple[Out, tuple]:
        """One point [B,3]. The returned Out has T = 1."""
        return self._run(x[:, None], text, text_mask, state)

    def _run(self, x, text, text_mask, state):
        b, t, _ = x.shape
        u = text.shape[1]
        onehot = F.one_hot(text, self.vocab).float() * text_mask[..., None]
        places = torch.arange(1, u + 2, device=x.device, dtype=x.dtype)
        if state is None:
            z = x.new_zeros(b, self.hidden)
            state = ((z, z), x.new_zeros(b, self.k), x.new_zeros(b, self.vocab), None, None)
        (h1, c1), kappa, w, s2, s3 = state
        h1s, ws, phis = [], [], []
        for i in range(t):
            h1, c1 = self.cell1(torch.cat([x[:, i], w], -1), (h1, c1))
            a, bb, kk = self.window(h1).exp().chunk(3, -1)
            kappa = kappa + kk
            phi = (a[..., None] * torch.exp(-bb[..., None] * (kappa[..., None] - places) ** 2)).sum(1)
            w = (phi[:, :u, None] * onehot).sum(1)
            h1s.append(h1); ws.append(w); phis.append(phi)
        h1s, ws = torch.stack(h1s, 1), torch.stack(ws, 1)
        h2, s2 = self.lstm2(torch.cat([x, h1s, ws], -1), s2)
        h3, s3 = self.lstm3(torch.cat([x, h2, ws], -1), s3)
        y = self.out(torch.cat([h1s, h2, h3], -1))
        m = self.m
        out = Out(y[..., 0], y[..., 1:1 + m], y[..., 1 + m:1 + 2 * m], y[..., 1 + 2 * m:1 + 3 * m],
                  y[..., 1 + 3 * m:1 + 4 * m], y[..., 1 + 4 * m:1 + 5 * m],
                  torch.tanh(y[..., 1 + 5 * m:]) * (1 - 1e-4), torch.stack(phis, 1))
        return out, ((h1, c1), kappa, w, s2, s3)


def loss(out: Out, target: Tensor, mask: Tensor) -> Tensor:
    """Mean negative log likelihood per valid point: the 2D mixture plus the end flag."""
    tx, ty, end = target[..., :1], target[..., 1:2], target[..., 2]
    zx = (tx - out.mu_x) / out.sigma_x
    zy = (ty - out.mu_y) / out.sigma_y
    one = 1 - out.rho ** 2
    log_n = (-math.log(2 * math.pi) - out.log_sx - out.log_sy - 0.5 * torch.log(one)
             - (zx ** 2 + zy ** 2 - 2 * out.rho * zx * zy) / (2 * one))
    nll = -torch.logsumexp(F.log_softmax(out.pi_hat, -1) + log_n, -1)
    nll = nll + F.binary_cross_entropy_with_logits(out.e_hat, end, reduction="none")
    mask = mask.to(nll.dtype)
    return (nll * mask).sum() / mask.sum()
