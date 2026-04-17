"""
End-to-end CPU demo training Re2Pix (faithful to eqs. 1-3 of
https://arxiv.org/abs/2604.11707) on a synthetic bouncing-ball video
dataset at 16x16 resolution, T = 6 frames.

Asserts that both
  - ℒ_sem : semantic-prediction loss
  - ℒ_pix : pixel-reconstruction loss
strictly decrease from the mean of the first 10 steps to the mean of the
last 10 steps — i.e. the hierarchical two-head objective converges.
"""

from __future__ import annotations

import math
import random

import torch
import torch.nn as nn
import torch.nn.functional as F

from re2pix import (
    DEFAULT_LAMBDA_PIX,
    DEFAULT_NESTED_DROPOUT,
    DEFAULT_P_MIX,
    Re2Pix,
)


# ---------------------------------------------------------------------------
# Synthetic "video" — bouncing balls at 16x16 on grayscale
# ---------------------------------------------------------------------------


def make_bouncing_ball_clip(
    T: int = 6,
    H: int = 16,
    W: int = 16,
    radius: float = 2.0,
    device: str = "cpu",
) -> torch.Tensor:
    """Return a (T, 1, H, W) clip with a single ball bouncing inside the
    box.  Ball position follows constant-velocity dynamics with elastic
    reflections off the walls — semantically simple, but pixel-wise
    non-trivial because the ball is a smooth Gaussian blob."""
    # random start & velocity
    x = random.uniform(radius, W - 1 - radius)
    y = random.uniform(radius, H - 1 - radius)
    angle = random.uniform(0, 2 * math.pi)
    speed = random.uniform(1.2, 2.0)
    vx, vy = speed * math.cos(angle), speed * math.sin(angle)

    frames = []
    gy, gx = torch.meshgrid(
        torch.arange(H, dtype=torch.float32),
        torch.arange(W, dtype=torch.float32),
        indexing="ij",
    )
    for _ in range(T):
        # step
        x += vx
        y += vy
        # reflect
        if x < radius:
            x = 2 * radius - x
            vx = -vx
        if x > W - 1 - radius:
            x = 2 * (W - 1 - radius) - x
            vx = -vx
        if y < radius:
            y = 2 * radius - y
            vy = -vy
        if y > H - 1 - radius:
            y = 2 * (H - 1 - radius) - y
            vy = -vy
        # render: Gaussian blob
        f = torch.exp(-((gx - x) ** 2 + (gy - y) ** 2) / (2 * (radius / 2) ** 2))
        frames.append(f.unsqueeze(0))  # (1, H, W)
    clip = torch.stack(frames, dim=0).to(device)
    return clip


def make_batch(
    B: int, T: int, H: int, W: int, device: str = "cpu"
) -> torch.Tensor:
    clips = [make_bouncing_ball_clip(T, H, W, device=device) for _ in range(B)]
    return torch.stack(clips, dim=0)  # (B, T, 1, H, W)


# ---------------------------------------------------------------------------
# Tiny models: encoder / predictor / synthesizer
# ---------------------------------------------------------------------------


class TinyEncoder(nn.Module):
    """E_φ — tiny convnet, 16x16x1 → d_s vector.  Frozen by the Re2Pix
    wrapper."""

    def __init__(self, d_s: int = 32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 16, 3, stride=2, padding=1),  # 8x8
            nn.ReLU(),
            nn.Conv2d(16, 32, 3, stride=2, padding=1), # 4x4
            nn.ReLU(),
            nn.Flatten(),
            nn.Linear(32 * 4 * 4, d_s),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class TinyPredictor(nn.Module):
    """F_θ — causal GRU over s_{<t}, outputs ŝ_t per step.

    Takes s ∈ (B, T, d_s) and returns (B, T, d_s) where position t is
    conditioned on s_{0..t}, so ŝ_t for supervision of future step t+1
    is `out[:, t]` (consistent with Re2Pix.forward's slicing)."""

    def __init__(self, d_s: int = 32, hidden: int = 64):
        super().__init__()
        self.rnn = nn.GRU(d_s, hidden, num_layers=1, batch_first=True)
        self.proj = nn.Linear(hidden, d_s)

    def forward(self, s: torch.Tensor) -> torch.Tensor:
        h, _ = self.rnn(s)
        return self.proj(h)


class TinySynthesizer(nn.Module):
    """D_ψ — concatenates latest context frame features with the
    conditioning vector c_t and decodes to a 16x16 frame.  This is a
    minimal stand-in for the paper's latent-diffusion decoder."""

    def __init__(self, d_s: int = 32, H: int = 16, W: int = 16):
        super().__init__()
        self.H, self.W = H, W
        # past-frame encoder reused weights not critical — tiny conv
        self.ctx_enc = nn.Sequential(
            nn.Conv2d(1, 16, 3, stride=2, padding=1),  # 8x8
            nn.ReLU(),
            nn.Conv2d(16, 32, 3, stride=2, padding=1), # 4x4
            nn.ReLU(),
            nn.Flatten(),
            nn.Linear(32 * 4 * 4, 32),
        )
        self.fc = nn.Linear(32 + d_s, 32 * 4 * 4)
        self.dec = nn.Sequential(
            nn.ConvTranspose2d(32, 16, 4, stride=2, padding=1),  # 8x8
            nn.ReLU(),
            nn.ConvTranspose2d(16, 1, 4, stride=2, padding=1),   # 16x16
            nn.Sigmoid(),
        )

    def forward(
        self, x_history: torch.Tensor, conditioning: torch.Tensor
    ) -> torch.Tensor:
        # Use only the most recent context frame as spatial prior.
        last = x_history[:, -1]                              # (B, 1, H, W)
        h_ctx = self.ctx_enc(last)                            # (B, 32)
        z = torch.cat([h_ctx, conditioning], dim=-1)
        y = self.fc(z).view(-1, 32, 4, 4)
        return self.dec(y)                                    # (B, 1, H, W)


# ---------------------------------------------------------------------------
# Training loop
# ---------------------------------------------------------------------------


def main(
    steps: int = 300,
    batch_size: int = 8,
    T: int = 6,
    H: int = 16,
    W: int = 16,
    d_s: int = 32,
    context_len: int = 2,
    lr: float = 3e-3,
    seed: int = 0,
    device: str = "cpu",
) -> None:
    torch.manual_seed(seed)
    random.seed(seed)

    encoder = TinyEncoder(d_s=d_s).to(device)
    predictor = TinyPredictor(d_s=d_s, hidden=64).to(device)
    synthesizer = TinySynthesizer(d_s=d_s, H=H, W=W).to(device)

    model = Re2Pix(
        encoder=encoder,
        predictor=predictor,
        synthesizer=synthesizer,
        context_len=context_len,
        p_mix=DEFAULT_P_MIX,
        p_nested=DEFAULT_NESTED_DROPOUT,
        lambda_pix=DEFAULT_LAMBDA_PIX,
    ).to(device)
    model.train()

    # The encoder has been frozen by Re2Pix.__init__, but we still need
    # it to represent *something* useful.  Since we use a random-init
    # convnet as our "foundation model", its outputs are a deterministic
    # nonlinear feature map — not trained but not trivially predictable
    # either.  This matches the paper's setup of a frozen pretrained
    # encoder from the training loop's point of view.
    trainable = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable, lr=lr)

    sem_history: list[float] = []
    pix_history: list[float] = []

    for step in range(steps):
        x = make_batch(batch_size, T, H, W, device=device)  # (B, T, 1, H, W)
        losses = model(x)

        opt.zero_grad()
        losses.total.backward()
        opt.step()

        sem_history.append(losses.sem.item())
        pix_history.append(losses.pix.item())

        if step % 20 == 0 or step == steps - 1:
            print(
                f"  step {step:4d}  "
                f"L={losses.total.item():.4f}  "
                f"L_sem={losses.sem.item():.4f}  "
                f"L_pix={losses.pix.item():.4f}"
            )

    sem_first = sum(sem_history[:10]) / 10
    sem_last = sum(sem_history[-10:]) / 10
    pix_first = sum(pix_history[:10]) / 10
    pix_last = sum(pix_history[-10:]) / 10
    print(f"\nmean L_sem  first 10 = {sem_first:.4f}  →  last 10 = {sem_last:.4f}")
    print(f"mean L_pix  first 10 = {pix_first:.4f}  →  last 10 = {pix_last:.4f}")
    assert sem_last < sem_first, "semantic-prediction loss did not decrease"
    assert pix_last < pix_first, "pixel-reconstruction loss did not decrease"
    print("OK - Re2Pix: both semantic and pixel losses decrease.")


if __name__ == "__main__":
    main()
