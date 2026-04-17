"""
Re2Pix — Representations Before Pixels: Semantics-Guided Hierarchical
Video Prediction (faithful to https://arxiv.org/abs/2604.11707).

Notation (paper):
    x_{1:T}            : observed video frames (pixel space)
    E_φ               : frozen semantic encoder (vision foundation model)
    s_t = E_φ(x_t)     : semantic representation of frame t, in ℝ^{d_s}
    F_θ               : autoregressive semantic predictor (stage 1)
    D_ψ               : pixel synthesizer / decoder conditioned on
                         predicted semantics (stage 2)
    ŝ_t = F_θ(s_{<t}, ẑ_{<t})   : predicted future representation
    x̂_t = D_ψ(x_{<t}, ŝ_t)      : synthesized future frame

Hierarchical two-stage objective (paper Eq. 1):
    ℒ_Re2Pix = ℒ_sem(θ) + λ_pix · ℒ_pix(ψ | θ)

Stage 1 — semantic prediction loss (paper Eq. 2):
    ℒ_sem = Σ_{t=τ+1..T}  ‖ F_θ(s_{<t}) − s_t ‖²₂
where s_t = E_φ(x_t) is produced by the *frozen* encoder and gradients
flow only to F_θ.

Stage 2 — pixel reconstruction under *predicted* conditioning (Eq. 3):
    ℒ_pix = Σ_{t=τ+1..T}  ‖ D_ψ( x_{<t}, c_t ) − x_t ‖²₂
where c_t is the conditioning signal fed to the synthesizer.

Specialized conditioning (§3.3, addresses train-test mismatch between
ground-truth s_t at training time and predicted ŝ_t at inference):

  (A) Mixed supervision — at each step pick c_t from the mixture
        c_t = { s_t          w.p. 1 - p_mix
              { ŝ_t.detach() w.p. p_mix
      With p_mix = 0 this is pure teacher-forcing (classic behaviour);
      with p_mix > 0 the synthesizer sees a realistic proportion of
      imperfect predicted tokens, closing the train-test gap.

  (B) Nested dropout — inspired by Rippel et al., rather than dropping
      random coordinates we *truncate* the representation after a
      random prefix length k ~ Uniform{1..d_s} and zero the tail:
        ñ_k(s) = [s_1..s_k, 0, ..., 0]
      This encourages the synthesizer to produce a plausible frame even
      when only a coarse prefix of the representation is reliable, which
      is exactly the degradation mode of autoregressive rollouts.

The two are applied in sequence: c_t = ñ_k( mix(s_t, ŝ_t) ).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import torch
import torch.nn as nn
import torch.nn.functional as F

DEFAULT_LAMBDA_PIX = 1.0     # λ_pix in Eq. 1
DEFAULT_P_MIX = 0.5          # mixed-supervision rate (§3.3)
DEFAULT_NESTED_DROPOUT = 0.5 # probability of truncating representation


# ---------------------------------------------------------------------------
# Protocols: the three modules Re2Pix composes
# ---------------------------------------------------------------------------


class SemanticEncoder(Protocol):
    """E_φ: frozen vision foundation model, pixels → d_s vector."""

    def __call__(self, x: torch.Tensor) -> torch.Tensor: ...


class SemanticPredictor(Protocol):
    """F_θ: autoregressive over past s_{<t}, returns ŝ_t."""

    def __call__(self, s_history: torch.Tensor) -> torch.Tensor: ...


class PixelSynthesizer(Protocol):
    """D_ψ: (past frames, conditioning) → x̂_t."""

    def __call__(
        self, x_history: torch.Tensor, conditioning: torch.Tensor
    ) -> torch.Tensor: ...


# ---------------------------------------------------------------------------
# Train-test-mismatch conditioning  (§3.3)
# ---------------------------------------------------------------------------


def mixed_supervision(
    s_true: torch.Tensor,
    s_pred: torch.Tensor,
    p_mix: float = DEFAULT_P_MIX,
) -> torch.Tensor:
    """Per-element Bernoulli mixture:
            c = s_true         w.p. 1 - p_mix
            c = s_pred.detach() w.p. p_mix
    s_pred is detached so the pixel path does not backprop through the
    semantic predictor (the two stages are trained jointly but the
    conditioning-gap supervision is *about* robustness to fixed ŝ)."""
    if p_mix <= 0.0:
        return s_true
    # Sample per batch element (paper: "at each time step") — shape (B, 1)
    B = s_true.size(0)
    coin = (
        torch.rand(B, device=s_true.device, dtype=s_true.dtype) < p_mix
    ).float().unsqueeze(-1)
    return coin * s_pred.detach() + (1.0 - coin) * s_true


def nested_dropout(
    s: torch.Tensor,
    p: float = DEFAULT_NESTED_DROPOUT,
    training: bool = True,
) -> torch.Tensor:
    """Truncate tails of the feature vector after a random prefix length
    k ~ Uniform{1..d_s}, with probability p per sample.  Zeros bytes
    k..d_s.  Degrades to identity when not training or p = 0."""
    if not training or p <= 0.0:
        return s
    B, D = s.shape[0], s.shape[-1]
    trunc = (torch.rand(B, device=s.device) < p)
    # k in {1..D} per sample
    k = torch.randint(1, D + 1, (B,), device=s.device)
    # idx: (D,) broadcast against k: (B,1) → mask (B, D)
    idx = torch.arange(D, device=s.device).unsqueeze(0)
    keep = idx < k.unsqueeze(-1)
    # only apply truncation where trunc is True; elsewhere keep full s
    mask = torch.where(trunc.unsqueeze(-1), keep, torch.ones_like(keep))
    return s * mask.to(s.dtype)


def build_conditioning(
    s_true: torch.Tensor,
    s_pred: torch.Tensor,
    p_mix: float = DEFAULT_P_MIX,
    p_nested: float = DEFAULT_NESTED_DROPOUT,
    training: bool = True,
) -> torch.Tensor:
    """c_t = ñ_k( mix(s_t, ŝ_t) ) — paper §3.3 applied in sequence."""
    c = mixed_supervision(s_true, s_pred, p_mix=p_mix)
    c = nested_dropout(c, p=p_nested, training=training)
    return c


# ---------------------------------------------------------------------------
# Loss assembly (Eqs. 1–3)
# ---------------------------------------------------------------------------


@dataclass
class Re2PixLosses:
    total: torch.Tensor
    sem: torch.Tensor
    pix: torch.Tensor


def semantic_loss(
    s_pred: torch.Tensor, s_true: torch.Tensor
) -> torch.Tensor:
    """Eq. 2 — mean-squared error in representation space."""
    return F.mse_loss(s_pred, s_true)


def pixel_loss(
    x_pred: torch.Tensor, x_true: torch.Tensor
) -> torch.Tensor:
    """Eq. 3 — mean-squared error in pixel space."""
    return F.mse_loss(x_pred, x_true)


def re2pix_total_loss(
    s_pred: torch.Tensor,
    s_true: torch.Tensor,
    x_pred: torch.Tensor,
    x_true: torch.Tensor,
    lambda_pix: float = DEFAULT_LAMBDA_PIX,
) -> Re2PixLosses:
    """Eq. 1 — ℒ = ℒ_sem + λ_pix · ℒ_pix."""
    L_sem = semantic_loss(s_pred, s_true)
    L_pix = pixel_loss(x_pred, x_true)
    L = L_sem + lambda_pix * L_pix
    return Re2PixLosses(total=L, sem=L_sem.detach(), pix=L_pix.detach())


# ---------------------------------------------------------------------------
# Top-level two-head module wrapping the full hierarchical pass
# ---------------------------------------------------------------------------


class Re2Pix(nn.Module):
    """Hierarchical video prediction with two trainable heads.

    Forward consumes a clip x ∈ (B, T, C, H, W) and returns loss over
    every predicted step t = τ+1 … T, with τ the context length.
    """

    def __init__(
        self,
        encoder: nn.Module,
        predictor: nn.Module,
        synthesizer: nn.Module,
        context_len: int = 2,
        p_mix: float = DEFAULT_P_MIX,
        p_nested: float = DEFAULT_NESTED_DROPOUT,
        lambda_pix: float = DEFAULT_LAMBDA_PIX,
    ):
        super().__init__()
        self.encoder = encoder
        self.predictor = predictor
        self.synthesizer = synthesizer
        self.context_len = context_len
        self.p_mix = p_mix
        self.p_nested = p_nested
        self.lambda_pix = lambda_pix
        # Freeze the encoder: the paper uses a frozen vision foundation model.
        for p in self.encoder.parameters():
            p.requires_grad_(False)

    def encode_clip(self, x: torch.Tensor) -> torch.Tensor:
        """Apply E_φ to every frame.  x: (B, T, C, H, W) → (B, T, d_s)."""
        B, T = x.shape[:2]
        flat = x.reshape(B * T, *x.shape[2:])
        with torch.no_grad():
            s = self.encoder(flat)
        return s.reshape(B, T, -1)

    def forward(self, x: torch.Tensor) -> Re2PixLosses:
        B, T = x.shape[:2]
        assert T > self.context_len, "need at least one future step"
        s = self.encode_clip(x)                     # (B, T, d_s)
        s_pred_full = self.predictor(s)             # (B, T, d_s) ŝ_t | s_{<t}

        # Stage 1: semantic loss on future steps only.
        s_pred_future = s_pred_full[:, self.context_len - 1 : -1]
        s_true_future = s[:, self.context_len :]
        L_sem = F.mse_loss(s_pred_future, s_true_future)

        # Stage 2: synthesize each future frame under mixed + nested c_t.
        x_pred_future = []
        for t in range(self.context_len, T):
            s_t = s[:, t]                            # true s_t
            s_hat_t = s_pred_full[:, t - 1]          # ŝ_t from predictor
            c_t = build_conditioning(
                s_true=s_t,
                s_pred=s_hat_t,
                p_mix=self.p_mix,
                p_nested=self.p_nested,
                training=self.training,
            )
            x_hat_t = self.synthesizer(x[:, :t], c_t)
            x_pred_future.append(x_hat_t)
        x_pred = torch.stack(x_pred_future, dim=1)    # (B, T-τ, C, H, W)
        x_true = x[:, self.context_len :]
        L_pix = F.mse_loss(x_pred, x_true)

        L = L_sem + self.lambda_pix * L_pix
        return Re2PixLosses(total=L, sem=L_sem.detach(), pix=L_pix.detach())
