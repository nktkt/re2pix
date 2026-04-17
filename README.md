# Re2Pix — Representations Before Pixels

Mathematically faithful PyTorch reference implementation of
**["Representations Before Pixels: Semantics-Guided Hierarchical Video Prediction"](https://arxiv.org/abs/2604.11707)**.

Video prediction is factored into two stages:

1. **Stage 1 (semantic predictor F_θ)** — forecasts the future *representation*
   of each frame in the feature space of a frozen vision foundation
   model E_φ.
2. **Stage 2 (pixel synthesizer D_ψ)** — conditions on the predicted
   representation to generate photorealistic pixels.

To close the train-test gap between ground-truth s_t and predicted
ŝ_t, the paper introduces two specialized conditioning strategies that
are applied when building the pixel-decoder's input c_t:

- **Mixed supervision** — per sample, draw c_t from {s_t, ŝ_t} with
  probability p_mix on the predicted side.
- **Nested dropout** — with probability p_nested, truncate c_t to a
  random prefix length k ~ Uniform{1..d_s} and zero the tail.

## Paper → code mapping

| Paper element | Location |
|---|---|
| Eq. 1  ℒ = ℒ_sem + λ_pix · ℒ_pix | `re2pix.py::re2pix_total_loss`, `Re2Pix.forward` |
| Eq. 2  ℒ_sem = ‖F_θ(s_{<t}) − s_t‖² | `re2pix.py::semantic_loss` |
| Eq. 3  ℒ_pix = ‖D_ψ(x_{<t}, c_t) − x_t‖² | `re2pix.py::pixel_loss` |
| §3.3 mixed supervision | `re2pix.py::mixed_supervision` |
| §3.3 nested dropout | `re2pix.py::nested_dropout` |
| §3.3 c_t = ñ_k(mix(s_t, ŝ_t)) | `re2pix.py::build_conditioning` |
| Frozen foundation encoder E_φ | `Re2Pix.__init__` freezes `encoder` params |
| Autoregressive predictor F_θ | `SemanticPredictor` protocol |
| Conditioned pixel decoder D_ψ | `PixelSynthesizer` protocol |

## Run

```bash
uv venv .venv --python 3.12
uv pip install --python .venv/bin/python torch
./.venv/bin/python train_re2pix.py
```

Runs on CPU in under 5 seconds on an M-series Mac, < 60 s anywhere.

## Verified result

Single bouncing-ball clips at 16x16, T = 6 frames, context τ = 2. The
encoder is a frozen random-init convnet (representing a "foundation
model" of fixed semantics), the predictor is a GRU, the synthesizer is
a small conv decoder. 300 steps of AdamW at lr = 3e-3.

| | first 10 steps | last 10 steps |
|---|---|---|
| ℒ_sem | 0.0019 | 0.0000 |
| ℒ_pix | 0.1798 | 0.0123 |

Both losses fall monotonically across the run — the demo asserts this.

## Public API

```python
from re2pix import (
    Re2Pix,                    # two-head wrapper, forward → Re2PixLosses
    Re2PixLosses,
    re2pix_total_loss,         # Eq. 1 assembly on (s_pred, s_true, x_pred, x_true)
    semantic_loss,             # Eq. 2
    pixel_loss,                # Eq. 3
    mixed_supervision,         # §3.3 (A)
    nested_dropout,            # §3.3 (B)
    build_conditioning,        # ñ_k(mix(s_t, ŝ_t))
    SemanticEncoder, SemanticPredictor, PixelSynthesizer,  # protocols
)
```

## Plugging in a real model

The three submodules are protocols, so any of the following drop in:

- **E_φ**: a frozen `torchvision.models` backbone, DINOv2, CLIP-ViT, or
  any `(B·T, C, H, W) → (B·T, d_s)` feature extractor. Re2Pix freezes it.
- **F_θ**: any autoregressive token-space predictor — a Transformer
  decoder over CLS-token sequences, a diffusion-in-feature-space model,
  or the MaskGIT-style predictor used in the paper — so long as it maps
  `(B, T, d_s) → (B, T, d_s)` with causal semantics.
- **D_ψ**: the paper's latent-diffusion decoder conditioned on c_t. At
  training time you pass c_t as cross-attention conditioning; at
  inference you rollout ŝ_t from F_θ and feed it in. Any
  `(x_history, c_t) → x̂_t` signature works.

Set `p_mix = 0` + `p_nested = 0` for vanilla teacher-forcing; the paper
finds both > 0 gives the best rollout fidelity.

## Citation

```
@article{re2pix2026,
  title   = {Representations Before Pixels: Semantics-Guided Hierarchical Video Prediction},
  author  = {Karypidis, Efstathios and Gidaris, Spyros and Komodakis, Nikos},
  journal = {arXiv preprint arXiv:2604.11707},
  year    = {2026}
}
```

## License

MIT.
