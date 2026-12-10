"""A diffusion ablation, for comparison against the flow.

Same network, same endpoint-prediction targets, same conditioning. The only
difference is the forward process: instead of walking a straight line and a
geodesic to the prior, this corrupts frames with a noise schedule --
variance-preserving Gaussian noise on translations, IGSO(3) noise on
rotations, as in FrameDiff.

Keeping everything else fixed is the point. "Flow matching beats diffusion
here" is only a claim about this problem if the two models differ in exactly
one respect; otherwise the comparison measures the implementation, not the
method. Running it also exposes the practical cost of the diffusion route: the
IGSO(3) density is an infinite series that has to be tabulated and inverted
numerically, which is three functions of machinery that the geodesic replaces
with one closed form.

Sampling is the SO(3)/R^3 analogue of DDIM: deterministic, so sample quality at
a given step count is comparable with the flow's Euler integration.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch

from ..data.dataset import Batch
from ..geometry import Rigid, exp_map, geodesic_interpolate, igso3_sample, log_map, right_pad
from ..rng import rand, randn
from .flow import design_centre


@dataclass
class DiffusionConfig:
    """Noise schedule. ``t = 1`` is clean data, ``t = 0`` is pure noise."""

    trans_prior_scale: float = 5.0
    # Cosine schedule on the translation signal rate.
    cosine_s: float = 0.008
    # Rotation noise scale runs from sigma_min (near-clean) to sigma_max, where
    # IGSO(3) is close to uniform on SO(3).
    sigma_min: float = 0.02
    sigma_max: float = 2.0
    t_min: float = 1e-3
    t_max: float = 1.0 - 1e-3

    def alpha_bar(self, t: torch.Tensor) -> torch.Tensor:
        """Signal fraction for translations, increasing in ``t``."""
        f = torch.cos((1.0 - t + self.cosine_s) / (1.0 + self.cosine_s) * math.pi / 2) ** 2
        f0 = math.cos(self.cosine_s / (1.0 + self.cosine_s) * math.pi / 2) ** 2
        return (f / f0).clamp(1e-5, 1.0)

    def sigma_rot(self, t: torch.Tensor) -> torch.Tensor:
        """Log-spaced IGSO(3) scale, decreasing in ``t``."""
        log_min, log_max = math.log(self.sigma_min), math.log(self.sigma_max)
        return torch.exp(log_max + (log_min - log_max) * t)


class FrameDiffusion:
    """Training loss and DDIM-style sampler for the diffusion ablation."""

    def __init__(self, cfg: DiffusionConfig | None = None, rot_loss_weight: float = 1.0):
        self.cfg = cfg or DiffusionConfig()
        self.rot_loss_weight = rot_loss_weight

    def sample_t(
        self, batch_size: int, device, dtype: torch.dtype = torch.float32, generator=None
    ) -> torch.Tensor:
        u = rand(batch_size, dtype=dtype, device=device, generator=generator)
        return self.cfg.t_min + u * (self.cfg.t_max - self.cfg.t_min)

    def corrupt(
        self, batch: Batch, t: torch.Tensor, generator: torch.Generator | None = None
    ) -> Rigid:
        """Noise the design frames to time ``t``, leaving context untouched."""
        cfg = self.cfg
        B, L = batch.restype.shape
        dtype = batch.frames.dtype
        centre = design_centre(batch)[:, None, :]

        ab = right_pad(cfg.alpha_bar(t), 3)
        eps = randn(B, L, 3, dtype=dtype, device=batch.device, generator=generator)
        y1 = batch.frames.trans - centre
        trans_t = centre + ab.sqrt() * y1 + (1 - ab).sqrt() * cfg.trans_prior_scale * eps

        # IGSO(3) noise is applied on the right, i.e. in the body frame, so the
        # corruption is equivariant to global rotations of the complex.
        sigmas = cfg.sigma_rot(t)
        noise_rot = torch.stack(
            [
                igso3_sample(float(s), (L,), device=batch.device, dtype=dtype, generator=generator)
                for s in sigmas
            ]
        )
        rot_t = batch.frames.rot @ noise_rot

        m = batch.design_mask[..., None]
        return Rigid(
            torch.where(m[..., None], rot_t, batch.frames.rot),
            torch.where(m, trans_t, batch.frames.trans),
        )

    def loss(self, model, batch: Batch, generator: torch.Generator | None = None) -> dict[str, torch.Tensor]:
        t = self.sample_t(len(batch), batch.device, batch.frames.dtype, generator)
        frames_t = self.corrupt(batch, t, generator)

        rot_target = log_map(frames_t.rot.transpose(-1, -2) @ batch.frames.rot)
        trans_target = batch.frames.trans - frames_t.trans

        rot_pred, trans_pred, _ = model(
            frames_t,
            batch.masked_restype(),
            batch.segment,
            batch.resindex,
            batch.design_mask,
            batch.bonded_to_prev,
            batch.pad_mask,
            t,
        )
        active = (batch.design_mask & batch.pad_mask).float()
        denom = active.sum().clamp_min(1.0)
        # Scaled the same way as the flow loss, so the two processes'
        # objectives differ only in the forward corruption and the numbers are
        # directly comparable.
        rot_loss = (((rot_pred - rot_target) ** 2).sum(-1) * active).sum() / denom
        trans_loss = (((trans_pred - trans_target) ** 2).sum(-1) * active).sum() / denom
        scaled_trans = trans_loss / self.cfg.trans_prior_scale**2
        return {
            "loss": self.rot_loss_weight * rot_loss + scaled_trans,
            "rot_loss": rot_loss.detach(),
            "trans_loss": trans_loss.detach(),
        }

    @torch.no_grad()
    def sample(
        self,
        model,
        batch: Batch,
        n_steps: int = 50,
        generator: torch.Generator | None = None,
    ) -> Rigid:
        """Deterministic reverse process from ``t = 0`` to ``t = 1``."""
        model.eval()
        cfg = self.cfg
        B, L = batch.restype.shape
        centre = design_centre(batch)[:, None, :]

        dtype = batch.frames.dtype
        t0 = torch.full((B,), cfg.t_min, device=batch.device, dtype=dtype)
        frames = self.corrupt(batch, t0, generator)
        times = torch.linspace(cfg.t_min, 1.0, n_steps + 1, device=batch.device, dtype=dtype)

        for i in range(n_steps):
            t = times[i].expand(B)
            rot_pred, trans_pred, _ = model(
                frames,
                batch.masked_restype(),
                batch.segment,
                batch.resindex,
                batch.design_mask,
                batch.bonded_to_prev,
                batch.pad_mask,
                t,
            )
            # Endpoint predictions.
            rot_hat = frames.rot @ exp_map(rot_pred)
            trans_hat = frames.trans + trans_pred

            t_next = times[i + 1].expand(B)
            if i == n_steps - 1:
                rot_next, trans_next = rot_hat, trans_hat
            else:
                ab_next = right_pad(cfg.alpha_bar(t_next), 3)
                ab_now = right_pad(cfg.alpha_bar(t), 3)
                # DDIM: re-derive the noise that was implied, then re-noise to
                # the next, lower level. No fresh randomness.
                y_hat = trans_hat - centre
                eps_hat = ((frames.trans - centre) - ab_now.sqrt() * y_hat) / (
                    (1 - ab_now).sqrt().clamp_min(1e-6) * cfg.trans_prior_scale
                )
                trans_next = centre + ab_next.sqrt() * y_hat + (
                    1 - ab_next
                ).sqrt() * cfg.trans_prior_scale * eps_hat

                # SO(3) analogue: move the predicted clean rotation back toward
                # the current noisy one by the ratio of noise scales.
                ratio = (cfg.sigma_rot(t_next) / cfg.sigma_rot(t).clamp_min(1e-6)).clamp(0.0, 1.0)
                rot_next = geodesic_interpolate(rot_hat, frames.rot, ratio)

            m = batch.design_mask[..., None]
            frames = Rigid(
                torch.where(m[..., None], rot_next, batch.frames.rot),
                torch.where(m, trans_next, batch.frames.trans),
            ).normalize()

        return frames
