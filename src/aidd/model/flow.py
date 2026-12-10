"""Conditional flow matching on SE(3).

The recipe. Pick a noise frame ``X0`` from a prior and a real frame ``X1`` from
the data, choose a time ``t ~ U(0, 1)``, and put a point ``Xt`` on the path
between them. Train a network to point from ``Xt`` back at ``X1``. To sample,
start from the prior and follow the network's arrows.

Flow matching rather than diffusion, for two reasons specific to this problem:

* The path between two frames is defined by geometry, not by a noise schedule.
  On SO(3) the natural path is the geodesic, and there is a closed form for it.
  A diffusion model instead needs IGSO(3) -- an infinite series with no closed
  form -- just to define its forward process. (That model is implemented in
  :mod:`aidd.model.diffusion` as an ablation, so the comparison is measured
  rather than asserted.)
* Sampling is deterministic and works in few steps, which matters when the
  budget is a laptop.

**Parameterisation.** The network predicts the *displacement to the endpoint*
-- ``x1 - xt`` for translations, ``log(Rt^T R1)`` for rotations -- rather than
the instantaneous velocity ``(x1 - xt) / (1 - t)``. The two differ only by a
factor of ``1 - t``, but that factor diverges as ``t -> 1``, so the velocity
targets grow without bound near the data and the regression becomes
ill-conditioned exactly where accuracy matters most. Endpoint targets stay
bounded (by pi, for rotations). The ``1 / (1 - t)`` factor is reinstated at
sampling time, where it is harmless.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from ..geometry import Rigid, exp_map, log_map, random_rotation, right_pad
from ..data.dataset import Batch
from ..rng import rand, randn


@dataclass
class FlowConfig:
    """Prior and time-sampling settings."""

    # Spread of the translation prior, in angstroms, about the loop anchors.
    # Roughly the radius of gyration of a CDR-H3 loop.
    trans_prior_scale: float = 5.0
    # Times are drawn from [t_min, t_max]. Excluding the endpoints avoids a
    # degenerate target at t = 1 (zero displacement) and a prior-only
    # regression at t = 0.
    t_min: float = 1e-3
    t_max: float = 1.0 - 1e-3


def design_centre(batch: Batch) -> torch.Tensor:
    """Prior centre for each example: mean CA of the context residues, ``(B, 3)``.

    Context only. Using the design residues' own centroid would leak the
    answer: at sampling time the loop does not exist yet, so anything derived
    from it is unavailable. Since examples are already centred on their context
    this is near zero, but it is recomputed rather than assumed so that
    sampling works on inputs built by any route.
    """
    context = (~batch.design_mask & batch.pad_mask)[..., None].float()
    return (batch.frames.trans * context).sum(1) / context.sum(1).clamp_min(1.0)


def sample_prior(batch: Batch, cfg: FlowConfig, generator: torch.Generator | None = None) -> Rigid:
    """Frames at ``t = 0``: prior on design positions, ground truth elsewhere.

    Rotations are drawn Haar-uniform from SO(3) -- the natural uninformative
    prior on orientation, and the one that makes the geodesic path well posed.
    """
    device = batch.device
    B, L = batch.restype.shape

    dtype = batch.frames.dtype
    centre = design_centre(batch)[:, None, :]
    noise = randn(B, L, 3, dtype=dtype, device=device, generator=generator)
    trans0 = centre + noise * cfg.trans_prior_scale
    rot0 = random_rotation((B, L), device=device, dtype=dtype, generator=generator)

    m = batch.design_mask[..., None]
    return Rigid(
        torch.where(m[..., None], rot0, batch.frames.rot),
        torch.where(m, trans0, batch.frames.trans),
    )


def interpolate(frames0: Rigid, frames1: Rigid, t: torch.Tensor) -> Rigid:
    """Point at time ``t`` on the SE(3) path: geodesic on SO(3), straight line on R^3."""
    t_r = right_pad(t, frames0.trans.dim())
    rot_t = frames0.rot @ exp_map(t_r * log_map(frames0.rot.transpose(-1, -2) @ frames1.rot))
    trans_t = (1.0 - t_r) * frames0.trans + t_r * frames1.trans
    return Rigid(rot_t, trans_t)


def endpoint_targets(frames_t: Rigid, frames1: Rigid) -> tuple[torch.Tensor, torch.Tensor]:
    """Displacement from ``frames_t`` to the data: ``(rot_tangent, trans_delta)``."""
    rot_target = log_map(frames_t.rot.transpose(-1, -2) @ frames1.rot)
    trans_target = frames1.trans - frames_t.trans
    return rot_target, trans_target


class FlowMatcher:
    """Training loss and sampler for the SE(3) flow."""

    def __init__(self, cfg: FlowConfig | None = None, rot_loss_weight: float = 1.0):
        self.cfg = cfg or FlowConfig()
        self.rot_loss_weight = rot_loss_weight

    def sample_t(
        self, batch_size: int, device, dtype: torch.dtype = torch.float32, generator=None
    ) -> torch.Tensor:
        u = rand(batch_size, dtype=dtype, device=device, generator=generator)
        return self.cfg.t_min + u * (self.cfg.t_max - self.cfg.t_min)

    def loss(
        self,
        model,
        batch: Batch,
        generator: torch.Generator | None = None,
    ) -> dict[str, torch.Tensor]:
        """Flow-matching loss on the designed frames.

        The two geometric terms have different units -- radians and angstroms --
        and wildly different magnitudes: a translation displacement is of order
        the prior scale (5 A, so ~75 A^2 summed over three axes) while a
        rotation displacement is at most pi (~2 rad^2). Summed raw, translations
        supply ~35x the gradient and the model barely learns orientation.

        So the translation term is divided by ``trans_prior_scale^2``, putting
        both terms at order 1 and making ``rot_loss_weight`` an interpretable
        knob around 1 instead of a magic number near 30. The raw angstrom value
        is still reported, because A^2 is the unit anyone reading a training
        curve wants to see.
        """

        device = batch.device
        t = self.sample_t(len(batch), device, batch.frames.dtype, generator)

        frames0 = sample_prior(batch, self.cfg, generator)
        frames_t = interpolate(frames0, batch.frames, t)
        rot_target, trans_target = endpoint_targets(frames_t, batch.frames)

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
        return_trajectory: bool = False,
        init_frames: Rigid | None = None,
    ) -> Rigid | tuple[Rigid, list[Rigid]]:
        """Integrate the flow from the prior to ``t = 1``.

        ``init_frames`` overrides the prior draw with a given starting point.
        Integration is deterministic, so fixing the start makes the whole
        sampler a deterministic function of its input -- which is what lets
        equivariance be tested end to end: rotate the start and the input, and
        the output must be the rotated output. Drawing the prior internally
        would give the two runs different noise and make the comparison
        meaningless.

        Euler steps along the manifold. The step scale is
        ``(t_next - t) / (1 - t)``, which converts an endpoint displacement
        into the fraction of it to take now; at the final step it equals 1, so
        the sampler lands exactly on the model's predicted endpoint instead of
        stopping short.
        """
        model.eval()
        frames = init_frames if init_frames is not None else sample_prior(batch, self.cfg, generator)
        times = torch.linspace(
            0.0, 1.0, n_steps + 1, device=batch.device, dtype=batch.frames.dtype
        )
        trajectory = [frames]

        for i in range(n_steps):
            t = times[i].expand(len(batch))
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
            scale = (times[i + 1] - times[i]) / (1.0 - times[i]).clamp_min(1e-6)
            stepped = frames.step(rot_pred, trans_pred, scale)
            # Re-orthogonalise: many exp_map products drift off SO(3).
            stepped = stepped.normalize()

            m = batch.design_mask[..., None]
            frames = Rigid(
                torch.where(m[..., None], stepped.rot, batch.frames.rot),
                torch.where(m, stepped.trans, batch.frames.trans),
            )
            if return_trajectory:
                trajectory.append(frames)

        return (frames, trajectory) if return_trajectory else frames
