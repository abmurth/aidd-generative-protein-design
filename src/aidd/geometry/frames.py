"""Backbone residue frames: the representation the model actually generates.

A protein backbone is stored as one rigid body per residue -- a rotation and a
translation -- rather than as a cloud of Cartesian coordinates. Two reasons:

1. It is the right number of degrees of freedom. Bond lengths and the N-CA-C
   angle are stiff; treating N/CA/C as 9 free numbers per residue lets a model
   waste capacity (and make errors) on chemistry that never varies.
2. It makes equivariance cheap. A global rigid motion acts on frames by left
   multiplication, so quantities expressed in local frames are invariant by
   construction.

Ideal geometry constants are standard backbone values in angstroms/degrees.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from .so3 import exp_map, log_map, project_to_so3, random_rotation, right_pad

__all__ = ["Rigid", "frames_from_backbone", "backbone_from_frames", "ideal_cb"]

# Ideal backbone geometry (angstroms / radians).
N_CA_LENGTH = 1.458
CA_C_LENGTH = 1.525
N_CA_C_ANGLE = 111.0 * torch.pi / 180.0


@dataclass
class Rigid:
    """A batch of rigid transforms: rotation ``(..., 3, 3)``, translation ``(..., 3)``.

    Acts on points as ``x -> R x + t``.
    """

    rot: torch.Tensor
    trans: torch.Tensor

    def __post_init__(self) -> None:
        if self.rot.shape[:-2] != self.trans.shape[:-1]:
            raise ValueError(
                f"batch shape mismatch: rot {tuple(self.rot.shape)} vs "
                f"trans {tuple(self.trans.shape)}"
            )

    # --- structure -----------------------------------------------------
    @property
    def shape(self) -> torch.Size:
        return self.trans.shape[:-1]

    @property
    def device(self) -> torch.device:
        return self.trans.device

    @property
    def dtype(self) -> torch.dtype:
        return self.trans.dtype

    def __getitem__(self, idx) -> "Rigid":
        return Rigid(self.rot[idx], self.trans[idx])

    def to(self, *args, **kwargs) -> "Rigid":
        return Rigid(self.rot.to(*args, **kwargs), self.trans.to(*args, **kwargs))

    def detach(self) -> "Rigid":
        return Rigid(self.rot.detach(), self.trans.detach())

    @classmethod
    def identity(
        cls,
        shape: tuple[int, ...],
        device: torch.device | str | None = None,
        dtype: torch.dtype = torch.float32,
    ) -> "Rigid":
        rot = torch.eye(3, device=device, dtype=dtype).expand(*shape, 3, 3).contiguous()
        trans = torch.zeros(*shape, 3, device=device, dtype=dtype)
        return cls(rot, trans)

    @classmethod
    def random(
        cls,
        shape: tuple[int, ...],
        trans_scale: float = 10.0,
        device: torch.device | str | None = None,
        dtype: torch.dtype = torch.float32,
        generator: torch.Generator | None = None,
    ) -> "Rigid":
        rot = random_rotation(shape, device=device, dtype=dtype, generator=generator)
        trans = (
            torch.randn(*shape, 3, device=device, dtype=dtype, generator=generator)
            * trans_scale
        )
        return cls(rot, trans)

    # --- group operations ----------------------------------------------
    def compose(self, other: "Rigid") -> "Rigid":
        """``self ∘ other``: apply ``other`` first, then ``self``."""
        return Rigid(
            self.rot @ other.rot,
            (self.rot @ other.trans[..., None]).squeeze(-1) + self.trans,
        )

    def inverse(self) -> "Rigid":
        rot_t = self.rot.transpose(-1, -2)
        return Rigid(rot_t, -(rot_t @ self.trans[..., None]).squeeze(-1))

    def apply(self, points: torch.Tensor) -> torch.Tensor:
        """Local -> global. ``points`` is ``(..., P, 3)`` against batch ``(...)``."""
        return (points @ self.rot.transpose(-1, -2)) + self.trans[..., None, :]

    def apply_inverse(self, points: torch.Tensor) -> torch.Tensor:
        """Global -> local."""
        return (points - self.trans[..., None, :]) @ self.rot

    def normalize(self) -> "Rigid":
        """Re-orthogonalise rotations that have drifted numerically."""
        return Rigid(project_to_so3(self.rot), self.trans)

    # --- tangent-space arithmetic (used by the flow) --------------------
    def tangent_to(self, other: "Rigid") -> tuple[torch.Tensor, torch.Tensor]:
        """Body-frame rotation tangent and global translation delta to ``other``."""
        rot_tan = log_map(self.rot.transpose(-1, -2) @ other.rot)
        trans_delta = other.trans - self.trans
        return rot_tan, trans_delta

    def step(
        self,
        rot_tangent: torch.Tensor,
        trans_delta: torch.Tensor,
        dt: torch.Tensor | float = 1.0,
    ) -> "Rigid":
        """Move along a tangent direction for time ``dt`` (one Euler step)."""
        dt_r = right_pad(
            torch.as_tensor(dt, dtype=self.dtype, device=self.device), rot_tangent.dim()
        )
        return Rigid(
            self.rot @ exp_map(dt_r * rot_tangent),
            self.trans + dt_r * trans_delta,
        )


def frames_from_backbone(
    N: torch.Tensor, CA: torch.Tensor, C: torch.Tensor
) -> Rigid:
    """Build residue frames from backbone atoms via Gram-Schmidt.

    The frame is centred on CA, with the first axis along CA->C and the second
    in the N-CA-C plane. Any three non-collinear points would do; what matters
    is that the recipe is a fixed, equivariant function of the atoms, so that
    rotating the atoms rotates the frame.
    """
    e1 = C - CA
    e1 = e1 / e1.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    u2 = N - CA
    u2 = u2 - (u2 * e1).sum(-1, keepdim=True) * e1
    e2 = u2 / u2.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    e3 = torch.cross(e1, e2, dim=-1)
    rot = torch.stack([e1, e2, e3], dim=-1)  # columns are the basis vectors
    return Rigid(rot, CA)


def _ideal_local_backbone(
    device: torch.device | str | None = None, dtype: torch.dtype = torch.float32
) -> torch.Tensor:
    """Ideal N, CA, C coordinates in the local frame: ``(3, 3)``."""
    ca = torch.zeros(3, device=device, dtype=dtype)
    c = torch.tensor([CA_C_LENGTH, 0.0, 0.0], device=device, dtype=dtype)
    angle = torch.tensor(N_CA_C_ANGLE, device=device, dtype=dtype)
    n = torch.stack(
        [
            N_CA_LENGTH * torch.cos(angle),
            N_CA_LENGTH * torch.sin(angle),
            torch.zeros((), device=device, dtype=dtype),
        ]
    )
    return torch.stack([n, ca, c], dim=0)


def backbone_from_frames(frames: Rigid) -> torch.Tensor:
    """Place idealised N, CA, C atoms from frames: ``(..., 3, 3)``.

    Inverse of :func:`frames_from_backbone` up to deviations from ideal
    geometry, which is exactly the information the frame representation throws
    away on purpose.
    """
    local = _ideal_local_backbone(frames.device, frames.dtype)
    local = local.expand(*frames.shape, 3, 3)
    return frames.apply(local)


def ideal_cb(N: torch.Tensor, CA: torch.Tensor, C: torch.Tensor) -> torch.Tensor:
    """Virtual CB position from backbone atoms.

    The standard fixed linear combination used for contact and clash metrics;
    it reproduces the tetrahedral CB to within a few hundredths of an angstrom
    and, unlike a real CB, exists for glycine.
    """
    b = CA - N
    c = C - CA
    a = torch.cross(b, c, dim=-1)
    return -0.58273431 * a + 0.56802827 * b - 0.54067466 * c + CA
