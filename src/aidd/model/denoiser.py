"""The network: residue features in, per-residue rigid velocity out.

The output convention is the whole trick. For each residue the network emits
six numbers interpreted **in that residue's own local frame**: three for a
body-frame rotation tangent, three for a translation velocity. Because every
input feature is invariant to rigid motion, those six numbers are invariant
too; mapping the translation back to global coordinates through the residue's
own rotation then makes the final vector field equivariant.

So equivariance is not a property we hope training will discover. It is
arithmetic, and :mod:`tests.test_model` checks it to numerical precision.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn

from ..data.pdb import VOCAB_SIZE
from ..data.dataset import N_SEGMENTS
from ..geometry import Rigid
from .ipa import InvariantPointAttention

MAX_RELATIVE_POSITION = 32


def timestep_embedding(t: torch.Tensor, dim: int, max_period: float = 10_000.0) -> torch.Tensor:
    """Sinusoidal embedding of a continuous time in [0, 1], shape ``(..., dim)``."""
    half = dim // 2
    freqs = torch.exp(
        -math.log(max_period) * torch.arange(half, dtype=t.dtype, device=t.device) / half
    )
    args = t[..., None] * freqs * 1000.0
    emb = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
    if dim % 2:
        emb = torch.cat([emb, torch.zeros_like(emb[..., :1])], dim=-1)
    return emb


def rbf(dist: torch.Tensor, n_bins: int = 16, d_min: float = 2.0, d_max: float = 32.0) -> torch.Tensor:
    """Expand distances onto a Gaussian radial basis: ``(..., n_bins)``.

    A smooth basis rather than one-hot bins, so the features are differentiable
    with respect to the coordinates the model is generating.
    """
    centres = torch.linspace(d_min, d_max, n_bins, device=dist.device, dtype=dist.dtype)
    width = (d_max - d_min) / n_bins
    return torch.exp(-(((dist[..., None] - centres) / width) ** 2))


class FeatureEmbedder(nn.Module):
    """Builds the single and pair representations.

    Every feature here is invariant to rigid motion: residue identities,
    segment labels, relative sequence positions, bond flags, the diffusion
    time, and inter-residue *distances*. Nothing carries an absolute
    orientation or position, which is why the output can be made equivariant
    so cheaply.
    """

    def __init__(self, c_s: int = 128, c_z: int = 64, n_rbf: int = 16):
        super().__init__()
        self.restype_emb = nn.Embedding(VOCAB_SIZE, c_s)
        self.segment_emb = nn.Embedding(N_SEGMENTS, c_s)
        self.design_emb = nn.Embedding(2, c_s)
        self.time_proj = nn.Sequential(nn.Linear(c_s, c_s), nn.SiLU(), nn.Linear(c_s, c_s))
        self.single_norm = nn.LayerNorm(c_s)
        self.c_s = c_s
        self.n_rbf = n_rbf

        # relative position bins: [-32, 32] clipped, plus one "different segment" bin
        self.relpos_emb = nn.Embedding(2 * MAX_RELATIVE_POSITION + 2, c_z)
        n_pair_feats = n_rbf + 4
        self.pair_proj = nn.Linear(n_pair_feats, c_z)
        self.pair_norm = nn.LayerNorm(c_z)

    def forward(
        self,
        restype: torch.Tensor,  # (B, L) masked identities
        segment: torch.Tensor,
        resindex: torch.Tensor,
        design_mask: torch.Tensor,
        bonded_to_prev: torch.Tensor,
        pad_mask: torch.Tensor,
        frames: Rigid,
        t: torch.Tensor,  # (B,)
    ) -> tuple[torch.Tensor, torch.Tensor]:
        B, L = restype.shape

        s = (
            self.restype_emb(restype)
            + self.segment_emb(segment)
            + self.design_emb(design_mask.long())
        )
        s = s + self.time_proj(timestep_embedding(t, self.c_s))[:, None, :]
        s = self.single_norm(s) * pad_mask[..., None]

        same_segment = segment[:, :, None] == segment[:, None, :]
        rel = (resindex[:, :, None] - resindex[:, None, :]).clamp(
            -MAX_RELATIVE_POSITION, MAX_RELATIVE_POSITION
        ) + MAX_RELATIVE_POSITION
        rel = torch.where(same_segment, rel, torch.full_like(rel, 2 * MAX_RELATIVE_POSITION + 1))
        z = self.relpos_emb(rel)

        dist = torch.cdist(frames.trans, frames.trans)  # CA-CA, invariant

        # Pairwise role flags: both residues designed, or exactly one. The
        # second tells the model which pairs are loop-to-context, which are the
        # pairs that carry the conditioning signal.
        di = design_mask[:, :, None]
        dj = design_mask[:, None, :]
        both_design = (di & dj).to(s.dtype)
        one_design = (di ^ dj).to(s.dtype)
        is_bond = (bonded_to_prev[:, :, None] & (rel == MAX_RELATIVE_POSITION + 1)).to(s.dtype)

        pair_feats = torch.cat(
            [
                rbf(dist, self.n_rbf),
                same_segment.to(s.dtype)[..., None],
                is_bond[..., None],
                both_design[..., None],
                one_design[..., None],
            ],
            dim=-1,
        )
        z = self.pair_norm(z + self.pair_proj(pair_feats))
        z = z * (pad_mask[:, :, None] & pad_mask[:, None, :])[..., None]
        return s, z


class Transition(nn.Module):
    """Position-wise feed-forward block."""

    def __init__(self, c: int, expansion: int = 2):
        super().__init__()
        self.norm = nn.LayerNorm(c)
        self.net = nn.Sequential(
            nn.Linear(c, c * expansion), nn.SiLU(), nn.Linear(c * expansion, c)
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, s: torch.Tensor) -> torch.Tensor:
        return s + self.net(self.norm(s))


class StructureDenoiser(nn.Module):
    """Predicts a rigid velocity field on the designed residues."""

    def __init__(
        self,
        c_s: int = 128,
        c_z: int = 64,
        n_blocks: int = 4,
        n_heads: int = 4,
        c_head: int = 16,
        n_query_points: int = 4,
        n_value_points: int = 4,
        n_rbf: int = 16,
    ):
        super().__init__()
        self.embedder = FeatureEmbedder(c_s, c_z, n_rbf)
        self.ipa_norms = nn.ModuleList(nn.LayerNorm(c_s) for _ in range(n_blocks))
        self.ipa_blocks = nn.ModuleList(
            InvariantPointAttention(c_s, c_z, n_heads, c_head, n_query_points, n_value_points)
            for _ in range(n_blocks)
        )
        self.transitions = nn.ModuleList(Transition(c_s) for _ in range(n_blocks))
        self.out_norm = nn.LayerNorm(c_s)
        self.to_velocity = nn.Linear(c_s, 6)
        # Start as the zero vector field: the first training steps then move
        # frames hardly at all, instead of scrambling them.
        nn.init.zeros_(self.to_velocity.weight)
        nn.init.zeros_(self.to_velocity.bias)

    def forward(
        self,
        frames: Rigid,
        restype: torch.Tensor,
        segment: torch.Tensor,
        resindex: torch.Tensor,
        design_mask: torch.Tensor,
        bonded_to_prev: torch.Tensor,
        pad_mask: torch.Tensor,
        t: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Returns ``(rot_tangent, trans_velocity, single_rep)``.

        ``rot_tangent`` is a body-frame axis-angle vector; ``trans_velocity``
        is in global coordinates. Both are zero at non-design positions.
        """
        s, z = self.embedder(
            restype, segment, resindex, design_mask, bonded_to_prev, pad_mask, frames, t
        )
        for norm, ipa, transition in zip(self.ipa_norms, self.ipa_blocks, self.transitions):
            s = s + ipa(norm(s), z, frames, pad_mask)
            s = transition(s) * pad_mask[..., None]

        velocity = self.to_velocity(self.out_norm(s))
        rot_tangent, trans_local = velocity[..., :3], velocity[..., 3:]

        # Local -> global for the translation. The rotation tangent is already
        # body-frame, which is invariant, so it is used as predicted.
        trans_velocity = (frames.rot @ trans_local[..., None]).squeeze(-1)

        active = (design_mask & pad_mask)[..., None]
        return rot_tangent * active, trans_velocity * active, s
