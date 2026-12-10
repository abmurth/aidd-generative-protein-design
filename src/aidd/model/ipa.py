"""Invariant point attention.

The idea, in one line: let each residue emit query and key *points* in its own
local frame, push them into global coordinates, and attend on the squared
distances between them.

Why that is the right primitive. Distances between global points are unchanged
by any rigid motion of the whole complex, so the attention weights -- and hence
every feature the network computes -- are invariant. But the points themselves
are placed in local frames, so a residue can ask a genuinely geometric
question ("is there a backbone 5 A off my carbonyl side?") that a
distance-matrix-only network cannot. Invariance comes from the construction
rather than from data augmentation, which means it holds exactly, for every
input, including ones unlike the training set.

Simplified from the AlphaFold 2 structure module: no side-chain torsions, no
triangle updates on the pair representation.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..geometry import Rigid


class InvariantPointAttention(nn.Module):
    """Attention over residues, biased by geometry and invariant to rigid motion."""

    def __init__(
        self,
        c_s: int,
        c_z: int,
        n_heads: int = 4,
        c_head: int = 16,
        n_query_points: int = 4,
        n_value_points: int = 4,
    ):
        super().__init__()
        self.n_heads = n_heads
        self.c_head = c_head
        self.n_qp = n_query_points
        self.n_vp = n_value_points

        self.to_q = nn.Linear(c_s, n_heads * c_head, bias=False)
        self.to_k = nn.Linear(c_s, n_heads * c_head, bias=False)
        self.to_v = nn.Linear(c_s, n_heads * c_head, bias=False)
        self.to_qp = nn.Linear(c_s, n_heads * n_query_points * 3, bias=False)
        self.to_kp = nn.Linear(c_s, n_heads * n_query_points * 3, bias=False)
        self.to_vp = nn.Linear(c_s, n_heads * n_value_points * 3, bias=False)
        self.pair_bias = nn.Linear(c_z, n_heads, bias=False)

        # One learnable weight per head, kept positive by softplus, controlling
        # how much that head cares about geometry versus content.
        self.head_weight = nn.Parameter(torch.zeros(n_heads))

        out_dim = n_heads * (c_head + c_z + n_value_points * 4)
        self.to_out = nn.Linear(out_dim, c_s)
        nn.init.zeros_(self.to_out.weight)
        nn.init.zeros_(self.to_out.bias)

        # AF2's normalisers: scale each of the three logit terms so none
        # dominates at initialisation.
        self.scalar_scale = 1.0 / math.sqrt(c_head)
        self.point_scale = math.sqrt(2.0 / (9.0 * n_query_points))
        self.term_scale = math.sqrt(1.0 / 3.0)

    def forward(
        self,
        s: torch.Tensor,  # (B, L, c_s)
        z: torch.Tensor,  # (B, L, L, c_z)
        frames: Rigid,  # (B, L)
        mask: torch.Tensor,  # (B, L) bool
    ) -> torch.Tensor:
        B, L, _ = s.shape
        H, P, V = self.n_heads, self.n_qp, self.n_vp

        q = self.to_q(s).view(B, L, H, self.c_head)
        k = self.to_k(s).view(B, L, H, self.c_head)
        v = self.to_v(s).view(B, L, H, self.c_head)

        # Local points -> global. frames.apply expects (..., P, 3) per residue.
        qp = frames.apply(self.to_qp(s).view(B, L, H * P, 3)).view(B, L, H, P, 3)
        kp = frames.apply(self.to_kp(s).view(B, L, H * P, 3)).view(B, L, H, P, 3)
        vp = frames.apply(self.to_vp(s).view(B, L, H * V, 3)).view(B, L, H, V, 3)

        # Content term: (B, H, L, L)
        logits = torch.einsum("bihc,bjhc->bhij", q, k) * self.scalar_scale

        # Geometry term: squared distance between every query and key point.
        sq_dist = ((qp[:, :, None] - kp[:, None, :]) ** 2).sum(-1).sum(-1)  # (B,L,L,H)
        gamma = F.softplus(self.head_weight).view(1, H, 1, 1)
        logits = logits - 0.5 * gamma * self.point_scale * sq_dist.permute(0, 3, 1, 2)

        # Pair term.
        logits = logits + self.pair_bias(z).permute(0, 3, 1, 2)
        logits = logits * self.term_scale

        logits = logits.masked_fill(~mask[:, None, None, :], float("-inf"))
        attn = torch.softmax(logits, dim=-1)
        # A fully masked row (padding) softmaxes to NaN; zero it instead.
        attn = torch.nan_to_num(attn, nan=0.0)

        out_scalar = torch.einsum("bhij,bjhc->bihc", attn, v).reshape(B, L, H * self.c_head)
        out_pair = torch.einsum("bhij,bijc->bihc", attn, z).reshape(B, L, H * z.shape[-1])

        # Aggregate value points in global coordinates, then pull them back into
        # each residue's own frame. That final step is what makes the output
        # invariant rather than merely equivariant.
        out_points_global = torch.einsum("bhij,bjhvp->bihvp", attn, vp)
        out_points_local = frames.apply_inverse(
            out_points_global.reshape(B, L, H * V, 3)
        ).view(B, L, H, V, 3)
        # sqrt(x^2 + eps) rather than .norm(): the derivative of a norm is
        # undefined at zero, and zero-length output points are reachable.
        point_norms = torch.sqrt((out_points_local**2).sum(-1) + 1e-8)  # (B, L, H, V)

        out = torch.cat(
            [
                out_scalar,
                out_pair,
                out_points_local.reshape(B, L, H * V * 3),
                point_norms.reshape(B, L, H * V),
            ],
            dim=-1,
        )
        return self.to_out(out) * mask[..., None]
