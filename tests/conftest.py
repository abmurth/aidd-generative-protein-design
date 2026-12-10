"""Shared fixtures: synthetic batches that look like real ones.

Synthetic rather than cached-real data on purpose. These tests check
mathematical properties -- equivariance, causality, masking -- which hold for
any input, so they should not depend on a downloaded structure being present.
Tests that need real parsing are marked ``network`` and skipped by default.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from aidd.data.dataset import SEG_EPITOPE, SEG_HEAVY, SEG_LIGHT, Batch
from aidd.data.pdb import RESTYPE_TO_IDX
from aidd.geometry import Rigid, backbone_from_frames, frames_from_backbone


def make_batch(
    B: int = 2,
    lengths: tuple[int, ...] = (40, 34),
    loop: tuple[int, int] = (12, 20),
    dtype: torch.dtype = torch.float64,
    seed: int = 0,
) -> Batch:
    """A batch with plausible geometry, segments, padding and a design region.

    Frames come from idealised backbone atoms laid along a wandering path, so
    consecutive CA atoms sit ~3.8 A apart as in a real chain. Random frames
    would give a 'protein' with 40 A bond lengths, which hides bugs in any
    distance-dependent feature.
    """
    assert len(lengths) == B
    g = torch.Generator().manual_seed(seed)
    L = max(lengths)

    rot = torch.eye(3, dtype=dtype).expand(B, L, 3, 3).clone()
    trans = torch.zeros(B, L, 3, dtype=dtype)
    restype = torch.zeros(B, L, dtype=torch.long)
    segment = torch.zeros(B, L, dtype=torch.long)
    resindex = torch.zeros(B, L, dtype=torch.long)
    design_mask = torch.zeros(B, L, dtype=torch.bool)
    bonded = torch.zeros(B, L, dtype=torch.bool)
    pad_mask = torch.zeros(B, L, dtype=torch.bool)

    for b, n in enumerate(lengths):
        # A self-avoiding-ish random walk at peptide spacing.
        steps = torch.randn(n, 3, generator=g, dtype=dtype)
        steps = steps / steps.norm(dim=-1, keepdim=True) * 3.8
        ca = torch.cumsum(steps, dim=0)
        ca = ca - ca.mean(0, keepdim=True)
        # Build frames by placing ideal atoms around each CA with a random
        # orientation, then re-deriving the frame -- a round trip that
        # guarantees the frames are valid SO(3) elements.
        orient = Rigid.random((n,), trans_scale=0.0, dtype=dtype, generator=g)
        atoms = backbone_from_frames(Rigid(orient.rot, ca))
        f = frames_from_backbone(atoms[..., 0, :], atoms[..., 1, :], atoms[..., 2, :])

        rot[b, :n] = f.rot
        trans[b, :n] = f.trans
        restype[b, :n] = torch.randint(0, len(RESTYPE_TO_IDX), (n,), generator=g)
        resindex[b, :n] = torch.arange(n)
        pad_mask[b, :n] = True
        bonded[b, 1:n] = True

        lo, hi = loop
        hi = min(hi, n - 2)
        design_mask[b, lo:hi] = True

        # heavy ... light ... epitope, with the loop inside the heavy segment.
        n_heavy = min(n, hi + 6)
        n_light = min(n, n_heavy + 6)
        segment[b, :n_heavy] = SEG_HEAVY
        segment[b, n_heavy:n_light] = SEG_LIGHT
        segment[b, n_light:n] = SEG_EPITOPE
        bonded[b, n_heavy] = False
        bonded[b, n_light:n] = False

    return Batch(
        pdb_ids=[f"TST{b}" for b in range(B)],
        frames=Rigid(rot, trans),
        restype=restype,
        segment=segment,
        resindex=resindex,
        design_mask=design_mask,
        bonded_to_prev=bonded,
        pad_mask=pad_mask,
        h3_seqs=["ARDYW"[: int(design_mask[b].sum())] for b in range(B)],
    )


@pytest.fixture
def batch() -> Batch:
    return make_batch()


@pytest.fixture
def rigid_motion():
    """A random global rotation + translation, in float64."""
    from aidd.geometry import random_rotation

    g = torch.Generator().manual_seed(7)
    return Rigid(
        random_rotation((), dtype=torch.float64, generator=g),
        torch.randn(3, generator=g, dtype=torch.float64) * 12.0,
    )


def apply_motion(batch: Batch, motion: Rigid) -> Batch:
    """Move an entire complex rigidly, frames and all."""
    moved = Rigid(
        motion.rot @ batch.frames.rot,
        (batch.frames.trans @ motion.rot.transpose(-1, -2)) + motion.trans,
    )
    return Batch(
        pdb_ids=batch.pdb_ids,
        frames=moved,
        restype=batch.restype,
        segment=batch.segment,
        resindex=batch.resindex,
        design_mask=batch.design_mask,
        bonded_to_prev=batch.bonded_to_prev,
        pad_mask=batch.pad_mask,
        h3_seqs=batch.h3_seqs,
    )


def assert_no_nans(*tensors: torch.Tensor) -> None:
    for i, t in enumerate(tensors):
        assert torch.isfinite(t).all(), f"tensor {i} has non-finite values"
