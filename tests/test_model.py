"""Tests for the network and the generative processes.

The headline test is equivariance. A structure-based generative model that is
not equivariant will still train and still report a falling loss -- it just
wastes its capacity learning that the laws of geometry are the same in every
orientation, and generalises badly to orientations it did not see. Checking it
numerically is the only way to know the wiring is right, because no training
curve distinguishes the two cases.
"""

from __future__ import annotations

import pytest
import torch

from aidd.data.pdb import MASK_TOKEN
from aidd.geometry import Rigid, rotation_angle
from aidd.model import (
    DiffusionConfig,
    FlowConfig,
    FlowMatcher,
    FrameDiffusion,
    InverseFoldingHead,
    StructureDenoiser,
    interpolate,
    sample_prior,
)

from .conftest import apply_motion, assert_no_nans, make_batch

SMALL = dict(c_s=32, c_z=16, n_blocks=2, n_heads=2, c_head=8, n_query_points=2, n_value_points=2)


def _denoiser(dtype=torch.float64, seed: int = 0) -> StructureDenoiser:
    torch.manual_seed(seed)
    model = StructureDenoiser(**SMALL).to(dtype)
    # The output layer is zero-initialised by design, which would make every
    # equivariance test pass trivially. Give it real weights.
    torch.nn.init.normal_(model.to_velocity.weight, std=0.1)
    torch.nn.init.normal_(model.to_velocity.bias, std=0.1)
    for ipa in model.ipa_blocks:
        torch.nn.init.normal_(ipa.to_out.weight, std=0.05)
    return model


def _forward(model, batch, t=None):
    t = torch.full((len(batch),), 0.4, dtype=batch.frames.dtype) if t is None else t
    return model(
        batch.frames,
        batch.masked_restype(),
        batch.segment,
        batch.resindex,
        batch.design_mask,
        batch.bonded_to_prev,
        batch.pad_mask,
        t,
    )


# --- equivariance -------------------------------------------------------
def test_denoiser_is_equivariant_to_rigid_motion(batch, rigid_motion):
    """Rotate the complex: the rotation tangent is unchanged, the translation
    velocity rotates with it, and nothing depends on where the complex sits."""
    model = _denoiser()
    rot_a, trans_a, s_a = _forward(model, batch)
    rot_b, trans_b, s_b = _forward(model, apply_motion(batch, rigid_motion))

    assert_no_nans(rot_a, trans_a, rot_b, trans_b)
    # Body-frame rotation tangents are invariant.
    assert torch.allclose(rot_a, rot_b, atol=1e-9)
    # Translation velocity is a vector: it rotates, and does NOT translate.
    expected = trans_a @ rigid_motion.rot.transpose(-1, -2)
    assert torch.allclose(expected, trans_b, atol=1e-8)
    # Internal features are fully invariant.
    assert torch.allclose(s_a, s_b, atol=1e-9)


def test_denoiser_invariant_to_pure_translation(batch):
    model = _denoiser()
    shift = Rigid(torch.eye(3, dtype=torch.float64), torch.tensor([30.0, -11.0, 4.0], dtype=torch.float64))
    rot_a, trans_a, _ = _forward(model, batch)
    rot_b, trans_b, _ = _forward(model, apply_motion(batch, shift))
    assert torch.allclose(rot_a, rot_b, atol=1e-9)
    assert torch.allclose(trans_a, trans_b, atol=1e-9)


def test_equivariance_holds_for_many_random_motions(batch):
    """Not a lucky rotation: check a spread of them, including near-pi ones."""
    model = _denoiser()
    rot_a, trans_a, _ = _forward(model, batch)
    from aidd.geometry import random_rotation

    g = torch.Generator().manual_seed(11)
    # The tolerance has to scale with the input coordinates, not be a fixed
    # number. Moving the complex 50 A from the origin means the pairwise
    # distance features are computed as differences of large numbers, which
    # costs float64 digits in proportion to that offset. Exact equivariance is
    # a property of the arithmetic, so what we can demand is that the error
    # stay at the level of machine epsilon times the coordinate scale -- and
    # crucially, that it not grow with the number of layers or with the angle.
    worst = 0.0
    coord_scale = 1.0
    for _ in range(8):
        motion = Rigid(
            random_rotation((), dtype=torch.float64, generator=g),
            torch.randn(3, generator=g, dtype=torch.float64) * 50,
        )
        moved = apply_motion(batch, motion)
        coord_scale = max(coord_scale, moved.frames.trans.abs().max().item())
        rot_b, trans_b, _ = _forward(model, moved)
        worst = max(
            worst,
            (rot_a - rot_b).abs().max().item(),
            (trans_a @ motion.rot.transpose(-1, -2) - trans_b).abs().max().item(),
        )
    relative = worst / coord_scale
    assert relative < 1e-9, f"worst equivariance error {worst:.2e} at scale {coord_scale:.1f} A"


def test_padding_does_not_affect_real_residues():
    """Extra padded positions must not leak into the real ones' predictions."""
    model = _denoiser()
    short = make_batch(B=1, lengths=(30,), loop=(10, 16))
    padded = make_batch(B=2, lengths=(30, 44), loop=(10, 16))

    rot_a, trans_a, _ = _forward(model, short)
    rot_b, trans_b, _ = _forward(model, padded)
    n = 30
    assert torch.allclose(rot_a[0, :n], rot_b[0, :n], atol=1e-9)
    assert torch.allclose(trans_a[0, :n], trans_b[0, :n], atol=1e-9)


def test_predictions_are_zero_outside_the_design_region(batch):
    model = _denoiser()
    rot, trans, _ = _forward(model, batch)
    off = ~batch.design_mask
    assert rot[off].abs().max() == 0.0
    assert trans[off].abs().max() == 0.0


def test_masked_identities_are_actually_hidden(batch):
    """Changing the true loop sequence must not change the structure prediction."""
    model = _denoiser()
    rot_a, trans_a, _ = _forward(model, batch)

    scrambled = make_batch()
    scrambled.restype[scrambled.design_mask] = (
        scrambled.restype[scrambled.design_mask] + 7
    ) % 20
    rot_b, trans_b, _ = _forward(model, scrambled)
    assert torch.allclose(rot_a, rot_b, atol=1e-12)
    assert torch.allclose(trans_a, trans_b, atol=1e-12)
    assert (batch.masked_restype()[batch.design_mask] == MASK_TOKEN).all()


# --- flow matching ------------------------------------------------------
def test_interpolate_hits_both_endpoints(batch):
    cfg = FlowConfig()
    g = torch.Generator().manual_seed(3)
    f0 = sample_prior(batch, cfg, g)
    zeros = torch.zeros(len(batch), dtype=torch.float64)
    ones = torch.ones(len(batch), dtype=torch.float64)

    at0 = interpolate(f0, batch.frames, zeros)
    at1 = interpolate(f0, batch.frames, ones)
    assert torch.allclose(at0.rot, f0.rot, atol=1e-9)
    assert torch.allclose(at0.trans, f0.trans, atol=1e-9)
    assert torch.allclose(at1.rot, batch.frames.rot, atol=1e-9)
    assert torch.allclose(at1.trans, batch.frames.trans, atol=1e-9)


def test_prior_leaves_context_frames_untouched(batch):
    f0 = sample_prior(batch, FlowConfig(), torch.Generator().manual_seed(1))
    ctx = ~batch.design_mask
    assert torch.allclose(f0.rot[ctx], batch.frames.rot[ctx])
    assert torch.allclose(f0.trans[ctx], batch.frames.trans[ctx])


def test_prior_rotations_are_uniform_not_identity(batch):
    f0 = sample_prior(batch, FlowConfig(), torch.Generator().manual_seed(2))
    angles = rotation_angle(f0.rot[batch.design_mask])
    # Haar-uniform rotations have mean angle ~ pi/2 + 1/pi ~ 1.89 rad.
    assert 1.2 < angles.mean().item() < 2.6


def test_flow_loss_is_finite_and_differentiable(batch):
    model = _denoiser()
    out = FlowMatcher().loss(model, batch, torch.Generator().manual_seed(5))
    assert_no_nans(out["loss"])
    out["loss"].backward()
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    assert grads, "no parameter received a gradient"
    for g in grads:
        assert torch.isfinite(g).all()


def test_flow_loss_reports_both_geometric_terms(batch):
    out = FlowMatcher().loss(_denoiser(), batch, torch.Generator().manual_seed(6))
    assert {"loss", "rot_loss", "trans_loss"} <= set(out)
    assert out["rot_loss"] > 0 and out["trans_loss"] > 0


def test_flow_sampling_produces_valid_frames_and_keeps_context(batch):
    model = _denoiser()
    frames = FlowMatcher().sample(model, batch, n_steps=5, generator=torch.Generator().manual_seed(8))

    eye = torch.eye(3, dtype=torch.float64).expand_as(frames.rot)
    assert torch.allclose(frames.rot @ frames.rot.transpose(-1, -2), eye, atol=1e-8)
    assert torch.linalg.det(frames.rot).gt(0).all()
    assert_no_nans(frames.trans)

    ctx = ~batch.design_mask
    assert torch.allclose(frames.rot[ctx], batch.frames.rot[ctx], atol=1e-10)
    assert torch.allclose(frames.trans[ctx], batch.frames.trans[ctx], atol=1e-10)


def test_sampling_is_equivariant(batch, rigid_motion):
    """The whole sampler, not just one forward pass, respects the symmetry.

    This is the property that makes the model's equivariance useful rather than
    decorative: a design must not depend on how the input happened to be
    oriented in its PDB file. The starting frames are supplied explicitly and
    rotated along with the input, so both runs integrate the same trajectory
    expressed in two different coordinate systems.
    """
    model = _denoiser()
    fm = FlowMatcher()

    start = sample_prior(batch, fm.cfg, torch.Generator().manual_seed(4))
    moved_batch = apply_motion(batch, rigid_motion)
    moved_start = Rigid(
        rigid_motion.rot @ start.rot,
        start.trans @ rigid_motion.rot.transpose(-1, -2) + rigid_motion.trans,
    )

    a = fm.sample(model, batch, n_steps=5, init_frames=start)
    b = fm.sample(model, moved_batch, n_steps=5, init_frames=moved_start)

    expected_trans = a.trans @ rigid_motion.rot.transpose(-1, -2) + rigid_motion.trans
    expected_rot = rigid_motion.rot @ a.rot
    scale = max(a.trans.abs().max().item(), 1.0)
    assert (b.trans - expected_trans).abs().max().item() / scale < 1e-9
    assert torch.allclose(b.rot, expected_rot, atol=1e-8)


def test_flow_trajectory_is_returned_with_every_step(batch):
    frames, traj = FlowMatcher().sample(
        _denoiser(), batch, n_steps=6, return_trajectory=True,
        generator=torch.Generator().manual_seed(9),
    )
    assert len(traj) == 7
    assert torch.allclose(traj[-1].trans, frames.trans)


# --- diffusion ablation -------------------------------------------------
def test_diffusion_corruption_increases_with_noise_level(batch):
    """Less signal at small t means frames further from the data."""
    diff = FrameDiffusion(DiffusionConfig())
    g = torch.Generator().manual_seed(12)
    distances = []
    for t_val in (0.9, 0.5, 0.05):
        t = torch.full((len(batch),), t_val, dtype=torch.float64)
        noised = diff.corrupt(batch, t, g)
        d = (noised.trans - batch.frames.trans)[batch.design_mask].norm(dim=-1).mean()
        distances.append(d.item())
    assert distances[0] < distances[1] < distances[2], distances


def test_diffusion_corruption_keeps_context_and_valid_rotations(batch):
    diff = FrameDiffusion(DiffusionConfig())
    t = torch.full((len(batch),), 0.3, dtype=torch.float64)
    noised = diff.corrupt(batch, t, torch.Generator().manual_seed(13))
    ctx = ~batch.design_mask
    assert torch.allclose(noised.trans[ctx], batch.frames.trans[ctx])
    eye = torch.eye(3, dtype=torch.float64).expand_as(noised.rot)
    assert torch.allclose(noised.rot @ noised.rot.transpose(-1, -2), eye, atol=1e-8)


def test_diffusion_loss_and_sampling_run(batch):
    model = _denoiser()
    diff = FrameDiffusion(DiffusionConfig())
    out = diff.loss(model, batch, torch.Generator().manual_seed(14))
    assert_no_nans(out["loss"])
    frames = diff.sample(model, batch, n_steps=4, generator=torch.Generator().manual_seed(15))
    eye = torch.eye(3, dtype=torch.float64).expand_as(frames.rot)
    assert torch.allclose(frames.rot @ frames.rot.transpose(-1, -2), eye, atol=1e-8)
    assert_no_nans(frames.trans)


# --- inverse folding ----------------------------------------------------
def _ifold(dtype=torch.float64) -> InverseFoldingHead:
    torch.manual_seed(0)
    return InverseFoldingHead(
        c_s=32, c_z=16, n_blocks=2, n_heads=2, c_head=8, n_points=2, n_decoder_layers=1
    ).to(dtype)


def test_inverse_folding_trains(batch):
    head = _ifold()
    out = head(batch.frames, batch)
    assert_no_nans(out["loss"])
    out["loss"].backward()
    assert any(p.grad is not None and torch.isfinite(p.grad).all() for p in head.parameters())
    assert 0.0 <= out["recovery"] <= 1.0
    assert out["perplexity"] > 1.0


def test_inverse_folding_is_equivariant(batch, rigid_motion):
    """Sequence prediction cannot depend on the structure's orientation."""
    head = _ifold()
    a = head.encode(batch.frames, batch)
    moved = apply_motion(batch, rigid_motion)
    b = head.encode(moved.frames, moved)
    assert torch.allclose(a, b, atol=1e-9)


def test_inverse_folding_decoder_is_causal(batch):
    """Logits at position k must not see the residue at position k or later.

    In eval mode: dropout is stochastic, so two training-mode forward passes
    differ for reasons that have nothing to do with causality.
    """
    head = _ifold()
    head.eval()
    s = head.encode(batch.frames, batch)
    from aidd.model.inverse_folding import gather_design

    K = int(batch.design_mask.sum(1).max().item())
    feats, _ = gather_design(s, batch.design_mask, K)

    prev = torch.randint(0, 20, (len(batch), K))
    base = head._decode(feats, prev)

    altered = prev.clone()
    altered[:, K - 1] = (altered[:, K - 1] + 5) % 20
    changed = head._decode(feats, altered)
    # Changing the last input token may only change the last position's logits.
    assert torch.allclose(base[:, : K - 1], changed[:, : K - 1], atol=1e-10)
    assert not torch.allclose(base[:, K - 1], changed[:, K - 1], atol=1e-10)


def test_inverse_folding_generate_shapes(batch):
    head = _ifold()
    tokens, valid = head.generate(
        batch.frames, batch, temperature=0.5, generator=torch.Generator().manual_seed(2)
    )
    K = int(batch.design_mask.sum(1).max().item())
    assert tokens.shape == (len(batch), K)
    assert valid.shape == (len(batch), K)
    assert tokens[valid].max() < 21 and tokens[valid].min() >= 0


def test_inverse_folding_greedy_is_deterministic(batch):
    head = _ifold()
    a, _ = head.generate(batch.frames, batch, temperature=0.0)
    b, _ = head.generate(batch.frames, batch, temperature=0.0)
    assert torch.equal(a, b)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_models_run_in_both_precisions(dtype):
    b = make_batch(dtype=dtype)
    model = _denoiser(dtype=dtype)
    rot, trans, _ = _forward(model, b)
    assert rot.dtype == dtype and trans.dtype == dtype
    assert_no_nans(rot, trans)
