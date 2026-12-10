"""Tests for the rotation/frame layer.

These are the tests that actually catch bugs in geometric deep learning. A
sign error in a log map or a transposed rotation will still train, still show a
falling loss curve, and still produce garbage structures. The failures are
silent, so they have to be caught here rather than by looking at samples.
"""

import math

import pytest
import torch

from aidd.geometry import (
    Rigid,
    backbone_from_frames,
    exp_map,
    frames_from_backbone,
    geodesic_interpolate,
    ideal_cb,
    igso3_sample,
    igso3_sample_angle,
    log_map,
    project_to_so3,
    random_rotation,
    rotation_angle,
    tangent_to,
)

torch.manual_seed(0)


# --- SO(3) basics -------------------------------------------------------
def test_random_rotation_is_valid_so3():
    R = random_rotation((64,), dtype=torch.float64)
    eye = torch.eye(3, dtype=torch.float64).expand_as(R)
    assert torch.allclose(R @ R.transpose(-1, -2), eye, atol=1e-10)
    assert torch.allclose(torch.linalg.det(R), torch.ones(64, dtype=torch.float64))


def test_exp_log_round_trip():
    v = torch.randn(256, 3, dtype=torch.float64)
    v = v / v.norm(dim=-1, keepdim=True) * torch.rand(256, 1, dtype=torch.float64) * 3.0
    assert torch.allclose(log_map(exp_map(v)), v, atol=1e-9)


def test_log_exp_round_trip():
    R = random_rotation((256,), dtype=torch.float64)
    assert torch.allclose(exp_map(log_map(R)), R, atol=1e-9)


def test_exp_map_at_zero_is_identity_with_finite_gradient():
    v = torch.zeros(1, 3, dtype=torch.float64, requires_grad=True)
    R = exp_map(v)
    assert torch.allclose(R, torch.eye(3, dtype=torch.float64)[None], atol=1e-12)
    R.sum().backward()
    assert torch.isfinite(v.grad).all()


def test_log_map_near_pi_is_finite_and_round_trips():
    """theta ~ pi is where the naive formula divides by zero."""
    axis = torch.randn(32, 3, dtype=torch.float64)
    axis = axis / axis.norm(dim=-1, keepdim=True)
    for theta in (math.pi, math.pi - 1e-9, math.pi - 1e-5):
        R = exp_map(axis * theta)
        v = log_map(R)
        assert torch.isfinite(v).all()
        assert torch.allclose(v.norm(dim=-1), torch.full((32,), theta, dtype=torch.float64), atol=1e-5)
        # The axis sign is ambiguous at pi, so compare the rotations, not the vectors.
        assert torch.allclose(exp_map(v), R, atol=1e-6)


def test_log_map_small_angle_matches_series():
    axis = torch.tensor([[0.0, 0.0, 1.0]], dtype=torch.float64)
    theta = 1e-8
    v = log_map(exp_map(axis * theta))
    assert torch.allclose(v, axis * theta, atol=1e-15)


def test_rotation_angle_matches_construction():
    axis = torch.randn(32, 3, dtype=torch.float64)
    axis = axis / axis.norm(dim=-1, keepdim=True)
    theta = torch.rand(32, dtype=torch.float64) * math.pi
    assert torch.allclose(rotation_angle(exp_map(axis * theta[:, None])), theta, atol=1e-10)


def test_tangent_to_moves_exactly_to_target():
    R0 = random_rotation((32,), dtype=torch.float64)
    R1 = random_rotation((32,), dtype=torch.float64)
    assert torch.allclose(R0 @ exp_map(tangent_to(R0, R1)), R1, atol=1e-9)


# --- geodesics ----------------------------------------------------------
def test_geodesic_endpoints():
    R0 = random_rotation((16,), dtype=torch.float64)
    R1 = random_rotation((16,), dtype=torch.float64)
    assert torch.allclose(geodesic_interpolate(R0, R1, 0.0), R0, atol=1e-9)
    assert torch.allclose(geodesic_interpolate(R0, R1, 1.0), R1, atol=1e-9)


def test_geodesic_has_constant_speed():
    """Distance travelled should be linear in t -- that is what makes it a geodesic."""
    R0 = random_rotation((8,), dtype=torch.float64)
    R1 = random_rotation((8,), dtype=torch.float64)
    total = rotation_angle(R0.transpose(-1, -2) @ R1)
    for t in (0.25, 0.5, 0.75):
        Rt = geodesic_interpolate(R0, R1, t)
        travelled = rotation_angle(R0.transpose(-1, -2) @ Rt)
        assert torch.allclose(travelled, total * t, atol=1e-9)


def test_geodesic_accepts_per_example_t():
    R0 = random_rotation((4, 7), dtype=torch.float64)
    R1 = random_rotation((4, 7), dtype=torch.float64)
    t = torch.rand(4, dtype=torch.float64)
    Rt = geodesic_interpolate(R0, R1, t)
    travelled = rotation_angle(R0.transpose(-1, -2) @ Rt)
    total = rotation_angle(R0.transpose(-1, -2) @ R1)
    assert torch.allclose(travelled, total * t[:, None], atol=1e-9)


def test_geodesic_is_equivariant():
    """Rotating both endpoints rotates the whole path."""
    G = random_rotation((), dtype=torch.float64)
    R0 = random_rotation((16,), dtype=torch.float64)
    R1 = random_rotation((16,), dtype=torch.float64)
    lhs = geodesic_interpolate(G @ R0, G @ R1, 0.3)
    rhs = G @ geodesic_interpolate(R0, R1, 0.3)
    assert torch.allclose(lhs, rhs, atol=1e-9)


def test_project_to_so3_recovers_perturbed_rotation():
    R = random_rotation((16,), dtype=torch.float64)
    noisy = R + 0.01 * torch.randn_like(R)
    P = project_to_so3(noisy)
    eye = torch.eye(3, dtype=torch.float64).expand_as(P)
    assert torch.allclose(P @ P.transpose(-1, -2), eye, atol=1e-10)
    assert torch.linalg.det(P).gt(0).all()
    assert rotation_angle(R.transpose(-1, -2) @ P).max() < 0.05


def test_project_to_so3_never_returns_a_reflection():
    R = random_rotation((8,), dtype=torch.float64)
    reflected = R.clone()
    reflected[..., 0] *= -1.0
    P = project_to_so3(reflected)
    assert torch.linalg.det(P).gt(0).all()


# --- IGSO(3) ------------------------------------------------------------
@pytest.mark.parametrize("sigma", [0.1, 0.5, 1.5])
def test_igso3_samples_are_rotations_and_scale_with_sigma(sigma):
    R = igso3_sample(sigma, (512,))
    eye = torch.eye(3).expand_as(R)
    assert torch.allclose(R @ R.transpose(-1, -2), eye, atol=1e-5)
    mean_angle = rotation_angle(R).mean().item()
    assert 0.0 < mean_angle < math.pi


def test_igso3_is_monotone_in_sigma():
    angles = [rotation_angle(igso3_sample(s, (2048,))).mean().item() for s in (0.1, 0.4, 1.0)]
    assert angles[0] < angles[1] < angles[2]


# --- frames -------------------------------------------------------------
def _random_backbone(n: int = 12, dtype=torch.float64):
    """A plausible backbone: ideal local geometry placed at random frames."""
    frames = Rigid.random((n,), trans_scale=5.0, dtype=dtype)
    atoms = backbone_from_frames(frames)
    return atoms[..., 0, :], atoms[..., 1, :], atoms[..., 2, :]


def test_frames_from_backbone_is_orthonormal():
    N, CA, C = _random_backbone()
    f = frames_from_backbone(N, CA, C)
    eye = torch.eye(3, dtype=torch.float64).expand_as(f.rot)
    assert torch.allclose(f.rot @ f.rot.transpose(-1, -2), eye, atol=1e-10)
    assert torch.allclose(torch.linalg.det(f.rot), torch.ones(12, dtype=torch.float64), atol=1e-10)
    assert torch.allclose(f.trans, CA, atol=1e-10)


def test_frame_backbone_round_trip():
    """Ideal-geometry atoms -> frames -> atoms is the identity."""
    N, CA, C = _random_backbone()
    f = frames_from_backbone(N, CA, C)
    atoms = backbone_from_frames(f)
    assert torch.allclose(atoms[..., 0, :], N, atol=1e-8)
    assert torch.allclose(atoms[..., 1, :], CA, atol=1e-8)
    assert torch.allclose(atoms[..., 2, :], C, atol=1e-8)


def test_frames_are_equivariant_to_rigid_motion():
    """The central property: move the protein, and the frames move with it."""
    N, CA, C = _random_backbone()
    G = Rigid(random_rotation((), dtype=torch.float64), torch.randn(3, dtype=torch.float64) * 3)

    f = frames_from_backbone(N, CA, C)
    moved = frames_from_backbone(
        *[G.apply(x[None])[0] for x in (N, CA, C)]
    )
    assert torch.allclose(moved.rot, G.rot @ f.rot, atol=1e-9)
    assert torch.allclose(moved.trans, G.apply(f.trans[None])[0], atol=1e-9)


def test_local_coordinates_are_invariant_to_rigid_motion():
    N, CA, C = _random_backbone()
    f = frames_from_backbone(N, CA, C)
    points = torch.randn(12, 5, 3, dtype=torch.float64) * 4

    G = Rigid(random_rotation((), dtype=torch.float64), torch.randn(3, dtype=torch.float64))
    f_moved = Rigid(G.rot @ f.rot, G.apply(f.trans[None])[0])
    points_moved = G.apply(points.reshape(-1, 3)[None])[0].reshape(12, 5, 3)

    assert torch.allclose(
        f.apply_inverse(points), f_moved.apply_inverse(points_moved), atol=1e-8
    )


def test_rigid_compose_and_inverse():
    a = Rigid.random((16,), dtype=torch.float64)
    b = Rigid.random((16,), dtype=torch.float64)
    x = torch.randn(16, 4, 3, dtype=torch.float64)

    assert torch.allclose(a.compose(b).apply(x), a.apply(b.apply(x)), atol=1e-9)

    ident = a.compose(a.inverse())
    eye = torch.eye(3, dtype=torch.float64).expand_as(ident.rot)
    assert torch.allclose(ident.rot, eye, atol=1e-9)
    assert torch.allclose(ident.trans, torch.zeros_like(ident.trans), atol=1e-9)
    assert torch.allclose(a.apply_inverse(a.apply(x)), x, atol=1e-9)


def test_rigid_step_reaches_the_target_at_dt_one():
    a = Rigid.random((16,), dtype=torch.float64)
    b = Rigid.random((16,), dtype=torch.float64)
    rot_tan, trans_delta = a.tangent_to(b)
    moved = a.step(rot_tan, trans_delta, 1.0)
    assert torch.allclose(moved.rot, b.rot, atol=1e-9)
    assert torch.allclose(moved.trans, b.trans, atol=1e-9)


def test_rigid_shape_mismatch_is_rejected():
    with pytest.raises(ValueError):
        Rigid(random_rotation((4,), dtype=torch.float64), torch.zeros(5, 3, dtype=torch.float64))


def test_ideal_cb_geometry_is_sane():
    N, CA, C = _random_backbone(32)
    cb = ideal_cb(N, CA, C)
    dist = (cb - CA).norm(dim=-1)
    assert ((dist > 1.4) & (dist < 1.7)).all(), dist

    # CB sits on the opposite side of the backbone plane from the carbonyl.
    normal = torch.cross(N - CA, C - CA, dim=-1)
    assert ((cb - CA) * normal).sum(-1).sign().unique().numel() == 1


def test_ideal_cb_is_equivariant():
    N, CA, C = _random_backbone(16)
    G = Rigid(random_rotation((), dtype=torch.float64), torch.randn(3, dtype=torch.float64))
    moved = [G.apply(x[None])[0] for x in (N, CA, C)]
    assert torch.allclose(
        ideal_cb(*moved), G.apply(ideal_cb(N, CA, C)[None])[0], atol=1e-8
    )


def test_project_to_so3_works_in_float32():
    """Regression: the SVD must not hard-require float64.

    Apple's MPS backend has no float64, so an unconditional upcast crashes
    there. Every test in this file runs on the CPU, so the only thing that can
    catch the mistake here is checking the float32 path explicitly.
    """
    R = random_rotation((16,), dtype=torch.float32)
    noisy = R + 0.01 * torch.randn_like(R)
    P = project_to_so3(noisy)

    assert P.dtype == torch.float32
    eye = torch.eye(3).expand_as(P)
    assert torch.allclose(P @ P.transpose(-1, -2), eye, atol=1e-5)
    assert torch.linalg.det(P).gt(0).all()
    assert rotation_angle(R.transpose(-1, -2) @ P).max() < 0.05


def test_project_to_so3_preserves_input_dtype():
    for dtype in (torch.float32, torch.float64):
        out = project_to_so3(random_rotation((4,), dtype=dtype))
        assert out.dtype == dtype


def test_igso3_sampling_never_needs_float64_on_the_target_device():
    """Regression: the IGSO(3) table must stay on the CPU.

    The inverse-CDF table has to be float64 (the series is an alternating sum
    that cancels), and MPS cannot represent float64 at all -- so moving the
    table to the device is impossible, not just slow. Only the sampled angles
    may cross. This crashed the diffusion ablation 24 minutes into a training
    run, after the suite passed, because every test runs on the CPU.
    """
    for dtype in (torch.float32, torch.float64):
        R = igso3_sample(0.5, (32,), dtype=dtype)
        assert R.dtype == dtype
        eye = torch.eye(3, dtype=dtype).expand_as(R)
        tol = 1e-5 if dtype is torch.float32 else 1e-10
        assert torch.allclose(R @ R.transpose(-1, -2), eye, atol=tol)


def test_igso3_sample_angle_returns_cpu_float32_by_default():
    angles = igso3_sample_angle(0.5, (16,))
    assert angles.device.type == "cpu"
    assert angles.dtype == torch.float32
    assert (angles >= 0).all() and (angles <= math.pi).all()
