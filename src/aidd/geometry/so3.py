"""Rotation-group utilities: exp/log maps, geodesics, and IGSO(3) sampling.

Everything here is batched: a "rotation" is a ``(..., 3, 3)`` tensor and a
"tangent vector" is a ``(..., 3)`` axis-angle vector whose norm is the rotation
angle in radians.

Convention
----------
Tangent vectors are expressed in the **body frame** (right-multiplied):

    R(t) = R0 @ exp(t * log(R0^T @ R1))

This matters for equivariance. Under a global rotation ``G`` the frames become
``G @ R``, and the body-frame tangent ``log((G R0)^T G R1) = log(R0^T R1)`` is
*unchanged*. So a network that predicts body-frame tangent vectors is
automatically rotation-equivariant, with no extra machinery.
"""

from __future__ import annotations

import functools
import math

import torch

__all__ = [
    "hat",
    "vee",
    "exp_map",
    "log_map",
    "rotation_angle",
    "geodesic_interpolate",
    "tangent_to",
    "right_pad",
    "random_rotation",
    "igso3_sample_angle",
    "igso3_sample",
    "project_to_so3",
]

_EPS_SMALL = 1e-5


def _eps_pi(dtype: torch.dtype) -> float:
    """How close to pi the dedicated near-pi branch should take over.

    Two formulas compete near theta = pi. The generic one divides by
    ``sin theta``, so its error grows like ``eps_machine / (pi - theta)``. The
    axis-from-``(R + I)`` fallback has error ``O(pi - theta)`` because
    ``(R + I)/2 = a a^T`` holds exactly only at pi. They cross at
    ``pi - theta ~ sqrt(eps_machine)``: about 1e-8 in float64 and 3e-4 in
    float32. Hard-coding either number silently degrades the other dtype.
    """
    return float(torch.finfo(dtype).eps) ** 0.5


def hat(v: torch.Tensor) -> torch.Tensor:
    """Axis-angle vector ``(..., 3)`` -> skew-symmetric matrix ``(..., 3, 3)``."""
    x, y, z = v[..., 0], v[..., 1], v[..., 2]
    zero = torch.zeros_like(x)
    return torch.stack(
        [
            torch.stack([zero, -z, y], dim=-1),
            torch.stack([z, zero, -x], dim=-1),
            torch.stack([-y, x, zero], dim=-1),
        ],
        dim=-2,
    )


def vee(m: torch.Tensor) -> torch.Tensor:
    """Skew-symmetric matrix ``(..., 3, 3)`` -> vector ``(..., 3)``."""
    return torch.stack([m[..., 2, 1], m[..., 0, 2], m[..., 1, 0]], dim=-1)


def exp_map(v: torch.Tensor) -> torch.Tensor:
    """Exponential map ``so(3) -> SO(3)`` (Rodrigues' formula).

    Taylor-expanded near zero so the gradient stays finite.
    """
    theta = v.norm(dim=-1, keepdim=True)
    small = theta < _EPS_SMALL
    # Guard the division *before* it happens; torch.where alone would still
    # propagate NaN gradients through the dead branch.
    theta_safe = torch.where(small, torch.ones_like(theta), theta)

    # sin(t)/t and (1-cos t)/t^2, both with their t -> 0 Taylor series.
    a = torch.where(small, 1.0 - theta**2 / 6.0, torch.sin(theta_safe) / theta_safe)
    b = torch.where(
        small, 0.5 - theta**2 / 24.0, (1.0 - torch.cos(theta_safe)) / theta_safe**2
    )

    K = hat(v)
    eye = torch.eye(3, dtype=v.dtype, device=v.device).expand(*v.shape[:-1], 3, 3)
    return eye + a[..., None] * K + b[..., None] * (K @ K)


def rotation_angle(R: torch.Tensor) -> torch.Tensor:
    """Geodesic distance from the identity, in radians, shape ``(...)``.

    Uses ``atan2(sin, cos)`` rather than ``arccos(cos)``. ``arccos`` has an
    infinite derivative at its endpoints, so it loses half the available digits
    for rotations near 0 or pi -- about 1e-8 in float64. That error is small in
    absolute terms but ruins any later division by ``sin theta``, which is what
    the log map needs.
    """
    trace = R[..., 0, 0] + R[..., 1, 1] + R[..., 2, 2]
    cos = ((trace - 1.0) / 2.0).clamp(-1.0, 1.0)
    sin = vee(R - R.transpose(-1, -2)).norm(dim=-1) / 2.0  # = |sin theta| >= 0
    return torch.atan2(sin, cos)


def log_map(R: torch.Tensor) -> torch.Tensor:
    """Logarithm map ``SO(3) -> so(3)``, stable at ``theta ~ 0`` and ``theta ~ pi``.

    Three branches are needed. The generic formula ``theta / (2 sin theta) *
    vee(R - R^T)`` divides by ``sin theta``, which vanishes at both ends of the
    range:

    * near 0, ``theta / sin theta -> 1`` and we use the Taylor series;
    * near pi, we recover the axis from ``(R + I) / 2 = a a^T`` instead. The
      sign of the axis is genuinely ambiguous there (a rotation by pi about
      ``+a`` equals one about ``-a``), so we pick a canonical sign.
    """
    theta = rotation_angle(R)
    v = vee(R - R.transpose(-1, -2))  # = 2 sin(theta) * axis

    small = theta < _EPS_SMALL
    near_pi = theta > math.pi - _eps_pi(R.dtype)
    generic = ~(small | near_pi)

    # Scale the *measured* norm of v to length theta, rather than dividing by a
    # freshly computed sin(theta). ||v|| = 2|sin theta| comes straight from R,
    # so it carries no angle-reconstruction error.
    norm_v = v.norm(dim=-1)
    norm_safe = torch.where(generic, norm_v, torch.ones_like(norm_v))
    out_generic = v * (theta / norm_safe)[..., None]
    out_small = v * (0.5 * (1.0 + theta**2 / 6.0))[..., None]

    # Near-pi branch: columns of (R + I)/2 are a * a_i; take the largest.
    A = (R + torch.eye(3, dtype=R.dtype, device=R.device)) / 2.0
    col_sq = (A**2).sum(dim=-2)  # (..., 3)
    idx = col_sq.argmax(dim=-1, keepdim=True)  # (..., 1)
    axis = torch.gather(A, -1, idx[..., None, :].expand(*A.shape[:-1], 1)).squeeze(-1)
    axis = axis / axis.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    # Canonical sign: first component of largest magnitude positive.
    sign_idx = axis.abs().argmax(dim=-1, keepdim=True)
    sign = torch.sign(torch.gather(axis, -1, sign_idx))
    sign = torch.where(sign == 0, torch.ones_like(sign), sign)
    out_pi = axis * sign * theta[..., None]

    out = torch.where(generic[..., None], out_generic, torch.zeros_like(v))
    out = torch.where(small[..., None], out_small, out)
    out = torch.where(near_pi[..., None], out_pi, out)
    return out


def tangent_to(R_from: torch.Tensor, R_to: torch.Tensor) -> torch.Tensor:
    """Body-frame tangent vector pointing from ``R_from`` to ``R_to``.

    Satisfies ``R_from @ exp_map(tangent_to(R_from, R_to)) == R_to``.
    """
    return log_map(R_from.transpose(-1, -2) @ R_to)


def right_pad(t: torch.Tensor, ndim: int) -> torch.Tensor:
    """Append singleton dimensions to ``t`` until it has ``ndim`` dimensions.

    Lets a per-example tensor of shape ``(B,)`` broadcast against per-residue
    tensors of shape ``(B, N, ...)``.
    """
    while t.dim() < ndim:
        t = t[..., None]
    return t


def geodesic_interpolate(
    R0: torch.Tensor, R1: torch.Tensor, t: torch.Tensor | float
) -> torch.Tensor:
    """Point at fraction ``t`` along the SO(3) geodesic from ``R0`` to ``R1``.

    ``t`` may be a scalar or a per-example tensor; it is right-padded to
    broadcast against the rotations' batch dimensions.
    """
    tan = tangent_to(R0, R1)  # (..., 3)
    t = torch.as_tensor(t, dtype=R0.dtype, device=R0.device)
    t = right_pad(t, tan.dim())
    return R0 @ exp_map(t * tan)


def _svd_dtype(tensor: torch.Tensor) -> torch.dtype:
    """Highest precision the tensor's device supports for linear algebra.

    Apple's MPS backend has no float64 at all, so an unconditional ``.double()``
    raises there. The tensors here are 3x3 and near-orthogonal already, so
    float32 is ample -- the upcast is belt-and-braces for the CPU and CUDA
    paths, not a requirement.

    Worth noting how this was found: every test runs on the CPU, so a float64
    path that cannot exist on MPS passed the whole suite and only failed when
    sampling ran on the laptop GPU for the first time. Device-conditional code
    needs device-conditional testing, which CI here cannot provide.
    """
    if tensor.device.type == "mps":
        return torch.float32
    return torch.float64


def project_to_so3(M: torch.Tensor) -> torch.Tensor:
    """Nearest rotation matrix to ``M`` in Frobenius norm (via SVD).

    Used to clean up numerical drift after many Euler integration steps.
    """
    U, _, Vh = torch.linalg.svd(M.to(_svd_dtype(M)))
    R = U @ Vh
    # Guarantee det = +1 rather than a reflection.
    det = torch.linalg.det(R)
    flip = torch.ones_like(U)
    flip[..., :, -1] = det[..., None]
    R = (U * flip) @ Vh
    return R.to(M.dtype)


def random_rotation(
    shape: tuple[int, ...] = (),
    device: torch.device | str | None = None,
    dtype: torch.dtype = torch.float32,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Uniform (Haar) samples from SO(3), returned as ``(*shape, 3, 3)``.

    Drawn from random quaternions on the 4-sphere, which is Haar-uniform;
    sampling Euler angles uniformly is *not*.
    """
    # Drawn on the CPU then moved: see aidd.rng for why.
    q = torch.randn(*shape, 4, dtype=dtype, generator=generator).to(device)
    q = q / q.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    return torch.stack(
        [
            torch.stack(
                [1 - 2 * (y**2 + z**2), 2 * (x * y - w * z), 2 * (x * z + w * y)], -1
            ),
            torch.stack(
                [2 * (x * y + w * z), 1 - 2 * (x**2 + z**2), 2 * (y * z - w * x)], -1
            ),
            torch.stack(
                [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x**2 + y**2)], -1
            ),
        ],
        dim=-2,
    )


def _igso3_density(theta: torch.Tensor, sigma: float, l_max: int = 500) -> torch.Tensor:
    """Unnormalised IGSO(3) angle density. CPU only, float64 throughout.

    Called only by :func:`_igso3_cdf`, which builds its grid on the CPU. The
    float64 is load-bearing -- the series below is an alternating sum whose
    terms cancel -- so this must not be handed a device tensor.

    The isotropic Gaussian on SO(3) has no closed form; it is a sum over
    irreducible representations,

        f(theta) ~ (1 - cos theta) * sum_l (2l+1) exp(-l(l+1) sigma^2 / 2)
                   * sin((l + 1/2) theta) / sin(theta / 2)

    where the ``(1 - cos theta)`` factor is the Haar measure on the angle.
    """
    l = torch.arange(l_max, dtype=torch.float64, device=theta.device)
    th = theta.double()[..., None]
    decay = torch.exp(-l * (l + 1) * (sigma**2) / 2.0)
    half = torch.sin(th / 2.0).clamp_min(1e-12)
    series = ((2 * l + 1) * decay * torch.sin((l + 0.5) * th) / half).sum(-1)
    return ((1.0 - torch.cos(theta.double())) * series).clamp_min(0.0)


@functools.lru_cache(maxsize=512)
def _igso3_cdf(sigma_key: int, n_grid: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Cached angle grid and CDF for a quantised sigma.

    Evaluating the series costs ``n_grid * l_max`` work, and training calls this
    once per example per step with sigmas drawn from a continuum. Quantising to
    three decimals makes the cache hit almost always; the quantisation error is
    far below the noise it parameterises.
    """
    sigma = sigma_key / 1000.0
    grid = torch.linspace(1e-4, math.pi, n_grid, dtype=torch.float64)
    pdf = _igso3_density(grid, sigma)
    cdf = torch.cumsum(pdf, dim=0)
    return grid, cdf / cdf[-1].clamp_min(1e-30)


def igso3_sample_angle(
    sigma: float,
    shape: tuple[int, ...] = (),
    device: torch.device | str | None = None,
    n_grid: int = 1024,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Sample rotation angles from IGSO(3) by inverse-CDF on a grid.

    The table and the search stay on the CPU in float64, and only the sampled
    angles are moved to ``device``. The grid must be float64 -- the IGSO(3)
    series needs the precision, and its CDF is searched by bisection -- but MPS
    has no float64 at all, so moving the table to the device is impossible
    rather than merely wasteful. Sampling on the CPU and moving the result also
    keeps the draws identical across devices, as everywhere else in this
    project.
    """
    grid, cdf = _igso3_cdf(max(1, round(sigma * 1000)), n_grid)
    u = torch.rand(*shape, dtype=torch.float64, generator=generator)
    idx = torch.searchsorted(cdf, u.reshape(-1).contiguous()).clamp(0, n_grid - 1)
    angles = grid[idx].reshape(u.shape).float()
    return angles.to(device) if device is not None else angles


def igso3_sample(
    sigma: float,
    shape: tuple[int, ...] = (),
    device: torch.device | str | None = None,
    dtype: torch.dtype = torch.float32,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Sample rotations from IGSO(3) with scale ``sigma``: ``(*shape, 3, 3)``."""
    angle = igso3_sample_angle(sigma, shape, device=device, generator=generator).to(dtype)
    axis = torch.randn(*shape, 3, dtype=dtype, generator=generator).to(device)
    axis = axis / axis.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    return exp_map(axis * angle[..., None])
