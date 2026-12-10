"""Random draws that do not depend on which device you run on.

Every random tensor in this project is generated on the CPU with an explicit
``torch.Generator`` and then moved to the target device. Two reasons, one
practical and one that matters more:

**Practical.** A ``torch.Generator`` is tied to a device. Passing a CPU
generator to ``torch.rand(..., device="mps")`` raises, so code written against
CUDA or CPU breaks on Apple silicon. Generating on the CPU side-steps the whole
issue.

**Reproducibility.** Device random number generators produce *different
streams* for the same seed. Draw on the GPU and the same seed gives different
numbers on a laptop than on a cluster, so a result cannot be reproduced on
other hardware and a bug cannot be chased from one machine to another. Drawing
on the CPU makes the seed the only thing that determines the numbers.

The cost is a host-to-device copy per draw, which is irrelevant next to the
forward pass at this scale. On a large GPU run it would be worth revisiting --
and the fix would be to seed a device generator per process and accept the
device-dependence, not to drop the explicit generator.
"""

from __future__ import annotations

import torch

__all__ = ["rand", "randn", "randint", "multinomial"]


def rand(
    *shape: int,
    generator: torch.Generator | None = None,
    dtype: torch.dtype = torch.float32,
    device: torch.device | str | None = None,
) -> torch.Tensor:
    """Uniform ``[0, 1)`` draws, generated on the CPU and moved to ``device``."""
    out = torch.rand(*shape, generator=generator, dtype=dtype)
    return out.to(device) if device is not None else out


def randn(
    *shape: int,
    generator: torch.Generator | None = None,
    dtype: torch.dtype = torch.float32,
    device: torch.device | str | None = None,
) -> torch.Tensor:
    """Standard normal draws, generated on the CPU and moved to ``device``."""
    out = torch.randn(*shape, generator=generator, dtype=dtype)
    return out.to(device) if device is not None else out


def randint(
    low: int,
    high: int,
    shape: tuple[int, ...] = (),
    generator: torch.Generator | None = None,
    device: torch.device | str | None = None,
) -> torch.Tensor:
    out = torch.randint(low, high, shape, generator=generator)
    return out.to(device) if device is not None else out


def multinomial(
    probs: torch.Tensor, num_samples: int = 1, generator: torch.Generator | None = None
) -> torch.Tensor:
    """Categorical sampling on the CPU, returned on ``probs``' device."""
    sampled = torch.multinomial(probs.detach().float().cpu(), num_samples, generator=generator)
    return sampled.to(probs.device)


def spawn(generator: torch.Generator | None, offset: int) -> torch.Generator | None:
    """A child generator derived deterministically from ``generator``.

    Lets a nested routine draw without consuming the caller's stream, so adding
    a sampling step inside a loop does not shift every subsequent draw and
    change numbers that were already recorded.
    """
    if generator is None:
        return None
    child = torch.Generator()
    child.manual_seed(int(generator.initial_seed()) + offset)
    return child
