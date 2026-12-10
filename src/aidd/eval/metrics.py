"""In-silico metrics for generated loops.

All of these run on the CPU. Callers move tensors across at the boundary (see
``aidd.eval.benchmark``) rather than each metric handling devices itself: the
work is trivial next to a forward pass, and it keeps reported numbers identical
whichever device generated the structures -- the same reasoning as
:mod:`aidd.rng`. It also removes a whole class of bug, since a metric that
builds an index tensor internally will otherwise mix devices and crash only
when someone runs on a GPU.

A generative model of protein structure can always produce *something*. These
metrics exist to distinguish a loop that a protein could actually adopt from a
plausible-looking set of coordinates, and to do it without wet-lab feedback.
They fall into three groups:

**Is it a physically real chain?** Loop closure, peptide-bond spacing, steric
clashes, backbone dihedrals in populated regions. These are cheap, they are
pass/fail, and a model that fails them is not worth evaluating further. Nothing
here rewards the model for being clever -- it is the floor.

**Is it like the native?** Loop RMSD to the crystal conformation, and sequence
recovery. Useful, and the standard thing to report, but a model that only ever
reproduces the native answer is useless for design: the point of a generative
model is to propose alternatives.

**Is it diverse and novel?** Pairwise spread within a set of designs, and
distance from the training set. This is the pair of numbers that catches the
two cheapest ways to score well -- memorising the training set, and collapsing
to one output.

No single number settles it. Reporting RMSD alone rewards memorisation;
reporting diversity alone rewards noise. They have to be read together, which
is why :mod:`aidd.eval.benchmark` always prints the whole table.
"""

from __future__ import annotations

import numpy as np
import torch

from ..data.pdb import RESTYPES
from ..geometry import Rigid, backbone_from_frames, ideal_cb

# Ideal peptide-bond CA-CA separation, angstroms.
CA_CA_IDEAL = 3.80
CA_CA_TOLERANCE = 0.5
# Two CB atoms closer than this, on residues that are not sequence neighbours,
# are a steric clash.
CLASH_CB_DISTANCE = 3.0

# Coarse Ramachandran basins (phi, psi) in degrees: right-handed helix,
# beta/extended, and left-handed helix. Deliberately generous -- this is a
# sanity filter for impossible backbones, not a validation-grade Ramachandran
# density. A real one would use a smoothed reference distribution from
# high-resolution structures, per residue type, with proline and glycine
# handled separately.
RAMA_BASINS = (
    ((-170.0, -20.0), (-120.0, 40.0)),  # alpha-R
    ((-180.0, -40.0), (90.0, 180.0)),  # beta
    ((-180.0, -40.0), (-180.0, -150.0)),  # beta, wrapped psi
    ((20.0, 100.0), (-20.0, 100.0)),  # alpha-L
)


def _as_tensor(x) -> torch.Tensor:
    return x if isinstance(x, torch.Tensor) else torch.as_tensor(x)


def dihedral(p0: torch.Tensor, p1: torch.Tensor, p2: torch.Tensor, p3: torch.Tensor) -> torch.Tensor:
    """Signed dihedral angle in degrees, shape ``(...)``.

    Uses ``atan2`` of the two in-plane components rather than ``arccos`` of a
    normalised dot product: the latter loses the sign, and chirality is exactly
    what a dihedral is for.

    Note the direction of ``b0``: it points from ``p1`` *back* to ``p0``, which
    is the IUPAC convention. Using ``p1 - p0`` instead negates both components
    passed to ``atan2`` and so shifts every angle by exactly 180 degrees -- a
    mistake that survives casual inspection, because the output is still a
    plausible-looking spread of angles. The check that catches it is
    ``test_dihedral_matches_known_geometry``: four atoms in a cis arrangement
    must give 0, not 180.
    """
    b0, b1, b2 = p0 - p1, p2 - p1, p3 - p2
    b1 = b1 / b1.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    v = b0 - (b0 * b1).sum(-1, keepdim=True) * b1
    w = b2 - (b2 * b1).sum(-1, keepdim=True) * b1
    x = (v * w).sum(-1)
    y = (torch.cross(b1, v, dim=-1) * w).sum(-1)
    return torch.rad2deg(torch.atan2(y, x))


def backbone_dihedrals(N: torch.Tensor, CA: torch.Tensor, C: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """``(phi, psi)`` in degrees for residues ``1 .. L-2``, shape ``(L-2,)`` each.

    The first and last residues of a segment have no phi and no psi
    respectively, so they are dropped rather than filled in.
    """
    phi = dihedral(C[:-2], N[1:-1], CA[1:-1], C[1:-1])
    psi = dihedral(N[1:-1], CA[1:-1], C[1:-1], N[2:])
    return phi, psi


def fraction_in_rama_basins(phi: torch.Tensor, psi: torch.Tensor) -> float:
    """Fraction of residues whose ``(phi, psi)`` falls in a populated basin."""
    if phi.numel() == 0:
        return float("nan")
    inside = torch.zeros_like(phi, dtype=torch.bool)
    for (phi_lo, phi_hi), (psi_lo, psi_hi) in RAMA_BASINS:
        inside |= (phi >= phi_lo) & (phi <= phi_hi) & (psi >= psi_lo) & (psi <= psi_hi)
    return float(inside.float().mean())


def ca_ca_distances(CA: torch.Tensor) -> torch.Tensor:
    """Consecutive CA-CA distances along a chain, shape ``(L-1,)``."""
    return (CA[1:] - CA[:-1]).norm(dim=-1)


def peptide_bond_violations(CA: torch.Tensor, tolerance: float = CA_CA_TOLERANCE) -> float:
    """Fraction of consecutive CA-CA distances outside the allowed window.

    A loop with the right overall shape but 6 A between neighbouring residues
    is not a polypeptide. This catches the single most common failure mode of
    a frame-based generator, which places each residue independently and has no
    built-in notion of connectivity.
    """
    d = ca_ca_distances(CA)
    if d.numel() == 0:
        return float("nan")
    return float(((d - CA_CA_IDEAL).abs() > tolerance).float().mean())


def loop_closure_error(
    CA_design: torch.Tensor, CA_anchor_n: torch.Tensor, CA_anchor_c: torch.Tensor
) -> tuple[float, float]:
    """How far each loop terminus sits from its attachment point, in angstroms.

    Returns ``(n_terminal_error, c_terminal_error)`` as deviations from the
    ideal 3.80 A spacing. A generated loop that does not reach its own
    framework cannot be grafted onto the antibody, whatever else is true of it.
    """
    n_err = abs(float((CA_design[0] - CA_anchor_n).norm()) - CA_CA_IDEAL)
    c_err = abs(float((CA_design[-1] - CA_anchor_c).norm()) - CA_CA_IDEAL)
    return n_err, c_err


def clash_count(
    CB_design: torch.Tensor,
    CB_context: torch.Tensor,
    threshold: float = CLASH_CB_DISTANCE,
) -> tuple[int, int]:
    """``(internal_clashes, clashes_with_context)`` at CB resolution.

    Sequence-adjacent residues within the loop are excluded, since neighbours
    are legitimately close.
    """
    internal = 0
    if CB_design.shape[0] > 2:
        d = torch.cdist(CB_design, CB_design)
        idx = torch.arange(CB_design.shape[0], device=CB_design.device)
        far_in_sequence = (idx[:, None] - idx[None, :]).abs() > 1
        internal = int(((d < threshold) & far_in_sequence).sum() // 2)

    external = 0
    if CB_context.numel():
        external = int((torch.cdist(CB_design, CB_context) < threshold).sum())
    return internal, external


def radius_of_gyration(CA: torch.Tensor) -> float:
    return float((CA - CA.mean(0, keepdim=True)).norm(dim=-1).pow(2).mean().sqrt())


def kabsch_rmsd(P: torch.Tensor, Q: torch.Tensor) -> float:
    """RMSD after optimal superposition of ``P`` onto ``Q``."""
    Pc = P - P.mean(0, keepdim=True)
    Qc = Q - Q.mean(0, keepdim=True)
    U, _, Vh = torch.linalg.svd(Pc.T.double() @ Qc.double())
    d = torch.sign(torch.linalg.det(Vh.T @ U.T))
    D = torch.diag(torch.tensor([1.0, 1.0, d], dtype=torch.float64))
    R = Vh.T @ D @ U.T
    aligned = (R @ Pc.double().T).T
    return float((aligned - Qc.double()).norm(dim=-1).pow(2).mean().sqrt())


def unaligned_rmsd(P: torch.Tensor, Q: torch.Tensor) -> float:
    """RMSD with no superposition at all.

    The right metric for this task. The framework is held fixed and shared
    between the design and the native, so both loops already sit in the same
    coordinate frame. Superposing the loops onto each other would discard
    exactly the information we care about -- whether the loop is in the right
    *place* relative to its own framework and the epitope, not merely whether
    it has a similar shape somewhere in space.
    """
    return float((P - Q).norm(dim=-1).pow(2).mean().sqrt())


def sequence_recovery(pred: str, native: str) -> float:
    """Fraction of positions where the designed residue matches the native."""
    if not native:
        return float("nan")
    n = min(len(pred), len(native))
    if n == 0:
        return 0.0
    return sum(a == b for a, b in zip(pred[:n], native[:n])) / len(native)


def pairwise_sequence_identity(seqs: list[str]) -> float:
    """Mean pairwise identity within a set of designs, in [0, 1].

    High values mean mode collapse: the model has one answer and dresses it up
    as many. Compared position-wise for equal-length loops.
    """
    if len(seqs) < 2:
        return float("nan")
    total, count = 0.0, 0
    for i in range(len(seqs)):
        for j in range(i + 1, len(seqs)):
            a, b = seqs[i], seqs[j]
            n = min(len(a), len(b))
            if n == 0:
                continue
            total += sum(x == y for x, y in zip(a[:n], b[:n])) / max(len(a), len(b))
            count += 1
    return total / count if count else float("nan")


def pairwise_structural_diversity(loops: list[torch.Tensor]) -> float:
    """Mean pairwise unaligned CA RMSD within a set of designs, in angstroms."""
    usable = [x for x in loops if x.numel()]
    if len(usable) < 2:
        return float("nan")
    total, count = 0.0, 0
    for i in range(len(usable)):
        for j in range(i + 1, len(usable)):
            if usable[i].shape != usable[j].shape:
                continue
            total += unaligned_rmsd(usable[i], usable[j])
            count += 1
    return total / count if count else float("nan")


def max_identity_to_set(seq: str, reference: list[str]) -> float:
    """Highest identity between ``seq`` and any reference sequence.

    Run against the training loops, this is the novelty check: a design that
    scores 1.0 was copied, not designed.

    Exact, but with length-based pruning, because the naive version dominates
    the whole benchmark: ~900 training loops x 8 designs x ~190 targets x ~9
    methods is 12 million edit-distance computations in Python.

    The pruning is exact rather than approximate. Normalised identity is
    bounded above by ``1 - |len(a) - len(b)| / max(len(a), len(b))``, since the
    edit distance is at least the length difference. Visiting candidates in
    order of *decreasing bound* and stopping once the bound cannot beat the
    best identity found so far gives the same answer for less work.

    Note the ordering must be by the bound, not by the length difference: the
    bound divides by ``max(len)``, so a reference five residues shorter and one
    five residues longer have the same length difference but different bounds.
    Sorting by length difference breaks the monotonicity the early exit relies
    on, which is what ``test_max_identity_pruning_matches_brute_force``
    caught.
    """
    from ..data.splits import sequence_identity

    if not reference:
        return float("nan")
    if not seq:
        return 0.0

    n = len(seq)

    def bound_for(length: int) -> float:
        return 1.0 - abs(length - n) / max(length, n)

    best = 0.0
    for ref in sorted(reference, key=lambda r: -bound_for(len(r)) if r else 1.0):
        if not ref:
            continue
        if bound_for(len(ref)) <= best:
            break  # ordered by decreasing bound, so nothing later can win
        best = max(best, sequence_identity(seq, ref))
        if best >= 1.0:
            break
    return best


def amino_acid_composition(seqs: list[str]) -> dict[str, float]:
    """Residue frequencies across a set of designs.

    Worth looking at because degenerate sequence models have a signature:
    poly-glycine, or all-alanine, or a wall of tryptophan driven by whatever
    the structure term likes. Composition exposes that immediately, where
    recovery and perplexity can both look unremarkable.
    """
    counts = {aa: 0 for aa in RESTYPES}
    total = 0
    for s in seqs:
        for aa in s:
            if aa in counts:
                counts[aa] += 1
                total += 1
    if total == 0:
        return {aa: float("nan") for aa in RESTYPES}
    return {aa: c / total for aa, c in counts.items()}


def shannon_entropy_per_position(seqs: list[str]) -> float:
    """Mean per-position Shannon entropy in bits, across equal-length designs.

    A scalar summary of sequence diversity that does not depend on a reference:
    0 means every design is identical, log2(20) ~ 4.32 means uniform.
    """
    usable = [s for s in seqs if s]
    if len(usable) < 2:
        return float("nan")
    L = min(len(s) for s in usable)
    if L == 0:
        return float("nan")
    entropies = []
    for k in range(L):
        column = [s[k] for s in usable]
        _, counts = np.unique(column, return_counts=True)
        p = counts / counts.sum()
        entropies.append(float(-(p * np.log2(p)).sum()))
    return float(np.mean(entropies))


def geometry_report(
    frames: Rigid,
    design_mask: torch.Tensor,
    pad_mask: torch.Tensor,
) -> dict[str, float]:
    """Physical-plausibility metrics for one generated structure.

    ``frames`` is ``(L,)`` for a single example. Atoms are rebuilt from the
    frames with ideal internal geometry, which is all a frame representation
    determines.
    """
    atoms = backbone_from_frames(frames)  # (L, 3, 3)
    N, CA, C = atoms[:, 0], atoms[:, 1], atoms[:, 2]
    CB = ideal_cb(N, CA, C)

    real = pad_mask
    design = design_mask & real
    context = (~design_mask) & real
    idx = torch.nonzero(design, as_tuple=False).squeeze(-1)

    out: dict[str, float] = {}
    if idx.numel() == 0:
        return {"n_design": 0.0}

    lo, hi = int(idx[0]), int(idx[-1])
    loop_CA = CA[idx]
    out["n_design"] = float(idx.numel())
    out["peptide_bond_violation_frac"] = peptide_bond_violations(loop_CA)
    out["radius_of_gyration"] = radius_of_gyration(loop_CA)

    if lo - 1 >= 0 and hi + 1 < CA.shape[0] and bool(real[lo - 1]) and bool(real[hi + 1]):
        n_err, c_err = loop_closure_error(loop_CA, CA[lo - 1], CA[hi + 1])
        out["closure_error_n"] = n_err
        out["closure_error_c"] = c_err
        out["closure_error_max"] = max(n_err, c_err)

    internal, external = clash_count(CB[idx], CB[context])
    out["clashes_internal"] = float(internal)
    out["clashes_with_context"] = float(external)

    # Dihedrals need the two framework residues flanking the loop so that the
    # first and last loop residues get a phi and a psi.
    span = torch.arange(max(0, lo - 1), min(CA.shape[0], hi + 2))
    if span.numel() >= 3:
        phi, psi = backbone_dihedrals(N[span], CA[span], C[span])
        out["rama_favoured_frac"] = fraction_in_rama_basins(phi, psi)
    return out


def loop_coords(frames: Rigid, design_mask: torch.Tensor) -> torch.Tensor:
    """CA coordinates of the designed residues, shape ``(K, 3)``."""
    atoms = backbone_from_frames(frames)
    return atoms[:, 1][design_mask]
