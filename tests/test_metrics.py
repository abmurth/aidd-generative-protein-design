"""Tests for the evaluation metrics.

Metrics need tests more than models do. A broken model produces visibly bad
designs; a broken metric produces a number, and the number goes in the report.
The dihedral sign test below exists because this project shipped a 180-degree
error in it, which looked like a plausible spread of angles and was only caught
by scoring a crystal structure and noticing that real protein appeared to be
Ramachandran-forbidden.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from aidd.eval.metrics import (
    amino_acid_composition,
    backbone_dihedrals,
    ca_ca_distances,
    clash_count,
    dihedral,
    fraction_in_rama_basins,
    geometry_report,
    kabsch_rmsd,
    loop_closure_error,
    loop_coords,
    max_identity_to_set,
    pairwise_sequence_identity,
    pairwise_structural_diversity,
    peptide_bond_violations,
    radius_of_gyration,
    sequence_recovery,
    shannon_entropy_per_position,
    unaligned_rmsd,
)
from aidd.geometry import Rigid, backbone_from_frames, random_rotation

from .conftest import make_batch

T = lambda *a: torch.tensor(a, dtype=torch.float64)  # noqa: E731


# --- dihedrals ----------------------------------------------------------
def test_dihedral_matches_known_geometry():
    """The decisive test: cis is 0 degrees and trans is 180, not the reverse."""
    p0, p1, p2 = T(0.0, 1, 0), T(0.0, 0, 0), T(1.0, 0, 0)
    assert dihedral(p0, p1, p2, T(1.0, 1, 0)).abs() < 1e-9  # cis
    assert abs(float(dihedral(p0, p1, p2, T(1.0, -1, 0))) % 360 - 180) < 1e-9  # trans


def test_dihedral_is_antisymmetric_under_reflection():
    """A dihedral is chiral: mirror the atoms and the angle flips sign."""
    g = torch.Generator().manual_seed(0)
    pts = [torch.randn(3, generator=g, dtype=torch.float64) for _ in range(4)]
    mirrored = [p * T(1.0, 1.0, -1.0) for p in pts]
    assert torch.allclose(dihedral(*pts), -dihedral(*mirrored), atol=1e-10)


def test_dihedral_is_invariant_to_rigid_motion():
    g = torch.Generator().manual_seed(1)
    pts = [torch.randn(3, generator=g, dtype=torch.float64) * 5 for _ in range(4)]
    R = random_rotation((), dtype=torch.float64, generator=g)
    shift = torch.randn(3, generator=g, dtype=torch.float64) * 20
    moved = [R @ p + shift for p in pts]
    assert torch.allclose(dihedral(*pts), dihedral(*moved), atol=1e-9)


def test_dihedral_is_batched():
    g = torch.Generator().manual_seed(2)
    pts = [torch.randn(7, 3, generator=g, dtype=torch.float64) for _ in range(4)]
    out = dihedral(*pts)
    assert out.shape == (7,)
    for i in range(7):
        assert torch.allclose(out[i], dihedral(*[p[i] for p in pts]), atol=1e-12)


def test_backbone_dihedrals_drop_undefined_ends():
    """Residue 0 has no phi and residue L-1 has no psi, so both are omitted."""
    N, CA, C = (torch.randn(9, 3, dtype=torch.float64) for _ in range(3))
    phi, psi = backbone_dihedrals(N, CA, C)
    assert phi.shape == (7,) and psi.shape == (7,)


def test_rama_basins_classify_canonical_conformations():
    helix = fraction_in_rama_basins(T(-57.0), T(-47.0))
    sheet = fraction_in_rama_basins(T(-120.0), T(130.0))
    forbidden = fraction_in_rama_basins(T(60.0), T(-170.0))
    assert helix == 1.0
    assert sheet == 1.0
    assert forbidden == 0.0


def test_rama_fraction_of_empty_input_is_nan():
    assert math.isnan(fraction_in_rama_basins(torch.empty(0), torch.empty(0)))


# --- chain geometry -----------------------------------------------------
def test_ca_ca_distances_and_violations_on_an_ideal_chain():
    CA = torch.stack([T(3.8 * i, 0.0, 0.0) for i in range(6)])
    assert torch.allclose(ca_ca_distances(CA), torch.full((5,), 3.8, dtype=torch.float64), atol=1e-9)
    assert peptide_bond_violations(CA) == 0.0


def test_peptide_bond_violations_flags_a_broken_chain():
    CA = torch.stack([T(0.0, 0, 0), T(3.8, 0, 0), T(12.0, 0, 0), T(15.8, 0, 0)])
    assert peptide_bond_violations(CA) == pytest.approx(1 / 3)


def test_loop_closure_error_is_zero_at_ideal_spacing():
    loop = torch.stack([T(3.8, 0.0, 0.0), T(7.6, 0.0, 0.0)])
    n_err, c_err = loop_closure_error(loop, T(0.0, 0, 0), T(11.4, 0, 0))
    assert n_err == pytest.approx(0.0, abs=1e-9)
    assert c_err == pytest.approx(0.0, abs=1e-9)


def test_loop_closure_error_grows_with_the_gap():
    loop = torch.stack([T(10.0, 0.0, 0.0), T(13.8, 0.0, 0.0)])
    n_err, _ = loop_closure_error(loop, T(0.0, 0, 0), T(17.6, 0, 0))
    assert n_err == pytest.approx(10.0 - 3.8, abs=1e-9)


def test_clash_count_ignores_sequence_neighbours():
    # Three collinear residues 2 A apart: neighbours are close but not clashes.
    cb = torch.stack([T(0.0, 0, 0), T(2.0, 0, 0), T(4.0, 0, 0)])
    internal, external = clash_count(cb, torch.empty(0, 3, dtype=torch.float64))
    assert internal == 0 and external == 0


def test_clash_count_detects_non_neighbour_overlap():
    cb = torch.stack([T(0.0, 0, 0), T(6.0, 0, 0), T(1.0, 0, 0)])
    internal, _ = clash_count(cb, torch.empty(0, 3, dtype=torch.float64))
    assert internal == 1


def test_clash_count_detects_context_overlap():
    design = torch.stack([T(0.0, 0, 0)])
    context = torch.stack([T(1.0, 0, 0), T(20.0, 0, 0)])
    _, external = clash_count(design, context)
    assert external == 1


def test_radius_of_gyration_of_a_known_shape():
    # Four points at distance 1 from the centroid on the axes.
    pts = torch.stack([T(1.0, 0, 0), T(-1.0, 0, 0), T(0.0, 1, 0), T(0.0, -1, 0)])
    assert radius_of_gyration(pts) == pytest.approx(1.0, abs=1e-9)


# --- RMSD ---------------------------------------------------------------
def test_unaligned_rmsd_is_zero_for_identical_and_sensitive_to_offset():
    P = torch.randn(8, 3, dtype=torch.float64)
    assert unaligned_rmsd(P, P) == pytest.approx(0.0, abs=1e-12)
    shifted = P + T(0.0, 0.0, 2.0)
    assert unaligned_rmsd(P, shifted) == pytest.approx(2.0, abs=1e-9)


def test_kabsch_rmsd_removes_rigid_motion_but_unaligned_does_not():
    """The distinction the benchmark depends on.

    Loop RMSD is reported *unaligned*, because the framework is shared and
    fixed: a loop with the right shape in the wrong place is a failed design,
    and Kabsch superposition would score it perfect.
    """
    g = torch.Generator().manual_seed(3)
    P = torch.randn(10, 3, generator=g, dtype=torch.float64) * 4
    R = random_rotation((), dtype=torch.float64, generator=g)
    Q = (R @ P.T).T + T(5.0, -3.0, 1.0)

    assert kabsch_rmsd(P, Q) == pytest.approx(0.0, abs=1e-8)
    assert unaligned_rmsd(P, Q) > 1.0


def test_kabsch_rmsd_rejects_reflections():
    """A mirror image is not a rotation, so it must not superpose to zero."""
    g = torch.Generator().manual_seed(4)
    P = torch.randn(12, 3, generator=g, dtype=torch.float64)
    mirrored = P * T(1.0, 1.0, -1.0)
    assert kabsch_rmsd(P, mirrored) > 0.1


# --- sequence metrics ---------------------------------------------------
def test_sequence_recovery():
    assert sequence_recovery("ARDY", "ARDY") == 1.0
    assert sequence_recovery("ARDY", "ARDW") == pytest.approx(0.75)
    assert sequence_recovery("", "ARDY") == 0.0


def test_sequence_recovery_penalises_short_designs():
    """A design that is too short cannot score well by matching a prefix."""
    assert sequence_recovery("AR", "ARDY") == pytest.approx(0.5)


def test_pairwise_identity_detects_mode_collapse():
    assert pairwise_sequence_identity(["ARDY", "ARDY", "ARDY"]) == pytest.approx(1.0)
    assert pairwise_sequence_identity(["AAAA", "CCCC"]) == pytest.approx(0.0)
    assert math.isnan(pairwise_sequence_identity(["ARDY"]))


def test_entropy_is_zero_for_identical_and_positive_for_varied():
    assert shannon_entropy_per_position(["ARDY", "ARDY"]) == pytest.approx(0.0)
    assert shannon_entropy_per_position(["AAAA", "CCCC"]) == pytest.approx(1.0)
    assert math.isnan(shannon_entropy_per_position(["ARDY"]))


def test_novelty_detects_copies_from_the_reference_set():
    train = ["ARDYW", "GGGGG"]
    assert max_identity_to_set("ARDYW", train) == pytest.approx(1.0)
    assert max_identity_to_set("CCCCC", train) < 0.5


def test_composition_sums_to_one_and_catches_degenerate_output():
    comp = amino_acid_composition(["GGGG", "GGGG"])
    assert comp["G"] == pytest.approx(1.0)
    assert sum(comp.values()) == pytest.approx(1.0)


def test_structural_diversity_zero_for_identical_designs():
    loop = torch.randn(6, 3, dtype=torch.float64)
    assert pairwise_structural_diversity([loop, loop.clone()]) == pytest.approx(0.0, abs=1e-12)
    assert math.isnan(pairwise_structural_diversity([loop]))


# --- the aggregate report ----------------------------------------------
def test_geometry_report_on_an_ideal_backbone_is_clean():
    """The sanity check that found the dihedral bug.

    A chain built from ideal geometry along a smooth path must have no bond
    violations and essentially no closure error. If a *native-quality*
    backbone fails a metric, the metric is wrong.
    """
    n = 24
    # A gentle helix-like path at peptide spacing.
    t = torch.arange(n, dtype=torch.float64)
    ca = torch.stack([2.3 * torch.cos(t * 1.7), 2.3 * torch.sin(t * 1.7), 1.5 * t], dim=-1)
    scale = 3.8 / (ca[1:] - ca[:-1]).norm(dim=-1).mean()
    ca = ca * scale
    orient = Rigid.random((n,), trans_scale=0.0, dtype=torch.float64,
                          generator=torch.Generator().manual_seed(0))
    frames = Rigid(orient.rot, ca)

    design = torch.zeros(n, dtype=torch.bool)
    design[8:16] = True
    pad = torch.ones(n, dtype=torch.bool)

    report = geometry_report(frames, design, pad)
    assert report["n_design"] == 8.0
    assert report["peptide_bond_violation_frac"] == pytest.approx(0.0, abs=1e-6)
    assert report["closure_error_max"] < 0.05
    assert report["clashes_internal"] == 0.0


def test_geometry_report_flags_a_scrambled_loop():
    batch = make_batch(B=1, lengths=(30,), loop=(10, 18))
    frames = Rigid(batch.frames.rot[0], batch.frames.trans[0])
    good = geometry_report(frames, batch.design_mask[0], batch.pad_mask[0])

    scrambled = frames.trans.clone()
    scrambled[10:18] += torch.randn(8, 3, dtype=torch.float64) * 15
    bad = geometry_report(
        Rigid(frames.rot, scrambled), batch.design_mask[0], batch.pad_mask[0]
    )
    assert bad["peptide_bond_violation_frac"] >= good["peptide_bond_violation_frac"]
    assert bad["closure_error_max"] > good["closure_error_max"]


def test_geometry_report_handles_an_empty_design_region():
    batch = make_batch(B=1, lengths=(20,), loop=(5, 9))
    frames = Rigid(batch.frames.rot[0], batch.frames.trans[0])
    empty = torch.zeros(20, dtype=torch.bool)
    report = geometry_report(frames, empty, batch.pad_mask[0])
    assert report == {"n_design": 0.0}


def test_loop_coords_selects_the_design_region():
    batch = make_batch(B=1, lengths=(30,), loop=(10, 18))
    frames = Rigid(batch.frames.rot[0], batch.frames.trans[0])
    coords = loop_coords(frames, batch.design_mask[0] & batch.pad_mask[0])
    assert coords.shape == (8, 3)
    expected = backbone_from_frames(frames)[:, 1][batch.design_mask[0]]
    assert torch.allclose(coords, expected)


def test_max_identity_pruning_matches_brute_force():
    """The length-based pruning must be exact, not approximate.

    It exists only for speed: without it the novelty column dominates the
    benchmark's runtime. So the thing to verify is that it changes the answer
    for nobody.
    """
    from aidd.data.splits import sequence_identity

    rng = np.random.default_rng(0)
    alphabet = list("ACDEFGHIKLMNPQRSTVWY")
    reference = [
        "".join(rng.choice(alphabet, size=int(rng.integers(3, 25)))) for _ in range(400)
    ]
    for _ in range(40):
        query = "".join(rng.choice(alphabet, size=int(rng.integers(3, 25))))
        brute = max(sequence_identity(query, r) for r in reference)
        assert max_identity_to_set(query, reference) == pytest.approx(brute, abs=1e-12)


def test_max_identity_pruning_finds_an_exact_copy():
    reference = ["AAAA", "ARNDCQEGHIK", "WWWWWWWWWWWWWWWWWWWW"]
    assert max_identity_to_set("ARNDCQEGHIK", reference) == pytest.approx(1.0)


def test_max_identity_handles_empty_inputs():
    assert max_identity_to_set("", ["ARDY"]) == 0.0
    assert math.isnan(max_identity_to_set("ARDY", []))
