"""Tests for parsing, annotation, splitting and batching.

The annotation tests use real sequences taken from PDB entry 7Y8J, because the
whole point of the heuristic is that it works on real antibodies rather than on
sequences invented to satisfy it. The negative cases are what matter most: an
antigen misfiled as a light chain is an antigen the complex loses, and that bug
costs training data silently.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from aidd.data.antibody import (
    ChainAnnotation,
    RejectionLog,
    annotate_chain,
    annotate_complex,
    virtual_cb,
)
from aidd.data.dataset import (
    SEG_EPITOPE,
    SEG_HEAVY,
    build_example,
    collate,
    load_examples,
    mask_segment,
    save_examples,
)
from aidd.data.pdb import (
    MASK_TOKEN,
    CA_CA_BREAK_THRESHOLD,
    ParsedChain,
    decode_sequence,
    encode_sequence,
)
from aidd.data.splits import (
    cluster_sequences,
    jaccard,
    kmers,
    sequence_identity,
    split_by_cluster,
)
from aidd.geometry import Rigid, backbone_from_frames, ideal_cb

from .conftest import make_batch

# Real chains from PDB 7Y8J: an antibody Fv bound to a short peptide antigen.
HEAVY_7Y8J = (
    "QVQLVQSGSELKKPGASVRISCKASGYSFTSLSMNWVRQAPGQGLEWMGWISTKSGDPTYAQAFTGRFVFS"
    "LDTSVNTAYLQINSLEAGDTAVYYCARGQPPVGWTFDYWGQGTLVTVSS"
)
HEAVY_7Y8J_CDRH3 = "GQPPVGWTFDY"
LIGHT_7Y8J = (
    "GSQSALTQPPSASGSPGQSVTISCTGTSSDVGGYNYVSWYQQHPGSAPKLIIYEVSKRPSGVPDRFSGSKS"
    "GNTASLTVSGLQAEDEADYYCSSYTSSSTLVFGGGTKLTVLGG"
)


def _chain(seq: str, chain_id: str = "A", with_break: bool = False) -> ParsedChain:
    """A ParsedChain with geometry consistent with its sequence length."""
    n = len(seq)
    g = torch.Generator().manual_seed(len(seq))
    steps = torch.randn(n, 3, generator=g, dtype=torch.float64)
    steps = steps / steps.norm(dim=-1, keepdim=True) * 3.8
    ca = torch.cumsum(steps, dim=0)
    frames = Rigid(
        Rigid.random((n,), trans_scale=0.0, dtype=torch.float64, generator=g).rot, ca
    )
    atoms = backbone_from_frames(frames).numpy().astype(np.float32)
    res_ids = np.arange(1, n + 1, dtype=np.int64)
    if with_break:
        res_ids[n // 2 :] += 10
    return ParsedChain(
        "TEST", chain_id, seq, res_ids, atoms[:, 0], atoms[:, 1], atoms[:, 2]
    )


# --- annotation ---------------------------------------------------------
def test_annotates_a_real_heavy_chain_and_its_cdr_h3():
    ann = annotate_chain(_chain(HEAVY_7Y8J, "H"))
    assert ann is not None and ann.kind == "heavy"
    assert HEAVY_7Y8J[ann.h3_slice] == HEAVY_7Y8J_CDRH3


def test_annotates_a_real_light_chain():
    ann = annotate_chain(_chain(LIGHT_7Y8J, "L"))
    assert ann is not None and ann.kind == "light"
    assert ann.h3_start is None


def test_does_not_mistake_an_arbitrary_protein_for_a_light_chain():
    """Regression test.

    ``F-G-x-G`` is a four-residue motif that occurs by chance in ordinary
    proteins. An earlier version keyed light-chain detection on that alone,
    which classified antigens as light chains and discarded hundreds of
    complexes before anything looked at them. Specificity comes from also
    requiring the conserved cysteine at a plausible CDR-L3 distance.
    """
    decoy = "M" + "AEKVTSADGLPNQHRY" * 6 + "FGQG" + "SAEKLPTV" * 3
    assert "FGQG" in decoy
    assert annotate_chain(_chain(decoy)) is None


def test_rejects_chains_that_are_too_short_to_be_v_domains():
    assert annotate_chain(_chain(HEAVY_7Y8J[:60])) is None


def test_cdr_h3_length_bounds_are_enforced():
    # A cysteine immediately before the J motif implies a negative-length loop.
    assert annotate_chain(_chain("Q" * 100 + "CWGQG" + "T" * 10)) is None


def test_annotate_complex_finds_heavy_light_and_antigen():
    antigen = _chain("MKTAYIAKQRQISFVKSHFSRQDILDLWQYDSA", "B")
    chains = [_chain(HEAVY_7Y8J, "H"), _chain(LIGHT_7Y8J, "L"), antigen]
    rejections = RejectionLog()
    # Place the antigen next to the CDR-H3 so contacts exist.
    ann_h = annotate_chain(chains[0])
    loop_centre = chains[0].CA[ann_h.h3_start : ann_h.h3_end].mean(axis=0)
    offset = loop_centre - antigen.CA.mean(axis=0)
    for atom in ("N", "CA", "C"):
        setattr(antigen, atom, getattr(antigen, atom) + offset.astype(np.float32))

    result = annotate_complex(chains, rejections, epitope_cutoff=14.0, min_epitope=3)
    assert result is not None, rejections.summary()
    assert result.heavy.chain_id == "H"
    assert result.light is not None and result.light.chain_id == "L"
    assert result.antigen.chain_id == "B"
    assert result.h3_seq == HEAVY_7Y8J_CDRH3
    assert len(result.epitope_idx) >= 3


def test_annotate_complex_rejects_an_unbound_fab():
    """Heavy + light with no antigen is not a usable example."""
    rejections = RejectionLog()
    result = annotate_complex(
        [_chain(HEAVY_7Y8J, "H"), _chain(LIGHT_7Y8J, "L")], rejections
    )
    assert result is None
    assert "no candidate antigen chain" in rejections.summary()


def test_annotate_complex_rejects_a_distant_antigen():
    chains = [
        _chain(HEAVY_7Y8J, "H"),
        _chain(LIGHT_7Y8J, "L"),
        _chain("MKTAYIAKQRQISFVKSHFSRQDILDLWQYDSA", "B"),
    ]
    chains[2].CA = chains[2].CA + np.float32(500.0)
    chains[2].N = chains[2].N + np.float32(500.0)
    chains[2].C = chains[2].C + np.float32(500.0)
    rejections = RejectionLog()
    assert annotate_complex(chains, rejections) is None
    assert "within" in rejections.summary()


def test_rejection_log_summarises_counts():
    log = RejectionLog()
    log.add("reason a")
    log.add("reason a")
    log.add("reason b")
    text = log.summary()
    assert "rejected 3 structures" in text and "reason a" in text


def test_virtual_cb_matches_the_torch_implementation():
    chain = _chain(HEAVY_7Y8J)
    numpy_cb = virtual_cb(chain.N, chain.CA, chain.C)
    torch_cb = ideal_cb(
        *[torch.tensor(x, dtype=torch.float32) for x in (chain.N, chain.CA, chain.C)]
    )
    assert np.allclose(numpy_cb, torch_cb.numpy(), atol=1e-4)


# --- chain breaks -------------------------------------------------------
def test_chain_breaks_detect_nonconsecutive_numbering():
    chain = _chain("A" * 20, with_break=True)
    assert chain.chain_breaks().any()


def test_chain_breaks_detect_distance_jumps():
    chain = _chain("A" * 20)
    chain.CA[10:] += np.float32(50.0)
    breaks = chain.chain_breaks()
    assert breaks[9]
    assert (
        np.linalg.norm(chain.CA[10] - chain.CA[9]) > CA_CA_BREAK_THRESHOLD
    )


def test_chain_breaks_empty_for_single_residue():
    chain = _chain("A")
    assert chain.chain_breaks().shape == (0,)


# --- encoding -----------------------------------------------------------
def test_sequence_encode_decode_round_trip():
    seq = "ARNDCQEGHILKMFPSTWYV"
    assert decode_sequence(encode_sequence(seq)) == seq


def test_unknown_residues_map_to_x():
    assert decode_sequence(encode_sequence("AZB")) == "AXX"


def test_mask_token_decodes_to_a_placeholder():
    assert decode_sequence(np.array([MASK_TOKEN])) == "-"


# --- splits -------------------------------------------------------------
def test_sequence_identity_bounds():
    assert sequence_identity("ARDY", "ARDY") == 1.0
    assert sequence_identity("AAAA", "CCCC") == 0.0
    assert 0.0 < sequence_identity("ARDY", "ARDW") < 1.0


def test_sequence_identity_handles_different_lengths():
    assert sequence_identity("ARDY", "ARDYYY") == pytest.approx(1 - 2 / 6)


def test_kmers_and_jaccard():
    assert kmers("ABCDE", 4) == {"ABCD", "BCDE"}
    assert jaccard(kmers("ABCDE"), kmers("ABCDE")) == 1.0
    assert jaccard(kmers("ABCDE"), kmers("VWXYZ")) == 0.0
    assert jaccard(set(), {"A"}) == 0.0


def test_clustering_groups_near_duplicates():
    """Two depositions of the same antibody must land in one cluster."""
    h3 = ["ARDYWGQ", "ARDYWGQ", "CCCCCCCCCC"]
    heavy = ["QVQLVQSGSELKKPGASV" * 3, "QVQLVQSGSELKKPGASV" * 3, "MKTAYIAKQRQISFVKSH" * 3]
    labels = cluster_sequences(h3, heavy)
    assert labels[0] == labels[1]
    assert labels[2] != labels[0]


def test_clustering_links_by_h3_alone():
    """Different frameworks but an identical loop still counts as related."""
    labels = cluster_sequences(
        ["ARDYWGQFDV", "ARDYWGQFDV"],
        ["AAAAAAAAAAAAAAAAAAAAAAAA", "VVVVVVVVVVVVVVVVVVVVVVVV"],
    )
    assert labels[0] == labels[1]


def test_split_never_puts_a_cluster_on_both_sides():
    rng = np.random.default_rng(0)
    labels = rng.integers(0, 25, size=200)
    split = split_by_cluster(labels, val_frac=0.2, test_frac=0.2, seed=1)

    train_clusters = set(labels[split.train].tolist())
    assert not train_clusters & set(labels[split.val].tolist())
    assert not train_clusters & set(labels[split.test].tolist())
    assert len(split.train) + len(split.val) + len(split.test) == 200


def test_split_is_deterministic_given_a_seed():
    labels = np.arange(60) % 12
    a = split_by_cluster(labels, seed=5)
    b = split_by_cluster(labels, seed=5)
    assert (a.train, a.val, a.test) == (b.train, b.val, b.test)


def test_split_respects_requested_proportions_roughly():
    labels = np.arange(300) % 60  # many small clusters
    split = split_by_cluster(labels, val_frac=0.2, test_frac=0.2, seed=0)
    assert 0.1 < len(split.val) / 300 < 0.3
    assert 0.1 < len(split.test) / 300 < 0.3


# --- batching -----------------------------------------------------------
def test_collate_pads_and_marks_real_residues():
    batch = make_batch(B=2, lengths=(40, 28))
    assert batch.pad_mask[0].sum() == 40
    assert batch.pad_mask[1].sum() == 28
    assert batch.frames.rot.shape == (2, 40, 3, 3)


def test_padded_frames_are_identities_not_zeros():
    """A zero matrix is not a rotation, and its log map is undefined.

    Padding with zeros puts NaNs into the loss even though those positions are
    masked, because ``NaN * 0`` is still ``NaN``.
    """
    batch = make_batch(B=2, lengths=(40, 28))
    pad = ~batch.pad_mask[1]
    eye = torch.eye(3, dtype=batch.frames.dtype)
    assert torch.allclose(batch.frames.rot[1][pad], eye.expand(int(pad.sum()), 3, 3))
    assert torch.linalg.det(batch.frames.rot[1][pad]).gt(0).all()


def test_masked_restype_hides_only_the_design_region():
    batch = make_batch()
    masked = batch.masked_restype()
    assert (masked[batch.design_mask] == MASK_TOKEN).all()
    keep = batch.pad_mask & ~batch.design_mask
    assert torch.equal(masked[keep], batch.restype[keep])


def test_mask_segment_hides_the_epitope_and_keeps_shapes():
    batch = make_batch()
    before = int(batch.pad_mask.sum())
    ablated = mask_segment(batch, SEG_EPITOPE)
    assert ablated.pad_mask.shape == batch.pad_mask.shape
    assert int(ablated.pad_mask.sum()) < before
    assert not (ablated.pad_mask & (ablated.segment == SEG_EPITOPE)).any()
    # The design region must survive the ablation.
    assert ablated.design_mask.sum() == batch.design_mask.sum()


def test_batch_to_device_is_a_no_op_on_cpu():
    batch = make_batch()
    moved = batch.to("cpu")
    assert torch.equal(moved.restype, batch.restype)
    assert torch.allclose(moved.frames.trans, batch.frames.trans)


def test_example_save_load_round_trip(tmp_path):
    from .conftest import make_batch as mb

    batch = mb(B=1, lengths=(30,))
    from aidd.data.dataset import DesignExample

    ex = DesignExample(
        pdb_id="TEST",
        frames=Rigid(batch.frames.rot[0], batch.frames.trans[0]),
        restype=batch.restype[0],
        segment=batch.segment[0],
        resindex=batch.resindex[0],
        design_mask=batch.design_mask[0],
        bonded_to_prev=batch.bonded_to_prev[0],
        h3_seq="ARDY",
    )
    path = tmp_path / "ex.pt"
    save_examples([ex], path)
    (restored,) = load_examples(path)
    assert restored.pdb_id == "TEST"
    assert restored.h3_seq == "ARDY"
    assert torch.allclose(restored.frames.trans, ex.frames.trans)
    assert torch.equal(restored.design_mask, ex.design_mask)
