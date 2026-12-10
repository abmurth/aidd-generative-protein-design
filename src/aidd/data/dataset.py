"""Turning annotated complexes into padded, batched tensors.

Three decisions here matter more than the code:

**What the model sees.** Each example is a flat sequence of residues drawn from
three segments -- the heavy V domain, the light V domain (absent for
nanobodies), and the epitope. The CDR-H3 residues stay in place within the
heavy segment and are marked by ``design_mask``; their frames are what gets
generated and their identities are hidden behind a mask token. Everything else
is context and stays fixed. This is the conditional setup the task actually
has: a fixed framework, a fixed target surface, and a loop to fill in.

**Spatial cropping.** Pair features are O(N^2), so context is cropped to the
residues nearest the loop. Anchors are always kept. Distant framework residues
carry almost no information about loop conformation, so this costs little and
buys a model that fits in memory.

**Centring.** Coordinates are centred on the context centroid, not the loop
centroid. The loop is unknown at sampling time; centring on it would leak the
answer into the input. This class of leak is easy to miss and shows up as a
model that scores well and generalises not at all.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from ..geometry import Rigid, frames_from_backbone
from .antibody import ComplexAnnotation, virtual_cb
from .pdb import MASK_TOKEN, ParsedChain, encode_sequence

log = logging.getLogger(__name__)

SEG_HEAVY, SEG_LIGHT, SEG_EPITOPE = 0, 1, 2
N_SEGMENTS = 3

# Framework residues immediately flanking the loop. These define where the
# loop has to attach, so they are never cropped away.
N_ANCHORS = 4


@dataclass
class DesignExample:
    """One training example. All tensors are ``(L, ...)`` for a single complex."""

    pdb_id: str
    frames: Rigid  # ground-truth residue frames
    restype: torch.Tensor  # (L,) int64, true identities
    segment: torch.Tensor  # (L,) int64
    resindex: torch.Tensor  # (L,) int64, position within its source chain
    design_mask: torch.Tensor  # (L,) bool
    bonded_to_prev: torch.Tensor  # (L,) bool
    h3_seq: str

    def __len__(self) -> int:
        return int(self.restype.shape[0])

    @property
    def n_design(self) -> int:
        return int(self.design_mask.sum())

    def masked_restype(self) -> torch.Tensor:
        """Identities as the model sees them: design positions hidden."""
        return torch.where(self.design_mask, torch.full_like(self.restype, MASK_TOKEN), self.restype)


def _segment_arrays(
    chain: ParsedChain, lo: int, hi: int, segment: int
) -> dict[str, np.ndarray]:
    sub = chain.subset(np.arange(lo, hi))
    bonded = np.concatenate([[False], ~sub.chain_breaks()])
    return {
        "N": sub.N,
        "CA": sub.CA,
        "C": sub.C,
        "restype": encode_sequence(sub.seq),
        "segment": np.full(len(sub), segment, dtype=np.int64),
        "resindex": np.arange(lo, hi, dtype=np.int64),
        "bonded_to_prev": bonded,
    }


def build_example(
    ann: ComplexAnnotation, context_crop: int = 96
) -> DesignExample | None:
    """Tensorise one annotated complex, cropping context around the loop."""
    heavy_ann = ann.heavy_ann
    assert heavy_ann.h3_start is not None and heavy_ann.h3_end is not None

    pieces = [_segment_arrays(ann.heavy, heavy_ann.v_start, heavy_ann.v_end, SEG_HEAVY)]
    design = np.zeros(heavy_ann.v_end - heavy_ann.v_start, dtype=bool)
    design[heavy_ann.h3_start - heavy_ann.v_start : heavy_ann.h3_end - heavy_ann.v_start] = True
    design_flags = [design]

    if ann.light is not None and ann.light_ann is not None:
        pieces.append(
            _segment_arrays(ann.light, ann.light_ann.v_start, ann.light_ann.v_end, SEG_LIGHT)
        )
        design_flags.append(np.zeros(len(pieces[-1]["restype"]), dtype=bool))

    # Epitope residues are not contiguous, so none of them is bonded to the
    # residue that happens to precede it in this flattened ordering.
    epi = ann.antigen.subset(ann.epitope_idx)
    pieces.append(
        {
            "N": epi.N,
            "CA": epi.CA,
            "C": epi.C,
            "restype": encode_sequence(epi.seq),
            "segment": np.full(len(epi), SEG_EPITOPE, dtype=np.int64),
            "resindex": ann.epitope_idx.astype(np.int64),
            "bonded_to_prev": np.zeros(len(epi), dtype=bool),
        }
    )
    design_flags.append(np.zeros(len(epi), dtype=bool))

    merged = {k: np.concatenate([p[k] for p in pieces]) for k in pieces[0]}
    design_mask = np.concatenate(design_flags)

    keep = _crop_indices(merged, design_mask, context_crop)
    merged = {k: v[keep] for k, v in merged.items()}
    design_mask = design_mask[keep]
    if design_mask.sum() == 0:
        return None

    # Centre on context only -- see the module docstring.
    centre = merged["CA"][~design_mask].mean(axis=0, keepdims=True)
    for atom in ("N", "CA", "C"):
        merged[atom] = merged[atom] - centre

    to_t = lambda x, dt: torch.as_tensor(np.ascontiguousarray(x), dtype=dt)  # noqa: E731
    frames = frames_from_backbone(
        to_t(merged["N"], torch.float32),
        to_t(merged["CA"], torch.float32),
        to_t(merged["C"], torch.float32),
    )
    return DesignExample(
        pdb_id=ann.pdb_id,
        frames=frames,
        restype=to_t(merged["restype"], torch.long),
        segment=to_t(merged["segment"], torch.long),
        resindex=to_t(merged["resindex"], torch.long),
        design_mask=to_t(design_mask, torch.bool),
        bonded_to_prev=to_t(merged["bonded_to_prev"], torch.bool),
        h3_seq=ann.h3_seq,
    )


def _crop_indices(
    merged: dict[str, np.ndarray], design_mask: np.ndarray, context_crop: int
) -> np.ndarray:
    """Design residues + anchors + the nearest ``context_crop`` other residues."""
    n = len(design_mask)
    design_idx = np.flatnonzero(design_mask)
    forced = set(design_idx.tolist())
    for anchor in range(1, N_ANCHORS + 1):
        forced.add(max(0, int(design_idx[0]) - anchor))
        forced.add(min(n - 1, int(design_idx[-1]) + anchor))

    cb = virtual_cb(merged["N"], merged["CA"], merged["C"])
    dist = np.linalg.norm(cb[:, None, :] - cb[None, design_idx, :], axis=-1).min(axis=1)
    candidates = [i for i in np.argsort(dist) if i not in forced]
    keep = sorted(forced | set(candidates[: max(0, context_crop)]))
    return np.asarray(keep, dtype=np.int64)


@dataclass
class Batch:
    """A padded batch. ``pad_mask`` is True for real residues."""

    pdb_ids: list[str]
    frames: Rigid  # (B, L)
    restype: torch.Tensor  # (B, L)
    segment: torch.Tensor
    resindex: torch.Tensor
    design_mask: torch.Tensor
    bonded_to_prev: torch.Tensor
    pad_mask: torch.Tensor
    h3_seqs: list[str]

    def __len__(self) -> int:
        return len(self.pdb_ids)

    @property
    def device(self) -> torch.device:
        return self.restype.device

    def to(self, device: torch.device | str) -> "Batch":
        return Batch(
            self.pdb_ids,
            self.frames.to(device),
            *[
                t.to(device)
                for t in (
                    self.restype,
                    self.segment,
                    self.resindex,
                    self.design_mask,
                    self.bonded_to_prev,
                    self.pad_mask,
                )
            ],
            self.h3_seqs,
        )

    def masked_restype(self) -> torch.Tensor:
        return torch.where(self.design_mask, torch.full_like(self.restype, MASK_TOKEN), self.restype)


def collate(examples: list[DesignExample]) -> Batch:
    """Pad a list of examples to a common length.

    Padded positions get identity frames rather than zeros. A zero rotation
    matrix is not a rotation, and the log map of one is undefined -- it would
    put NaNs into the loss even though the positions are masked out, because
    NaN * 0 is NaN.
    """
    B = len(examples)
    L = max(len(e) for e in examples)
    device = examples[0].restype.device

    rot = torch.eye(3, device=device).expand(B, L, 3, 3).clone()
    trans = torch.zeros(B, L, 3, device=device)
    ints = {
        name: torch.zeros(B, L, dtype=torch.long, device=device)
        for name in ("restype", "segment", "resindex")
    }
    bools = {
        name: torch.zeros(B, L, dtype=torch.bool, device=device)
        for name in ("design_mask", "bonded_to_prev", "pad_mask")
    }

    for i, ex in enumerate(examples):
        n = len(ex)
        rot[i, :n] = ex.frames.rot
        trans[i, :n] = ex.frames.trans
        for name in ints:
            ints[name][i, :n] = getattr(ex, name)
        for name in ("design_mask", "bonded_to_prev"):
            bools[name][i, :n] = getattr(ex, name)
        bools["pad_mask"][i, :n] = True

    return Batch(
        pdb_ids=[e.pdb_id for e in examples],
        frames=Rigid(rot, trans),
        h3_seqs=[e.h3_seq for e in examples],
        **ints,
        **bools,
    )


class DesignDataset(torch.utils.data.Dataset):
    """In-memory dataset of :class:`DesignExample`. The corpus is small enough."""

    def __init__(self, examples: list[DesignExample]):
        self.examples = examples

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, idx: int) -> DesignExample:
        return self.examples[idx]

    def loader(self, batch_size: int, shuffle: bool = True, generator=None):
        return torch.utils.data.DataLoader(
            self,
            batch_size=batch_size,
            shuffle=shuffle,
            collate_fn=collate,
            generator=generator,
            drop_last=False,
        )


def save_examples(examples: list[DesignExample], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        [
            {
                "pdb_id": e.pdb_id,
                "rot": e.frames.rot,
                "trans": e.frames.trans,
                "restype": e.restype,
                "segment": e.segment,
                "resindex": e.resindex,
                "design_mask": e.design_mask,
                "bonded_to_prev": e.bonded_to_prev,
                "h3_seq": e.h3_seq,
            }
            for e in examples
        ],
        path,
    )


def load_examples(path: str | Path) -> list[DesignExample]:
    raw = torch.load(Path(path), weights_only=True)
    return [
        DesignExample(
            pdb_id=d["pdb_id"],
            frames=Rigid(d["rot"], d["trans"]),
            restype=d["restype"],
            segment=d["segment"],
            resindex=d["resindex"],
            design_mask=d["design_mask"],
            bonded_to_prev=d["bonded_to_prev"],
            h3_seq=d["h3_seq"],
        )
        for d in raw
    ]


def mask_segment(batch: Batch, segment_id: int) -> Batch:
    """Hide a whole segment by clearing its padding mask.

    Used for the no-epitope ablation. Clearing ``pad_mask`` rather than
    rebuilding the batch keeps tensor shapes identical, so the ablation and the
    full model see the same batches in the same order with the same random
    draws -- the comparison then isolates the conditioning signal instead of
    confounding it with a different data order.
    """
    keep = batch.pad_mask & (batch.segment != segment_id)
    return Batch(
        pdb_ids=batch.pdb_ids,
        frames=batch.frames,
        restype=batch.restype,
        segment=batch.segment,
        resindex=batch.resindex,
        design_mask=batch.design_mask & keep,
        bonded_to_prev=batch.bonded_to_prev & keep,
        pad_mask=keep,
        h3_seqs=batch.h3_seqs,
    )
