"""mmCIF parsing down to the only things the model needs: sequence and N/CA/C.

Crystal structures are messy in ways that quietly corrupt a training set:
alternate conformations, unresolved side chains, missing loops, non-standard
residues, multiple models. Each is handled explicitly here, and residues that
cannot be represented are dropped rather than filled with zeros -- a zeroed
coordinate is a point at the origin, which looks like a real atom to a loss
function.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import biotite.structure as struc
import numpy as np
from biotite.structure.io.pdbx import CIFFile, get_structure

log = logging.getLogger(__name__)

AA_THREE_TO_ONE = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C",
    "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I",
    "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P",
    "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
}

# Alphabet used throughout the model. X absorbs non-standard residues; MASK
# marks positions whose identity the model is not allowed to see.
RESTYPES = "ACDEFGHIKLMNPQRSTVWYX"
MASK_TOKEN = len(RESTYPES)
VOCAB_SIZE = len(RESTYPES) + 1
RESTYPE_TO_IDX = {aa: i for i, aa in enumerate(RESTYPES)}

# Peptide-bond CA-CA distance is ~3.80 A. Anything well beyond that means
# unmodelled residues in between, i.e. a chain break.
CA_CA_BREAK_THRESHOLD = 4.5


@dataclass
class ParsedChain:
    """One polypeptide chain, reduced to backbone frames' worth of information."""

    pdb_id: str
    chain_id: str
    seq: str
    res_ids: np.ndarray  # (L,) author residue numbers
    N: np.ndarray  # (L, 3)
    CA: np.ndarray  # (L, 3)
    C: np.ndarray  # (L, 3)

    def __len__(self) -> int:
        return len(self.seq)

    def chain_breaks(self) -> np.ndarray:
        """Boolean ``(L-1,)``: is there a break between residue i and i+1?

        Flags both large CA-CA jumps and non-consecutive residue numbering.
        Either one means the two residues are not actually bonded, which the
        model must know -- otherwise it learns to bridge gaps that are
        artefacts of crystallography.
        """
        if len(self) < 2:
            return np.zeros(0, dtype=bool)
        gap = np.linalg.norm(self.CA[1:] - self.CA[:-1], axis=-1) > CA_CA_BREAK_THRESHOLD
        nonconsecutive = np.diff(self.res_ids) != 1
        return gap | nonconsecutive

    def subset(self, idx: np.ndarray) -> "ParsedChain":
        idx = np.asarray(idx)
        return ParsedChain(
            self.pdb_id,
            self.chain_id,
            "".join(np.asarray(list(self.seq))[idx]),
            self.res_ids[idx],
            self.N[idx],
            self.CA[idx],
            self.C[idx],
        )


def _one_letter(res_name: str) -> str:
    return AA_THREE_TO_ONE.get(res_name.upper(), "X")


def parse_structure(path: str | Path, min_length: int = 20) -> list[ParsedChain]:
    """Parse an mmCIF into chains with complete N/CA/C backbones.

    Takes the first model and, where alternate conformations exist, the first
    altloc. Residues missing any of N, CA or C are dropped.
    """
    path = Path(path)
    pdb_id = path.stem.upper()
    try:
        cif = CIFFile.read(str(path))
        atoms = get_structure(cif, model=1, altloc="first")
    except Exception as exc:  # noqa: BLE001 - parser raises many concrete types
        log.warning("could not parse %s: %s", path.name, exc)
        return []

    atoms = atoms[struc.filter_amino_acids(atoms) & ~atoms.hetero]
    if atoms.array_length() == 0:
        return []

    chains: list[ParsedChain] = []
    for chain_id in struc.get_chains(atoms):
        chain = atoms[atoms.chain_id == chain_id]
        parsed = _parse_chain(pdb_id, str(chain_id), chain)
        if parsed is not None and len(parsed) >= min_length:
            chains.append(parsed)
    return chains


def _parse_chain(pdb_id: str, chain_id: str, chain: struc.AtomArray) -> ParsedChain | None:
    """Collect N/CA/C per residue, keeping only residues where all three exist."""
    seq: list[str] = []
    res_ids: list[int] = []
    coords: list[np.ndarray] = []

    # starts[i]:starts[i+1] delimits residue i, which correctly keeps residues
    # that share an author number but differ by insertion code apart.
    starts = struc.get_residue_starts(chain, add_exclusive_stop=True)
    for lo, hi in zip(starts[:-1], starts[1:]):
        residue = chain[lo:hi]
        try:
            backbone = [
                residue.coord[residue.atom_name == name][0] for name in ("N", "CA", "C")
            ]
        except IndexError:
            continue  # incomplete backbone
        stacked = np.stack(backbone)
        if not np.isfinite(stacked).all():
            continue
        seq.append(_one_letter(str(residue.res_name[0])))
        res_ids.append(int(residue.res_id[0]))
        coords.append(stacked)

    if not coords:
        return None

    stacked = np.stack(coords).astype(np.float32)  # (L, 3, 3)
    return ParsedChain(
        pdb_id=pdb_id,
        chain_id=chain_id,
        seq="".join(seq),
        res_ids=np.asarray(res_ids, dtype=np.int64),
        N=stacked[:, 0],
        CA=stacked[:, 1],
        C=stacked[:, 2],
    )


def encode_sequence(seq: str) -> np.ndarray:
    """One-letter sequence -> integer indices, with unknowns mapped to X."""
    return np.asarray([RESTYPE_TO_IDX.get(aa, RESTYPE_TO_IDX["X"]) for aa in seq], dtype=np.int64)


def decode_sequence(idx: np.ndarray) -> str:
    """Integer indices -> one-letter sequence. MASK renders as ``-``."""
    return "".join("-" if int(i) == MASK_TOKEN else RESTYPES[int(i)] for i in np.asarray(idx).reshape(-1))
