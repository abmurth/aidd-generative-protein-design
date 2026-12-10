"""Finding the thing we want to design: CDR-H3, and the epitope it binds.

No ANARCI dependency. Antibody V domains are recognised from two landmarks
that are conserved across essentially all heavy chains:

* the second framework cysteine (Kabat H92), which forms the domain's internal
  disulfide; and
* the J-region ``W-G-x-G`` motif (Kabat H103-106) that closes the domain.

Kabat CDR-H3 is then everything strictly between them, starting three residues
after the cysteine (the familiar ``C-A-R`` / ``C-A-K``) and ending just before
the tryptophan. Light chains carry ``F-G-x-G`` instead of ``W-G-x-G`` at the
equivalent position, which is what separates heavy from light here.

This is a heuristic. It is checked, not trusted: every candidate is verified to
have a contiguous loop, plausible length, and real contacts to an antigen, and
anything that fails is discarded with a recorded reason. The rejection counts
are reported by ``aidd build`` so the yield is visible rather than assumed.
"""

from __future__ import annotations

import logging
import re
from collections import Counter
from dataclasses import dataclass, field

import numpy as np

from .pdb import ParsedChain

log = logging.getLogger(__name__)

J_HEAVY = re.compile(r"WG[A-Z]G")
J_LIGHT = re.compile(r"FG[A-Z]G")

# Kabat offsets from the landmarks.
CYS_TO_H3_START = 3
# Search window for the framework cysteine, counting back from the J motif.
CYS_SEARCH_WINDOW = 35

MIN_H3_LENGTH = 3
MAX_H3_LENGTH = 25
# CDR-L3 is far less variable in length than CDR-H3: almost all are 7-11.
MIN_L3_LENGTH = 5
MAX_L3_LENGTH = 15
MIN_V_DOMAIN_LENGTH = 85
# Residues of framework 4 to keep after the J motif's tryptophan.
FR4_TAIL = 11

# An epitope residue is an antigen residue whose virtual CB is within this
# distance of a CB in the designed loop. 10 A on CB is the usual definition of
# a contact for interface work; it is generous enough to survive the loop
# moving, which matters because the loop is what we are redesigning.
EPITOPE_CB_CUTOFF = 10.0
MIN_EPITOPE_RESIDUES = 5


def virtual_cb(N: np.ndarray, CA: np.ndarray, C: np.ndarray) -> np.ndarray:
    """NumPy twin of :func:`aidd.geometry.frames.ideal_cb`."""
    b = CA - N
    c = C - CA
    a = np.cross(b, c)
    return -0.58273431 * a + 0.56802827 * b - 0.54067466 * c + CA


@dataclass
class ChainAnnotation:
    """Where the V domain and (for heavy chains) CDR-H3 sit in a chain."""

    kind: str  # "heavy" or "light"
    v_start: int
    v_end: int  # exclusive
    h3_start: int | None = None
    h3_end: int | None = None  # exclusive

    @property
    def h3_slice(self) -> slice:
        if self.h3_start is None or self.h3_end is None:
            raise ValueError("chain has no annotated CDR-H3")
        return slice(self.h3_start, self.h3_end)


def annotate_chain(chain: ParsedChain) -> ChainAnnotation | None:
    """Classify a chain as a heavy or light V domain, or return ``None``.

    For heavy chains the CDR-H3 bounds are included. When several J motifs
    match -- which happens in Fab constructs containing constant domains -- the
    first one with a plausible loop wins, since the V domain precedes the rest.
    """
    seq = chain.seq
    if len(seq) < MIN_V_DOMAIN_LENGTH:
        return None

    for match in J_HEAVY.finditer(seq):
        w = match.start()
        lo = max(0, w - CYS_SEARCH_WINDOW)
        cys_rel = seq[lo:w].rfind("C")
        if cys_rel < 0:
            continue
        h3_start = lo + cys_rel + CYS_TO_H3_START
        h3_end = w
        if not (MIN_H3_LENGTH <= h3_end - h3_start <= MAX_H3_LENGTH):
            continue
        v_end = min(len(seq), w + FR4_TAIL)
        if v_end - 0 < MIN_V_DOMAIN_LENGTH:
            continue
        return ChainAnnotation("heavy", 0, v_end, h3_start, h3_end)

    # Light chains get the same two-landmark test, not just the J motif.
    # ``F-G-x-G`` alone is a four-residue pattern that turns up by chance in
    # plenty of ordinary proteins: requiring only that would classify antigens
    # as light chains, and an antigen filed under "light chain" is an antigen
    # the complex no longer has. The conserved cysteine and a plausible CDR-L3
    # length are what make the match specific.
    for match in J_LIGHT.finditer(seq):
        f = match.start()
        lo = max(0, f - CYS_SEARCH_WINDOW)
        cys_rel = seq[lo:f].rfind("C")
        if cys_rel < 0:
            continue
        l3_start = lo + cys_rel + CYS_TO_H3_START
        if not (MIN_L3_LENGTH <= f - l3_start <= MAX_L3_LENGTH):
            continue
        v_end = min(len(seq), f + FR4_TAIL)
        if v_end >= MIN_V_DOMAIN_LENGTH:
            return ChainAnnotation("light", 0, v_end)

    return None


@dataclass
class ComplexAnnotation:
    """A usable training example's worth of chain roles, before tensorisation."""

    pdb_id: str
    heavy: ParsedChain
    heavy_ann: ChainAnnotation
    light: ParsedChain | None
    light_ann: ChainAnnotation | None
    antigen: ParsedChain
    epitope_idx: np.ndarray  # indices into `antigen`

    @property
    def h3_seq(self) -> str:
        return self.heavy.seq[self.heavy_ann.h3_slice]


@dataclass
class RejectionLog:
    """Why candidate structures were thrown out. Printed after a build."""

    counts: Counter = field(default_factory=Counter)

    def add(self, reason: str) -> None:
        self.counts[reason] += 1

    def summary(self) -> str:
        if not self.counts:
            return "no structures rejected"
        total = sum(self.counts.values())
        lines = [f"rejected {total} structures:"]
        lines += [f"  {n:5d}  {reason}" for reason, n in self.counts.most_common()]
        return "\n".join(lines)


def annotate_complex(
    chains: list[ParsedChain],
    rejections: RejectionLog | None = None,
    epitope_cutoff: float = EPITOPE_CB_CUTOFF,
    min_epitope: int = MIN_EPITOPE_RESIDUES,
) -> ComplexAnnotation | None:
    """Pick out heavy chain, light chain and antigen from a parsed structure.

    Returns ``None`` unless the structure really is an antibody bound to
    something: a heavy V domain with an intact CDR-H3, and a non-immunoglobulin
    chain making enough contacts with that loop to condition on.
    """
    rejections = rejections if rejections is not None else RejectionLog()
    if not chains:
        rejections.add("no parsable protein chains")
        return None
    pdb_id = chains[0].pdb_id

    annotations = {c.chain_id: annotate_chain(c) for c in chains}
    heavies = [c for c in chains if annotations[c.chain_id] and annotations[c.chain_id].kind == "heavy"]
    lights = [c for c in chains if annotations[c.chain_id] and annotations[c.chain_id].kind == "light"]
    others = [c for c in chains if annotations[c.chain_id] is None]

    if not heavies:
        rejections.add("no heavy-chain V domain found")
        return None
    if not others:
        rejections.add("no candidate antigen chain (all chains look like Ig domains)")
        return None

    # Try each heavy chain; the first that yields a contiguous loop with a
    # contacting antigen wins.
    for heavy in heavies:
        ann = annotations[heavy.chain_id]
        assert ann is not None and ann.h3_start is not None

        breaks = heavy.chain_breaks()
        # A break anywhere inside the loop, or at either anchor, is fatal: the
        # loop's true conformation is partly unobserved.
        lo, hi = ann.h3_start, ann.h3_end
        if lo == 0 or hi >= len(heavy):
            rejections.add("CDR-H3 touches the end of the modelled chain")
            continue
        if breaks[lo - 1 : hi].any():
            rejections.add("unmodelled residues inside CDR-H3")
            continue

        loop = heavy.subset(np.arange(lo, hi))
        loop_cb = virtual_cb(loop.N, loop.CA, loop.C)

        best = None
        for antigen in others:
            ag_cb = virtual_cb(antigen.N, antigen.CA, antigen.C)
            dist = np.linalg.norm(ag_cb[:, None, :] - loop_cb[None, :, :], axis=-1)
            contact = np.flatnonzero((dist < epitope_cutoff).any(axis=1))
            if len(contact) >= min_epitope and (best is None or len(contact) > len(best[1])):
                best = (antigen, contact)

        if best is None:
            rejections.add(f"no antigen chain within {epitope_cutoff:g} A of CDR-H3")
            continue

        light = lights[0] if lights else None
        return ComplexAnnotation(
            pdb_id=pdb_id,
            heavy=heavy,
            heavy_ann=ann,
            light=light,
            light_ann=annotations[light.chain_id] if light else None,
            antigen=best[0],
            epitope_idx=best[1],
        )

    return None
