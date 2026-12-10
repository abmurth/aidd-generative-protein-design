"""Baselines, including the ones that are inconvenient.

Every number the model produces is meaningless without something to compare it
to, and the comparison has to include methods that could plausibly win. Four
reference points, each answering a different objection:

``prior``
    The untrained prior: uniform rotations, Gaussian translations. If the
    trained model cannot beat this, it has learned nothing. Reporting it costs
    nothing and it is the single most informative row in the table.

``linear``
    CA atoms spaced evenly along the straight line between the loop's two
    anchors, with random orientations. A deliberately stupid method that
    nonetheless closes the loop and gets the peptide spacing right -- so it
    beats a weak generative model on exactly the metrics people like to quote.
    Including it is what keeps "our loop closes!" from sounding impressive.

``native``
    The crystal structure itself, scored by the same pipeline. An oracle
    ceiling, and also a check on the metrics: if the native backbone does not
    score well on closure and Ramachandran, the metric is wrong, not the
    native.

``pssm`` / ``uniform`` / ``esm``
    Sequence-only baselines. A position-specific scoring matrix over training
    CDR-H3s captures everything you can know about loop sequences without
    looking at the structure -- so it is the number an inverse-folding model
    has to beat to have earned its structural input.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
import torch

from .data.dataset import Batch, DesignExample
from .data.pdb import RESTYPES, decode_sequence
from .geometry import Rigid, random_rotation
from .model.flow import design_centre, sample_prior
from .rng import randint, randn
from .model.flow import FlowConfig

log = logging.getLogger(__name__)

CA_CA_IDEAL = 3.80


# --- structure baselines ------------------------------------------------
class PriorStructure:
    """Draw design frames straight from the flow's prior."""

    name = "prior"

    def __init__(self, cfg: FlowConfig | None = None):
        self.cfg = cfg or FlowConfig()

    def sample(self, batch: Batch, generator: torch.Generator | None = None) -> Rigid:
        return sample_prior(batch, self.cfg, generator)


class LinearInterpStructure:
    """Place the loop on the straight line between its anchors.

    Orientations are random, so this scores badly on anything orientational
    while scoring well on closure and bond spacing -- which is the point.
    """

    name = "linear"

    def sample(self, batch: Batch, generator: torch.Generator | None = None) -> Rigid:
        rot = batch.frames.rot.clone()
        trans = batch.frames.trans.clone()
        dtype, device = trans.dtype, trans.device

        for b in range(len(batch)):
            idx = torch.nonzero(batch.design_mask[b], as_tuple=False).squeeze(-1)
            if idx.numel() == 0:
                continue
            lo, hi = int(idx[0]), int(idx[-1])
            k = idx.numel()
            # Anchors: the framework residues either side of the loop. Fall
            # back to the context centroid if the loop runs to a chain end.
            start = trans[b, lo - 1] if lo > 0 else design_centre(batch)[b]
            end = trans[b, hi + 1] if hi + 1 < trans.shape[1] else design_centre(batch)[b]

            steps = torch.linspace(0.0, 1.0, k + 2, device=device, dtype=dtype)[1:-1]
            path = start[None] + steps[:, None] * (end - start)[None]

            # Rescale so consecutive points sit at the peptide-bond distance,
            # which the raw interpolation only achieves by coincidence.
            span = float((end - start).norm())
            if span > 1e-6:
                needed = CA_CA_IDEAL * (k + 1)
                if needed > span:
                    # The line is too short: bow the path out sideways.
                    direction = (end - start) / span
                    perp = torch.linalg.cross(
                        direction, randn(3, dtype=dtype, device=device, generator=generator)
                    )
                    perp = perp / perp.norm().clamp_min(1e-6)
                    bulge = float(np.sqrt(max(needed**2 - span**2, 0.0))) / (2 * (k + 1))
                    arch = torch.sin(steps * np.pi)[:, None] * perp[None] * bulge * k
                    path = path + arch

            trans[b, idx] = path
            rot[b, idx] = random_rotation((k,), device=device, dtype=dtype, generator=generator)

        return Rigid(rot, trans)


class NativeStructure:
    """The crystal conformation: an oracle ceiling."""

    name = "native"

    def sample(self, batch: Batch, generator: torch.Generator | None = None) -> Rigid:
        return batch.frames


# --- sequence baselines -------------------------------------------------
@dataclass
class UniformSequence:
    """Residues drawn uniformly at random. The absolute floor."""

    name: str = "uniform"

    def fit(self, examples: list[DesignExample]) -> "UniformSequence":
        return self

    def sample(
        self, frames: Rigid, batch: Batch, generator: torch.Generator | None = None
    ) -> list[str]:
        out = []
        rng = np.random.default_rng(
            int(randint(0, 2**31 - 1, (1,), generator=generator).item())
        )
        for b in range(len(batch)):
            k = int(batch.design_mask[b].sum())
            out.append("".join(rng.choice(list(RESTYPES[:20]), size=k)))
        return out


class PSSMSequence:
    """Position-specific scoring matrix over training CDR-H3 loops.

    Positions are indexed from both termini: CDR-H3s vary in length, but the
    residues just inside each anchor are far more conserved than the middle, so
    indexing from the start alone would blur the two ends together. Counts are
    pooled over lengths with a Dirichlet prior, since per-length matrices would
    be fit on a handful of loops each.
    """

    name = "pssm"

    def __init__(self, pseudocount: float = 1.0, n_terminal_positions: int = 4):
        self.pseudocount = pseudocount
        self.n_term = n_terminal_positions
        self.n_table: np.ndarray | None = None
        self.c_table: np.ndarray | None = None
        self.middle: np.ndarray | None = None

    def fit(self, examples: list[DesignExample]) -> "PSSMSequence":
        n_aa = 20
        n_counts = np.full((self.n_term, n_aa), self.pseudocount)
        c_counts = np.full((self.n_term, n_aa), self.pseudocount)
        mid_counts = np.full(n_aa, self.pseudocount)

        for ex in examples:
            seq = ex.h3_seq
            for i, aa in enumerate(seq):
                j = RESTYPES.find(aa)
                if j < 0 or j >= n_aa:
                    continue
                if i < self.n_term:
                    n_counts[i, j] += 1
                elif len(seq) - 1 - i < self.n_term:
                    c_counts[len(seq) - 1 - i, j] += 1
                else:
                    mid_counts[j] += 1

        self.n_table = n_counts / n_counts.sum(axis=1, keepdims=True)
        self.c_table = c_counts / c_counts.sum(axis=1, keepdims=True)
        self.middle = mid_counts / mid_counts.sum()
        return self

    def _probs(self, i: int, length: int) -> np.ndarray:
        assert self.n_table is not None and self.c_table is not None and self.middle is not None
        if i < self.n_term:
            return self.n_table[i]
        if length - 1 - i < self.n_term:
            return self.c_table[length - 1 - i]
        return self.middle

    def sample(
        self, frames: Rigid, batch: Batch, generator: torch.Generator | None = None
    ) -> list[str]:
        if self.n_table is None:
            raise RuntimeError("PSSMSequence.fit must be called before sampling")
        rng = np.random.default_rng(
            int(randint(0, 2**31 - 1, (1,), generator=generator).item())
        )
        alphabet = list(RESTYPES[:20])
        out = []
        for b in range(len(batch)):
            k = int(batch.design_mask[b].sum())
            out.append("".join(rng.choice(alphabet, p=self._probs(i, k)) for i in range(k)))
        return out


class NativeSequence:
    """The native CDR-H3 sequence: an oracle ceiling for recovery."""

    name = "native-seq"

    def fit(self, examples: list[DesignExample]) -> "NativeSequence":
        return self

    def sample(
        self, frames: Rigid, batch: Batch, generator: torch.Generator | None = None
    ) -> list[str]:
        return [
            decode_sequence(batch.restype[b][batch.design_mask[b]].cpu().numpy())
            for b in range(len(batch))
        ]


class ESMSequence:
    """ESM-2 masked infill: a protein language model with no structural input.

    The interesting control. A pLM has seen far more sequence than this project
    ever will, so if it matches the inverse-folding head, the structural
    conditioning is not earning its place. It is a sequence-only model by
    construction: it sees the framework around the loop, not the epitope.

    Optional, and skipped with a clear message if ``transformers`` is missing
    or the weights cannot be downloaded -- a benchmark that dies because an
    optional baseline is unavailable is worse than one that records why a row
    is blank.
    """

    name = "esm"

    def __init__(self, model_name: str = "facebook/esm2_t12_35M_UR50D"):
        self.model_name = model_name
        self.available = False
        self.tokenizer = None
        self.model = None

    def fit(self, examples: list[DesignExample]) -> "ESMSequence":
        try:
            from transformers import AutoModelForMaskedLM, AutoTokenizer

            self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
            self.model = AutoModelForMaskedLM.from_pretrained(self.model_name).eval()
            self.available = True
        except Exception as exc:  # noqa: BLE001 - import, network or cache failure
            log.warning("ESM baseline unavailable (%s); it will be reported as skipped", exc)
            self.available = False
        return self

    @torch.no_grad()
    def sample(
        self, frames: Rigid, batch: Batch, generator: torch.Generator | None = None
    ) -> list[str]:
        """Infill the loop one residue at a time, most-confident first.

        Decoding all masked positions at once with independent argmax is the
        obvious implementation and it is a strawman: a masked language model
        conditions each prediction on the *other* positions being known, so
        filling a dozen adjacent masks simultaneously collapses to a run of
        whichever residue is individually most likely (this returned ``LLLL``
        for a four-residue loop). Iterative decoding -- fill the single most
        confident position, re-run with it revealed, repeat -- is how such a
        model is meant to be used, and it costs K forward passes on a 35M
        parameter network.

        A baseline is only informative if it is the strongest honest version of
        itself. Beating a crippled one proves nothing.
        """
        if not self.available:
            return ["" for _ in range(len(batch))]
        assert self.tokenizer is not None and self.model is not None

        out = []
        for b in range(len(batch)):
            keep = (batch.segment[b] == 0) & batch.pad_mask[b]
            chars = list(decode_sequence(batch.restype[b][keep].cpu().numpy()))
            design_positions = [
                i for i, flag in enumerate(batch.design_mask[b][keep].tolist()) if flag
            ]
            for i in design_positions:
                chars[i] = self.tokenizer.mask_token

            remaining = set(design_positions)
            while remaining:
                enc = self.tokenizer(" ".join(chars), return_tensors="pt")
                logits = self.model(**enc).logits[0]
                probs = torch.softmax(logits, dim=-1)

                # Offset by one for the leading <cls> token.
                best = None
                for i in remaining:
                    p, token_id = probs[i + 1].max(-1)
                    aa = self.tokenizer.convert_ids_to_tokens([int(token_id)])[0]
                    if aa not in RESTYPES[:20]:
                        # Ignore special tokens; take the best real residue.
                        order = probs[i + 1].argsort(descending=True)
                        for candidate in order.tolist():
                            aa = self.tokenizer.convert_ids_to_tokens([candidate])[0]
                            if aa in RESTYPES[:20]:
                                p = probs[i + 1, candidate]
                                break
                    if best is None or float(p) > best[0]:
                        best = (float(p), i, aa)

                assert best is not None
                _, position, residue = best
                chars[position] = residue
                remaining.discard(position)

            out.append("".join(chars[i] for i in design_positions))
        return out
