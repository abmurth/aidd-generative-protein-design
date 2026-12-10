"""Sequence design: given a backbone, what residues could fold into it?

The posting asks for sequences *and* structures. Generating both at once is one
option; the other, taken here, is to factor the problem as
``p(structure | context) * p(sequence | structure, context)`` and train a small
inverse-folding head for the second factor. Factoring is the better trade at
this scale: the structure model gets the whole capacity budget for geometry,
and the sequence head is cheap to train and easy to evaluate on its own, since
native sequence recovery on crystal backbones is a directly measurable number.

The head is autoregressive along the loop. Residue identities within a CDR are
strongly correlated -- charge pairs, prolines setting backbone turns, cysteines
pairing or not -- and an independent-per-position model cannot represent that
at all.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from ..data.dataset import Batch
from ..data.pdb import MASK_TOKEN, RESTYPES, VOCAB_SIZE
from ..geometry import Rigid
from ..rng import multinomial
from .denoiser import FeatureEmbedder
from .ipa import InvariantPointAttention

N_RESTYPES = len(RESTYPES)


def gather_design(x: torch.Tensor, design_mask: torch.Tensor, max_k: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Pack the design positions of ``x`` into ``(B, max_k, ...)``.

    Loops differ in length, so this returns a validity mask alongside the
    packed tensor. Positions keep their N-to-C order, which is the order the
    autoregressive decoder factorises along.
    """
    B = x.shape[0]
    out = x.new_zeros((B, max_k) + x.shape[2:])
    valid = torch.zeros(B, max_k, dtype=torch.bool, device=x.device)
    for b in range(B):
        idx = torch.nonzero(design_mask[b], as_tuple=False).squeeze(-1)[:max_k]
        out[b, : len(idx)] = x[b, idx]
        valid[b, : len(idx)] = True
    return out, valid


class InverseFoldingHead(nn.Module):
    """Encodes a backbone with IPA, then decodes the loop sequence left to right."""

    def __init__(
        self,
        c_s: int = 128,
        c_z: int = 64,
        n_blocks: int = 3,
        n_heads: int = 4,
        c_head: int = 16,
        n_points: int = 4,
        max_loop_length: int = 32,
        n_decoder_layers: int = 2,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.embedder = FeatureEmbedder(c_s, c_z)
        self.ipa_norms = nn.ModuleList(nn.LayerNorm(c_s) for _ in range(n_blocks))
        self.ipa_blocks = nn.ModuleList(
            InvariantPointAttention(c_s, c_z, n_heads, c_head, n_points, n_points)
            for _ in range(n_blocks)
        )
        self.max_loop_length = max_loop_length

        # Dropout on the structural features and the previous-residue
        # embedding. With a few hundred training loops this head will otherwise
        # reach ~99% recovery on train and ~33% on validation: it memorises the
        # training CDR-H3s outright. Dropout is the cheapest available brake;
        # the real fix is more data.
        self.feat_dropout = nn.Dropout(dropout)
        self.prev_emb = nn.Embedding(VOCAB_SIZE, c_s)
        self.pos_emb = nn.Embedding(max_loop_length, c_s)
        self.decoder = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(
                d_model=c_s,
                nhead=n_heads,
                dim_feedforward=c_s * 2,
                dropout=dropout,
                batch_first=True,
                norm_first=True,
                activation="gelu",
            ),
            num_layers=n_decoder_layers,
            enable_nested_tensor=False,
        )
        self.to_logits = nn.Linear(c_s, N_RESTYPES)

    def encode(self, frames: Rigid, batch: Batch) -> torch.Tensor:
        """Per-residue structural features. Design identities stay hidden."""
        t = torch.ones(len(batch), device=frames.device, dtype=frames.dtype)
        s, z = self.embedder(
            batch.masked_restype(),
            batch.segment,
            batch.resindex,
            batch.design_mask,
            batch.bonded_to_prev,
            batch.pad_mask,
            frames,
            t,
        )
        for norm, ipa in zip(self.ipa_norms, self.ipa_blocks):
            s = s + ipa(norm(s), z, frames, batch.pad_mask)
        return s

    def _decode(self, struct_feats: torch.Tensor, prev_tokens: torch.Tensor) -> torch.Tensor:
        """Causal decode over packed loop positions -> logits ``(B, K, 21)``."""
        K = struct_feats.shape[1]
        pos = torch.arange(K, device=struct_feats.device)
        h = self.feat_dropout(struct_feats) + self.prev_emb(prev_tokens) + self.pos_emb(pos)[None]
        causal = torch.triu(
            torch.ones(K, K, dtype=torch.bool, device=struct_feats.device), diagonal=1
        )
        return self.to_logits(self.decoder(h, mask=causal))

    def forward(self, frames: Rigid, batch: Batch) -> dict[str, torch.Tensor]:
        """Teacher-forced training step. Returns loss, recovery and perplexity."""
        s = self.encode(frames, batch)
        K = min(self.max_loop_length, int(batch.design_mask.sum(1).max().item()))
        struct_feats, valid = gather_design(s, batch.design_mask, K)
        target, _ = gather_design(batch.restype[..., None], batch.design_mask, K)
        target = target.squeeze(-1)

        # Shift right: position k is conditioned on the true residues before it.
        # The first position sees MASK, which is the start-of-loop token.
        prev = torch.cat(
            [torch.full_like(target[:, :1], MASK_TOKEN), target[:, :-1]], dim=1
        )
        logits = self._decode(struct_feats, prev)

        flat_logits = logits.reshape(-1, N_RESTYPES)
        flat_target = target.reshape(-1)
        flat_valid = valid.reshape(-1)
        ce = nn.functional.cross_entropy(
            flat_logits[flat_valid], flat_target[flat_valid], reduction="mean"
        )
        with torch.no_grad():
            pred = flat_logits[flat_valid].argmax(-1)
            recovery = (pred == flat_target[flat_valid]).float().mean()
        return {"loss": ce, "recovery": recovery.detach(), "perplexity": ce.detach().exp()}

    @torch.no_grad()
    def generate(
        self,
        frames: Rigid,
        batch: Batch,
        temperature: float = 1.0,
        generator: torch.Generator | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Sample loop sequences. Returns packed tokens ``(B, K)`` and validity.

        ``temperature = 0`` takes the argmax. Higher temperatures trade native
        likeness for diversity, which is the knob the diversity/novelty metrics
        in :mod:`aidd.eval` are there to characterise.
        """
        self.eval()
        s = self.encode(frames, batch)
        K = min(self.max_loop_length, int(batch.design_mask.sum(1).max().item()))
        struct_feats, valid = gather_design(s, batch.design_mask, K)

        tokens = torch.full(
            (struct_feats.shape[0], K), MASK_TOKEN, dtype=torch.long, device=s.device
        )
        for k in range(K):
            prev = torch.cat(
                [torch.full_like(tokens[:, :1], MASK_TOKEN), tokens[:, :-1]], dim=1
            )
            logits = self._decode(struct_feats, prev)[:, k]
            if temperature <= 0:
                nxt = logits.argmax(-1)
            else:
                probs = torch.softmax(logits / temperature, dim=-1)
                nxt = multinomial(probs, 1, generator=generator).squeeze(-1)
            tokens[:, k] = nxt
        return tokens, valid
