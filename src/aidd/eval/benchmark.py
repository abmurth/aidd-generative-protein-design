"""The benchmark: every method, every metric, one table.

Structure of a run. For each held-out complex, generate ``n_samples`` designs
with each method, score every design, and summarise. Diversity is measured
*within* each complex's set of designs and then averaged across complexes --
averaging over a pool of designs for different targets would report the
obvious fact that different epitopes get different loops, which is not what
the metric is for.

Every method is driven by the same seeded generator sequence, so methods see
the same targets in the same order, and re-running reproduces the table.

What the table is for: making it hard to fool yourself. A single method with a
single metric can always be made to look good. The rows include an untrained
prior, a deliberately crude geometric baseline, and the crystal structure
itself; the columns include diversity and novelty next to accuracy. A result
only counts if it survives all of them at once.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
import torch

from ..baselines import (
    ESMSequence,
    LinearInterpStructure,
    NativeSequence,
    NativeStructure,
    PriorStructure,
    PSSMSequence,
    UniformSequence,
)
from ..data.build import load_cached
from ..data.dataset import SEG_EPITOPE, Batch, DesignExample, collate, mask_segment
from ..data.pdb import decode_sequence
from ..geometry import Rigid
from ..model import FlowConfig, FlowMatcher
from ..model.diffusion import DiffusionConfig, FrameDiffusion
from ..utils import (
    Config,
    format_table,
    make_generator,
    pick_device,
    write_csv,
    write_json,
)
from . import metrics as M

log = logging.getLogger(__name__)


@dataclass
class Method:
    """One row of the benchmark: how to get a backbone, and how to get a sequence."""

    name: str
    structure: Callable[[Batch, torch.Generator | None], Rigid]
    sequence: Callable[[Rigid, Batch, torch.Generator | None], list[str]]
    note: str = ""


def trained_structure(denoiser, process, n_steps: int):
    def sample(batch: Batch, generator: torch.Generator | None) -> Rigid:
        return process.sample(denoiser, batch, n_steps=n_steps, generator=generator)

    return sample


def trained_sequence(ifold, temperature: float):
    def sample(frames: Rigid, batch: Batch, generator: torch.Generator | None) -> list[str]:
        tokens, valid = ifold.generate(frames, batch, temperature=temperature, generator=generator)
        return [
            decode_sequence(tokens[b][valid[b]].cpu().numpy()) for b in range(tokens.shape[0])
        ]

    return sample


def build_methods(
    denoiser,
    ifold,
    cfg: Config,
    train_examples: list[DesignExample],
    include_esm: bool = False,
    extra: dict[str, tuple] | None = None,
) -> list[Method]:
    """Assemble the benchmark rows."""
    process = (
        FlowMatcher(FlowConfig(trans_prior_scale=cfg.train.trans_prior_scale))
        if cfg.train.process == "flow"
        else FrameDiffusion(DiffusionConfig(trans_prior_scale=cfg.train.trans_prior_scale))
    )
    model_structure = trained_structure(denoiser, process, cfg.eval.n_steps)
    model_sequence = trained_sequence(ifold, cfg.eval.temperature)

    prior = PriorStructure(FlowConfig(trans_prior_scale=cfg.train.trans_prior_scale))
    linear = LinearInterpStructure()
    native = NativeStructure()
    pssm = PSSMSequence().fit(train_examples)
    uniform = UniformSequence().fit(train_examples)
    native_seq = NativeSequence().fit(train_examples)

    methods = [
        Method(
            f"{cfg.train.process} + inverse folding",
            model_structure,
            model_sequence,
            "this project",
        ),
        Method("prior + inverse folding", prior.sample, model_sequence, "untrained structure"),
        Method("linear + inverse folding", linear.sample, model_sequence, "geometric baseline"),
        Method("native + inverse folding", native.sample, model_sequence, "oracle backbone"),
        Method("native + PSSM", native.sample, pssm.sample, "sequence-only baseline"),
        Method("native + uniform", native.sample, uniform.sample, "sequence floor"),
        Method("native + native sequence", native.sample, native_seq.sample, "oracle ceiling"),
    ]

    if include_esm:
        esm = ESMSequence().fit(train_examples)
        methods.append(Method("native + ESM-2 infill", native.sample, esm.sample, "pLM, no structure"))

    for name, (structure_fn, sequence_fn) in (extra or {}).items():
        methods.append(Method(name, structure_fn, sequence_fn, "ablation"))

    return methods


def _score_group(
    frames: Rigid,
    batch: Batch,
    seqs: list[str],
    native_loops: torch.Tensor,
    native_seq: str,
    train_loops: list[str],
) -> dict[str, float]:
    """Score one target's set of designs.

    Everything is pulled to the CPU here, once: metrics are the boundary where
    tensors stop being model internals and start being numbers in a table.
    """
    per_sample: list[dict[str, float]] = []
    loops: list[torch.Tensor] = []

    frames = frames.to("cpu")
    design_mask = batch.design_mask.cpu()
    pad_mask = batch.pad_mask.cpu()
    native_loops = native_loops.cpu()

    for b in range(len(batch)):
        single = Rigid(frames.rot[b], frames.trans[b])
        report = M.geometry_report(single, design_mask[b], pad_mask[b])
        loop = M.loop_coords(single, design_mask[b] & pad_mask[b])
        loops.append(loop)
        if loop.shape == native_loops.shape:
            report["rmsd_to_native"] = M.unaligned_rmsd(loop, native_loops)
            report["shape_rmsd_to_native"] = M.kabsch_rmsd(loop, native_loops)
        report["seq_recovery"] = M.sequence_recovery(seqs[b], native_seq)
        report["novelty_max_identity_to_train"] = M.max_identity_to_set(seqs[b], train_loops)
        per_sample.append(report)

    keys = sorted({k for r in per_sample for k in r})
    out = {
        k: float(np.nanmean([r[k] for r in per_sample if k in r])) if per_sample else float("nan")
        for k in keys
    }
    out["diversity_rmsd"] = M.pairwise_structural_diversity(loops)
    out["pairwise_seq_identity"] = M.pairwise_sequence_identity(seqs)
    out["seq_entropy_bits"] = M.shannon_entropy_per_position(seqs)
    return out


REPORT_COLUMNS = [
    "method",
    "closure_error_max",
    "peptide_bond_violation_frac",
    "clashes_internal",
    "clashes_with_context",
    "rama_favoured_frac",
    "rmsd_to_native",
    "diversity_rmsd",
    "seq_recovery",
    "pairwise_seq_identity",
    "novelty_max_identity_to_train",
    "note",
]


def run_benchmark(
    cfg: Config,
    denoiser,
    ifold,
    include_esm: bool = False,
    limit: int | None = None,
    extra: dict[str, tuple] | None = None,
) -> tuple[list[dict], dict]:
    """Score every method on the test split. Returns ``(rows, raw)``."""
    device = pick_device(cfg.train.device)
    examples, split = load_cached(cfg)
    train_examples = [examples[i] for i in split.train]
    test_examples = [examples[i] for i in split.test]
    if limit:
        test_examples = test_examples[:limit]
    train_loops = [e.h3_seq for e in train_examples]
    log.info("benchmarking on %d test complexes, %d samples each", len(test_examples), cfg.eval.n_samples)

    methods = build_methods(denoiser, ifold, cfg, train_examples, include_esm, extra)
    raw: dict[str, list[dict]] = {m.name: [] for m in methods}

    for i, example in enumerate(test_examples):
        # Replicating one example n_samples times turns "draw many designs for
        # this target" into a single batched forward pass.
        batch = collate([example] * cfg.eval.n_samples).to(device)
        if not cfg.train.condition_on_epitope:
            batch = mask_segment(batch, SEG_EPITOPE)
        native_frames = batch.frames.to("cpu")
        native_loop = M.loop_coords(
            Rigid(native_frames.rot[0], native_frames.trans[0]),
            (batch.design_mask[0] & batch.pad_mask[0]).cpu(),
        )

        for method in methods:
            gen = make_generator(cfg.eval.seed + 1000 * i)
            frames = method.structure(batch, gen)
            seqs = method.sequence(frames, batch, gen)
            scored = _score_group(
                frames, batch, seqs, native_loop, example.h3_seq, train_loops
            )
            scored["pdb_id"] = example.pdb_id
            raw[method.name].append(scored)

        if (i + 1) % 5 == 0:
            log.info("scored %d/%d targets", i + 1, len(test_examples))

    rows = []
    for method in methods:
        records = raw[method.name]
        keys = sorted({k for r in records for k in r if k != "pdb_id"})
        row: dict = {"method": method.name}
        for k in keys:
            values = [r[k] for r in records if k in r and isinstance(r[k], float)]
            row[k] = float(np.nanmean(values)) if values else float("nan")
        row["note"] = method.note
        rows.append(row)

    return rows, raw


def write_report(rows: list[dict], raw: dict, out_dir: str | Path) -> Path:
    """Write the benchmark table as Markdown, plus CSV and per-target JSON."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    columns = [c for c in REPORT_COLUMNS if any(c in r for r in rows)]
    table = format_table(rows, columns)
    (out / "results.md").write_text(_report_preamble() + table + "\n")
    write_csv([{k: r.get(k, "") for k in columns} for r in rows], out / "results.csv")
    write_json(raw, out / "per_target.json")
    log.info("wrote %s", out / "results.md")
    print("\n" + table + "\n")
    return out / "results.md"


def _report_preamble() -> str:
    return (
        "# Benchmark results\n\n"
        "Lower is better for closure error, bond violations, clashes and RMSD; "
        "higher is better for Ramachandran fraction, sequence recovery and diversity. "
        "`novelty_max_identity_to_train` near 1.0 means designs were copied from "
        "training data.\n\n"
        "Read the accuracy and diversity columns together: a method can win RMSD by "
        "memorising, or win diversity by emitting noise.\n\n"
    )
