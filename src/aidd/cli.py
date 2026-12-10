"""Command line entry point: ``aidd <command>``.

Five commands, in the order you would run them:

    aidd fetch     download candidate structures from the RCSB PDB
    aidd build     parse, annotate, cluster and cache the dataset
    aidd train     train the structure model and the sequence head
    aidd sample    generate designs for held-out targets and write PDB files
    aidd bench     score every method on the test split

Every command takes ``--config`` and any number of ``section.key=value``
overrides, so an ablation is a command line rather than a new file.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import torch

from .utils import load_config, setup_logging

log = logging.getLogger(__name__)


def _add_common(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--config", type=str, default=None, help="path to a YAML config")
    parser.add_argument(
        "--set",
        dest="overrides",
        nargs="*",
        default=[],
        metavar="KEY=VALUE",
        help="config overrides, e.g. train.epochs=5 train.process=diffusion",
    )


def cmd_fetch(args: argparse.Namespace) -> None:
    from .data.fetch import download_all, read_manifest, write_manifest

    cfg = load_config(args.config, args.overrides)
    manifest = Path(cfg.data.manifest)
    if args.refresh_manifest or not manifest.exists():
        write_manifest(manifest)
    ids = read_manifest(manifest)
    log.info("manifest has %d entries", len(ids))
    paths = download_all(ids, Path(cfg.data.cache_dir), limit=args.limit)
    log.info("%d structures available in %s", len(paths), cfg.data.cache_dir)


def cmd_build(args: argparse.Namespace) -> None:
    from .data.build import build_and_cache

    cfg = load_config(args.config, args.overrides)
    build_and_cache(cfg, limit=args.limit)


def cmd_train(args: argparse.Namespace) -> None:
    from .train import train

    cfg = load_config(args.config, args.overrides)
    train(cfg, limit_steps=args.limit_steps)


def cmd_sample(args: argparse.Namespace) -> None:
    from .data.build import load_cached
    from .data.dataset import SEG_EPITOPE, collate, mask_segment
    from .eval.export import write_design_pdb
    from .eval.benchmark import trained_sequence, trained_structure
    from .model import FlowConfig, FlowMatcher
    from .model.diffusion import DiffusionConfig, FrameDiffusion
    from .train import load_checkpoint
    from .utils import make_generator, pick_device

    cfg = load_config(args.config, args.overrides)
    device = pick_device(cfg.train.device)
    denoiser, ifold, ckpt_cfg = load_checkpoint(args.checkpoint or cfg.train.checkpoint, device)

    examples, split = load_cached(cfg)
    chosen = [examples[i] for i in split.test][: args.n_targets]
    process = (
        FlowMatcher(FlowConfig(trans_prior_scale=ckpt_cfg.train.trans_prior_scale))
        if ckpt_cfg.train.process == "flow"
        else FrameDiffusion(DiffusionConfig(trans_prior_scale=ckpt_cfg.train.trans_prior_scale))
    )
    structure_fn = trained_structure(denoiser, process, cfg.eval.n_steps)
    sequence_fn = trained_sequence(ifold, cfg.eval.temperature)

    out_dir = Path(args.out or "runs/samples")
    out_dir.mkdir(parents=True, exist_ok=True)

    for i, example in enumerate(chosen):
        batch = collate([example] * cfg.eval.n_samples).to(device)
        if not ckpt_cfg.train.condition_on_epitope:
            batch = mask_segment(batch, SEG_EPITOPE)
        gen = make_generator(cfg.eval.seed + i)
        frames = structure_fn(batch, gen)
        seqs = sequence_fn(frames, batch, gen)
        for b, seq in enumerate(seqs):
            path = out_dir / f"{example.pdb_id}_design{b}.pdb"
            write_design_pdb(path, frames, batch, b, seq)
        log.info("%s: native %s | designs %s", example.pdb_id, example.h3_seq, seqs[: min(3, len(seqs))])
    log.info("wrote PDB files to %s", out_dir)


def cmd_bench(args: argparse.Namespace) -> None:
    from .eval.benchmark import run_benchmark, write_report
    from .train import load_checkpoint
    from .utils import pick_device

    cfg = load_config(args.config, args.overrides)
    device = pick_device(cfg.train.device)
    denoiser, ifold, ckpt_cfg = load_checkpoint(args.checkpoint or cfg.train.checkpoint, device)
    # The trained model's own process and conditioning must come from the
    # checkpoint, not from whatever config happens to be on disk now.
    cfg.train.process = ckpt_cfg.train.process
    cfg.train.condition_on_epitope = ckpt_cfg.train.condition_on_epitope
    cfg.train.trans_prior_scale = ckpt_cfg.train.trans_prior_scale

    extra = {}
    for item in args.compare or []:
        if "=" not in item:
            raise SystemExit(f"--compare expects name=path/to/checkpoint.pt, got {item!r}")
        name, path = item.split("=", 1)
        other_denoiser, other_ifold, other_cfg = load_checkpoint(path, device)
        from .eval.benchmark import trained_sequence, trained_structure
        from .model import FlowConfig, FlowMatcher
        from .model.diffusion import DiffusionConfig, FrameDiffusion

        other_process = (
            FlowMatcher(FlowConfig(trans_prior_scale=other_cfg.train.trans_prior_scale))
            if other_cfg.train.process == "flow"
            else FrameDiffusion(DiffusionConfig(trans_prior_scale=other_cfg.train.trans_prior_scale))
        )
        extra[name] = (
            trained_structure(other_denoiser, other_process, cfg.eval.n_steps),
            trained_sequence(other_ifold, cfg.eval.temperature),
        )

    rows, raw = run_benchmark(
        cfg, denoiser, ifold, include_esm=args.esm or cfg.eval.include_esm,
        limit=args.limit, extra=extra,
    )
    write_report(rows, raw, args.out or cfg.eval.out_dir)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="aidd", description=__doc__.split("\n")[0])
    parser.add_argument("--quiet", action="store_true", help="log warnings only")
    sub = parser.add_subparsers(dest="command", required=True)

    p_fetch = sub.add_parser("fetch", help="download structures from the RCSB PDB")
    _add_common(p_fetch)
    p_fetch.add_argument("--limit", type=int, default=None, help="cap the number downloaded")
    p_fetch.add_argument("--refresh-manifest", action="store_true", help="re-run the search")
    p_fetch.set_defaults(func=cmd_fetch)

    p_build = sub.add_parser("build", help="parse and cache the dataset")
    _add_common(p_build)
    p_build.add_argument("--limit", type=int, default=None, help="cap structures processed")
    p_build.set_defaults(func=cmd_build)

    p_train = sub.add_parser("train", help="train the models")
    _add_common(p_train)
    p_train.add_argument("--limit-steps", type=int, default=None, help="stop after N steps")
    p_train.set_defaults(func=cmd_train)

    p_sample = sub.add_parser("sample", help="generate designs and write PDB files")
    _add_common(p_sample)
    p_sample.add_argument("--checkpoint", type=str, default=None)
    p_sample.add_argument("--n-targets", type=int, default=3)
    p_sample.add_argument("--out", type=str, default=None)
    p_sample.set_defaults(func=cmd_sample)

    p_bench = sub.add_parser("bench", help="score all methods on the test split")
    _add_common(p_bench)
    p_bench.add_argument("--checkpoint", type=str, default=None)
    p_bench.add_argument("--limit", type=int, default=None, help="cap test targets")
    p_bench.add_argument("--esm", action="store_true", help="include the ESM-2 baseline")
    p_bench.add_argument("--out", type=str, default=None)
    p_bench.add_argument(
        "--compare", nargs="*", default=[], metavar="NAME=CKPT",
        help="add rows for other checkpoints, e.g. no-epitope=runs/abl/checkpoint.pt",
    )
    p_bench.set_defaults(func=cmd_bench)

    args = parser.parse_args(argv)
    setup_logging(logging.WARNING if args.quiet else logging.INFO)
    torch.set_num_threads(max(1, torch.get_num_threads()))
    args.func(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
