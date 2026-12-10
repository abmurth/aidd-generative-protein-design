"""Training: the structure model and the sequence head, together.

Both losses are optimised in one loop with one optimiser. They share no
parameters -- the inverse-folding head has its own trunk -- so this is purely
for convenience, and the loss weights let either be switched off.

Two choices worth defending:

**The sequence head trains on native backbones, sometimes perturbed.** At
sampling time it is fed a *generated* backbone, which is not quite native. A
head trained only on crystal structures is being asked to generalise at test
time; one trained on the current model's own output chases a moving target and
couples the two models' failures. Perturbing native frames toward the flow's
interpolant with probability ``ifold_noise_prob`` splits the difference, and
the probability is a config knob so the choice is measurable rather than
assumed.

**Validation loss is computed with fixed noise.** The flow loss is an
expectation over random times and random prior draws, so evaluating it with
fresh randomness each epoch adds noise of the same order as the signal you are
watching for. The validation generator is re-seeded identically every epoch,
which makes the curve comparable across epochs and across runs.
"""

from __future__ import annotations

import logging
import math
import time
from dataclasses import asdict
from pathlib import Path

import torch

from .data.build import load_cached
from .data.dataset import SEG_EPITOPE, Batch, DesignDataset, DesignExample, mask_segment
from .model import FlowConfig, FlowMatcher, InverseFoldingHead, StructureDenoiser
from .model.diffusion import DiffusionConfig, FrameDiffusion
from .geometry import log_map
from .model.flow import interpolate, sample_prior
from .rng import rand
from .utils import (
    CSVLogger,
    Config,
    describe_device,
    make_generator,
    pick_device,
    save_config,
    seed_everything,
    to_dict,
)

log = logging.getLogger(__name__)


def build_models(cfg: Config, device: torch.device) -> tuple[StructureDenoiser, InverseFoldingHead]:
    m = cfg.model
    denoiser = StructureDenoiser(
        c_s=m.c_s,
        c_z=m.c_z,
        n_blocks=m.n_blocks,
        n_heads=m.n_heads,
        c_head=m.c_head,
        n_query_points=m.n_query_points,
        n_value_points=m.n_value_points,
    ).to(device)
    ifold = InverseFoldingHead(
        c_s=m.c_s,
        c_z=m.c_z,
        n_blocks=m.ifold_blocks,
        n_heads=m.n_heads,
        c_head=m.c_head,
        n_points=m.n_query_points,
        n_decoder_layers=m.ifold_decoder_layers,
        dropout=m.ifold_dropout,
    ).to(device)
    return denoiser, ifold


def build_process(cfg: Config):
    """The generative process named by the config: flow or diffusion."""
    if cfg.train.process == "flow":
        return FlowMatcher(
            FlowConfig(trans_prior_scale=cfg.train.trans_prior_scale),
            rot_loss_weight=cfg.train.rot_loss_weight,
        )
    if cfg.train.process == "diffusion":
        return FrameDiffusion(
            DiffusionConfig(trans_prior_scale=cfg.train.trans_prior_scale),
            rot_loss_weight=cfg.train.rot_loss_weight,
        )
    raise ValueError(f"unknown process {cfg.train.process!r}; expected flow or diffusion")


def prepare_batch(batch: Batch, cfg: Config, device: torch.device) -> Batch:
    """Move to the device and apply the conditioning ablation if requested."""
    batch = batch.to(device)
    if not cfg.train.condition_on_epitope:
        batch = mask_segment(batch, SEG_EPITOPE)
    return batch


def lr_at(step: int, cfg: Config, total_steps: int) -> float:
    """Linear warmup then cosine decay to a tenth of the peak."""
    warmup = max(1, cfg.train.warmup_steps)
    if step < warmup:
        return cfg.train.lr * (step + 1) / warmup
    progress = (step - warmup) / max(1, total_steps - warmup)
    return cfg.train.lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(progress, 1.0))))


def ifold_frames(
    batch: Batch, cfg: Config, generator: torch.Generator | None
) -> torch.Tensor:
    """Backbones to train the sequence head on: native, or mildly perturbed.

    Perturbation interpolates toward a prior draw at a high ``t``, i.e. a
    small step away from the crystal structure along the same path the flow
    travels. Using the flow's own interpolant rather than isotropic coordinate
    noise keeps the perturbed backbones on the manifold of things the sampler
    can actually produce.
    """
    if cfg.train.ifold_noise_prob <= 0:
        return batch.frames
    u = float(rand(1, generator=generator).item())
    if u > cfg.train.ifold_noise_prob:
        return batch.frames
    t = 0.85 + 0.14 * rand(
        len(batch), generator=generator, dtype=batch.frames.dtype, device=batch.device
    )
    noisy = sample_prior(batch, FlowConfig(trans_prior_scale=cfg.train.trans_prior_scale), generator)
    return interpolate(noisy, batch.frames, t)


@torch.no_grad()
def evaluate(
    denoiser, ifold, process, examples: list[DesignExample], cfg: Config, device: torch.device
) -> dict[str, float]:
    """Validation losses, with randomness held fixed across epochs."""
    denoiser.eval()
    ifold.eval()
    gen = make_generator(cfg.train.seed + 999)
    loader = DesignDataset(examples).loader(cfg.train.batch_size, shuffle=False)

    totals = {"val_loss": 0.0, "val_rot": 0.0, "val_trans": 0.0, "val_ce": 0.0, "val_recovery": 0.0}
    n = 0
    for batch in loader:
        batch = prepare_batch(batch, cfg, device)
        out = process.loss(denoiser, batch, gen)
        seq = ifold(batch.frames, batch)
        w = len(batch)
        totals["val_loss"] += float(out["loss"]) * w
        totals["val_rot"] += float(out["rot_loss"]) * w
        totals["val_trans"] += float(out["trans_loss"]) * w
        totals["val_ce"] += float(seq["loss"].detach()) * w
        totals["val_recovery"] += float(seq["recovery"]) * w
        n += w
    return {k: v / max(n, 1) for k, v in totals.items()}


@torch.no_grad()
def evaluate_by_time(
    denoiser,
    process,
    examples: list[DesignExample],
    cfg: Config,
    device: torch.device,
    n_bins: int = 8,
) -> list[dict[str, float]]:
    """Validation loss broken down by flow time, plus the zero-prediction loss.

    Why this is needed. The average rotation loss sits near 1.7 rad^2 and barely
    moves during training, which looks like a model that has learned no
    orientations at all. But the rotation prior is *uniform* on SO(3): at small
    ``t`` the noisy frame carries essentially no information about the data
    frame, so the best possible prediction is zero and the loss is irreducible.
    Averaged over ``t``, that irreducible mass swamps the part the model can
    actually affect.

    The honest comparison is against predicting zero, bin by bin. Where the
    model beats that baseline it has learned something; where it does not, it
    has not. Reporting only the average would leave the question unanswerable.
    """
    denoiser.eval()
    bins: list[dict[str, float]] = []
    loader = DesignDataset(examples).loader(cfg.train.batch_size, shuffle=False)
    edges = torch.linspace(0.0, 1.0, n_bins + 1)

    for b in range(n_bins):
        lo, hi = float(edges[b]), float(edges[b + 1])
        totals = {"rot": 0.0, "trans": 0.0, "rot_zero": 0.0, "trans_zero": 0.0, "n": 0.0}
        gen = make_generator(cfg.train.seed + 4242 + b)

        for batch in loader:
            batch = prepare_batch(batch, cfg, device)
            t = torch.full(
                (len(batch),), (lo + hi) / 2, device=device, dtype=batch.frames.dtype
            )
            if cfg.train.process == "flow":
                frames_t = interpolate(
                    sample_prior(batch, process.cfg, gen), batch.frames, t
                )
            else:
                frames_t = process.corrupt(batch, t, gen)

            rot_target = log_map(frames_t.rot.transpose(-1, -2) @ batch.frames.rot)
            trans_target = batch.frames.trans - frames_t.trans
            rot_pred, trans_pred, _ = denoiser(
                frames_t,
                batch.masked_restype(),
                batch.segment,
                batch.resindex,
                batch.design_mask,
                batch.bonded_to_prev,
                batch.pad_mask,
                t,
            )
            active = (batch.design_mask & batch.pad_mask).float()
            n = float(active.sum())
            if n == 0:
                continue
            totals["rot"] += float((((rot_pred - rot_target) ** 2).sum(-1) * active).sum())
            totals["trans"] += float((((trans_pred - trans_target) ** 2).sum(-1) * active).sum())
            # The loss a model that always predicts zero would get.
            totals["rot_zero"] += float(((rot_target**2).sum(-1) * active).sum())
            totals["trans_zero"] += float(((trans_target**2).sum(-1) * active).sum())
            totals["n"] += n

        n = max(totals["n"], 1.0)
        bins.append(
            {
                "t_mid": (lo + hi) / 2,
                "rot_mse": totals["rot"] / n,
                "rot_mse_zero_baseline": totals["rot_zero"] / n,
                "trans_mse": totals["trans"] / n,
                "trans_mse_zero_baseline": totals["trans_zero"] / n,
                "n_residues": totals["n"],
            }
        )
    return bins


def train(cfg: Config, limit_steps: int | None = None) -> dict[str, float]:
    """Train and checkpoint. Returns the final validation metrics."""
    seed_everything(cfg.train.seed)
    device = pick_device(cfg.train.device)
    log.info("device: %s", describe_device(device))

    examples, split = load_cached(cfg)
    train_examples = [examples[i] for i in split.train]
    val_examples = [examples[i] for i in split.val]
    log.info("train %d / val %d / test %d", len(split.train), len(split.val), len(split.test))

    denoiser, ifold = build_models(cfg, device)
    process = build_process(cfg)
    n_params = sum(p.numel() for p in denoiser.parameters()) + sum(
        p.numel() for p in ifold.parameters()
    )
    log.info("process=%s  parameters=%.2fM", cfg.train.process, n_params / 1e6)

    params = list(denoiser.parameters()) + list(ifold.parameters())
    opt = torch.optim.AdamW(params, lr=cfg.train.lr, weight_decay=cfg.train.weight_decay)

    gen = make_generator(cfg.train.seed)
    loader_gen = make_generator(cfg.train.seed + 1)
    loader = DesignDataset(train_examples).loader(cfg.train.batch_size, generator=loader_gen)
    total_steps = cfg.train.epochs * max(1, len(loader))

    ckpt_path = Path(cfg.train.checkpoint)
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    save_config(cfg, ckpt_path.with_name("config.yaml"))
    csv_log = CSVLogger(cfg.train.log_csv)

    step = 0
    best_val = float("inf")
    started = time.time()
    last_metrics: dict[str, float] = {}

    for epoch in range(cfg.train.epochs):
        denoiser.train()
        ifold.train()
        running = {"loss": 0.0, "rot": 0.0, "trans": 0.0, "ce": 0.0, "recovery": 0.0}
        seen = 0

        for batch in loader:
            batch = prepare_batch(batch, cfg, device)
            for group in opt.param_groups:
                group["lr"] = lr_at(step, cfg, total_steps)

            out = process.loss(denoiser, batch, gen)
            seq = ifold(ifold_frames(batch, cfg, gen), batch)
            loss = out["loss"] + cfg.train.ifold_loss_weight * seq["loss"]

            opt.zero_grad(set_to_none=True)
            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(params, cfg.train.grad_clip)
            opt.step()

            w = len(batch)
            running["loss"] += float(loss.detach()) * w
            running["rot"] += float(out["rot_loss"]) * w
            running["trans"] += float(out["trans_loss"]) * w
            running["ce"] += float(seq["loss"].detach()) * w
            running["recovery"] += float(seq["recovery"]) * w
            seen += w
            step += 1

            if limit_steps is not None and step >= limit_steps:
                log.info("stopping early at step %d (smoke run)", step)
                break

        means = {k: v / max(seen, 1) for k, v in running.items()}
        val = evaluate(denoiser, ifold, process, val_examples, cfg, device) if val_examples else {}
        row = {
            "epoch": epoch,
            "step": step,
            "lr": lr_at(step, cfg, total_steps),
            "grad_norm": float(grad_norm),
            "elapsed_s": round(time.time() - started, 1),
            **{f"train_{k}": v for k, v in means.items()},
            **val,
        }
        csv_log.log(row)
        last_metrics = row

        if epoch % max(1, cfg.train.log_every) == 0 or epoch == cfg.train.epochs - 1:
            log.info(
                "epoch %3d  train %.4f (rot %.4f trans %.4f ce %.3f rec %.2f)  val %.4f  rec %.2f",
                epoch,
                means["loss"],
                means["rot"],
                means["trans"],
                means["ce"],
                means["recovery"],
                val.get("val_loss", float("nan")),
                val.get("val_recovery", float("nan")),
            )

        current = val.get("val_loss", means["loss"])
        if current < best_val:
            best_val = current
            torch.save(
                {
                    "denoiser": denoiser.state_dict(),
                    "ifold": ifold.state_dict(),
                    "config": to_dict(cfg),
                    "epoch": epoch,
                    "val_loss": current,
                },
                ckpt_path,
            )

        if limit_steps is not None and step >= limit_steps:
            break

    csv_log.close()

    # Post-training diagnostic: where in the flow does the model actually help?
    if val_examples:
        bins = evaluate_by_time(denoiser, process, val_examples, cfg, device)
        from .utils import write_csv

        write_csv(bins, ckpt_path.with_name("time_bins.csv"))
        for row in bins:
            log.info(
                "t=%.2f  rot %.3f (zero %.3f)  trans %.2f (zero %.2f)",
                row["t_mid"], row["rot_mse"], row["rot_mse_zero_baseline"],
                row["trans_mse"], row["trans_mse_zero_baseline"],
            )

    log.info("done in %.1fs; best val loss %.4f; checkpoint %s", time.time() - started, best_val, ckpt_path)
    return last_metrics


def load_checkpoint(
    path: str | Path, device: torch.device | None = None
) -> tuple[StructureDenoiser, InverseFoldingHead, Config]:
    """Restore models and the config they were trained with."""
    from .utils import load_config

    device = device or pick_device()
    blob = torch.load(Path(path), map_location=device, weights_only=False)
    cfg = load_config(None)
    for section, values in blob["config"].items():
        if isinstance(values, dict):
            for key, value in values.items():
                setattr(getattr(cfg, section), key, value)
        else:
            setattr(cfg, section, values)

    denoiser, ifold = build_models(cfg, device)
    denoiser.load_state_dict(blob["denoiser"])
    ifold.load_state_dict(blob["ifold"])
    denoiser.eval()
    ifold.eval()
    return denoiser, ifold, cfg
