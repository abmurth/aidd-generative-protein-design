"""End-to-end integration: build a cache, train, sample, benchmark, export.

Runs on synthetic data in a temporary directory, so it needs no network and no
downloaded structures. The point is not accuracy -- two optimiser steps on fake
protein cannot be accurate -- but that the commands compose: that a checkpoint
written by ``train`` can be read by ``bench``, that the config stored in it
round-trips, and that every method in the benchmark can be scored without
crashing. Those are the failures that waste an afternoon, and none of them are
visible in a unit test of any single module.
"""

from __future__ import annotations

import json

import numpy as np
import pytest
import torch

from aidd.data.dataset import DesignExample, save_examples
from aidd.data.splits import cluster_sequences, split_by_cluster
from aidd.geometry import Rigid
from aidd.utils import load_config

from .conftest import make_batch




def _synthetic_dataset(tmp_path, n: int = 16):
    """Write a cached dataset of synthetic examples plus its split metadata."""
    examples = []
    for i in range(n):
        batch = make_batch(B=1, lengths=(34,), loop=(12, 17), dtype=torch.float32, seed=i)
        # h3_seq must agree with the residue types at the design positions:
        # that is the invariant real data satisfies, and the one the native
        # oracle row in the benchmark relies on to score recovery 1.0. Making
        # the fixture inconsistent would make a correct benchmark look broken.
        from aidd.data.pdb import decode_sequence

        examples.append(
            DesignExample(
                pdb_id=f"SY{i:02d}",
                frames=Rigid(batch.frames.rot[0], batch.frames.trans[0]),
                restype=batch.restype[0],
                segment=batch.segment[0],
                resindex=batch.resindex[0],
                design_mask=batch.design_mask[0],
                bonded_to_prev=batch.bonded_to_prev[0],
                h3_seq=decode_sequence(
                    batch.restype[0][batch.design_mask[0]].numpy()
                ),
            )
        )

    processed = tmp_path / "processed" / "examples.pt"
    save_examples(examples, processed)

    heavy = ["".join(np.random.default_rng(i).choice(list("ACDEFGHIKLMNPQRSTVWY"), 40)) for i in range(n)]
    labels = cluster_sequences([e.h3_seq for e in examples], heavy)
    split = split_by_cluster(labels, val_frac=0.25, test_frac=0.25, seed=0)
    (processed.parent / "dataset_meta.json").write_text(
        json.dumps(
            {
                "n_examples": n,
                "split_indices": {
                    "train": split.train,
                    "val": split.val,
                    "test": split.test,
                },
            }
        )
    )
    return processed, split


def _tiny_config(tmp_path, processed, **train_overrides):
    cfg = load_config("configs/smoke.yaml")
    cfg.data.processed = str(processed)
    cfg.train.checkpoint = str(tmp_path / "ckpt.pt")
    cfg.train.log_csv = str(tmp_path / "log.csv")
    cfg.train.epochs = 1
    cfg.train.batch_size = 2
    cfg.train.device = "cpu"
    cfg.eval.n_steps = 2
    cfg.eval.n_samples = 2
    cfg.eval.out_dir = str(tmp_path / "bench")
    for key, value in train_overrides.items():
        setattr(cfg.train, key, value)
    return cfg


def test_train_then_bench_end_to_end(tmp_path):
    from aidd.eval.benchmark import run_benchmark, write_report
    from aidd.train import load_checkpoint, train

    processed, split = _synthetic_dataset(tmp_path)
    cfg = _tiny_config(tmp_path, processed)

    metrics = train(cfg)
    assert "train_loss" in metrics
    assert (tmp_path / "ckpt.pt").exists()
    assert (tmp_path / "log.csv").exists()

    denoiser, ifold, ckpt_cfg = load_checkpoint(tmp_path / "ckpt.pt", torch.device("cpu"))
    # The config must survive the round trip, or bench will silently use the
    # wrong generative process for the weights it just loaded.
    assert ckpt_cfg.train.process == cfg.train.process
    assert ckpt_cfg.model.c_s == cfg.model.c_s

    rows, raw = run_benchmark(cfg, denoiser, ifold, limit=2)
    assert len(rows) >= 6
    names = {r["method"] for r in rows}
    assert any("inverse folding" in n for n in names)
    assert "native + native sequence" in names

    # Oracle rows are the metrics' own sanity check.
    native_row = next(r for r in rows if r["method"] == "native + native sequence")
    assert native_row["seq_recovery"] == pytest.approx(1.0, abs=1e-6)
    assert native_row["rmsd_to_native"] == pytest.approx(0.0, abs=1e-6)

    path = write_report(rows, raw, tmp_path / "bench")
    assert path.exists()
    text = path.read_text()
    assert "| method" in text and "native + PSSM" in text
    assert (tmp_path / "bench" / "results.csv").exists()
    assert (tmp_path / "bench" / "per_target.json").exists()


def test_diffusion_process_trains_and_samples(tmp_path):
    """The ablation has to run, not just exist in a module."""
    from aidd.eval.benchmark import run_benchmark
    from aidd.train import load_checkpoint, train

    processed, _ = _synthetic_dataset(tmp_path, n=8)
    cfg = _tiny_config(tmp_path, processed, process="diffusion")
    train(cfg)
    denoiser, ifold, ckpt_cfg = load_checkpoint(tmp_path / "ckpt.pt", torch.device("cpu"))
    assert ckpt_cfg.train.process == "diffusion"
    rows, _ = run_benchmark(cfg, denoiser, ifold, limit=1)
    assert any(r["method"].startswith("diffusion") for r in rows)


def test_no_epitope_ablation_trains(tmp_path):
    from aidd.train import train

    processed, _ = _synthetic_dataset(tmp_path, n=8)
    cfg = _tiny_config(tmp_path, processed, condition_on_epitope=False)
    metrics = train(cfg)
    assert np.isfinite(metrics["train_loss"])


def test_training_is_reproducible_given_a_seed(tmp_path):
    from aidd.train import train

    processed, _ = _synthetic_dataset(tmp_path, n=8)
    losses = []
    for _ in range(2):
        cfg = _tiny_config(tmp_path, processed)
        losses.append(train(cfg)["train_loss"])
    assert losses[0] == pytest.approx(losses[1], rel=1e-9), (
        "two runs with the same seed diverged; some sampler is drawing from the "
        "global random stream instead of an explicit generator"
    )


def test_pdb_export_is_readable_by_a_parser(tmp_path):
    """A written design must parse back to the coordinates it was written from."""
    import biotite.structure.io.pdb as pdb

    from aidd.eval.export import write_design_pdb
    from aidd.geometry import backbone_from_frames

    batch = make_batch(B=1, lengths=(30,), loop=(10, 16), dtype=torch.float32)
    path = tmp_path / "design.pdb"
    write_design_pdb(path, batch.frames, batch, 0, design_seq="ARDYWG")

    parsed = pdb.PDBFile.read(str(path)).get_structure(
        model=1, extra_fields=["b_factor"]
    )
    assert parsed.array_length() > 0
    expected_ca = backbone_from_frames(
        Rigid(batch.frames.rot[0], batch.frames.trans[0])
    )[:, 1]
    got_ca = parsed[parsed.atom_name == "CA"].coord
    assert got_ca.shape[0] == int(batch.pad_mask[0].sum())
    assert np.allclose(got_ca, expected_ca.numpy(), atol=1e-2)

    # Designed residues are flagged for easy selection in a viewer.
    bfactors = {float(b) for b in parsed.b_factor}
    assert 100.0 in bfactors and 0.0 in bfactors


def test_trajectory_export_writes_one_model_per_step(tmp_path):
    from aidd.eval.export import write_trajectory_pdb

    batch = make_batch(B=1, lengths=(28,), loop=(10, 15), dtype=torch.float32)
    traj = [batch.frames for _ in range(4)]
    path = write_trajectory_pdb(tmp_path / "traj.pdb", traj, batch, 0)
    text = path.read_text()
    assert text.count("MODEL ") == 4
    assert text.count("ENDMDL") == 4
