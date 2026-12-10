"""Turn a directory of mmCIF files into a cached, split dataset.

The yield is low -- roughly a quarter of what the keyword search returns -- and
that is reported rather than hidden. Most losses are structures that are not
antibody-antigen complexes at all (the search is full-text), Fab-only crystals
with nothing to bind, and loops with unmodelled residues. Knowing the
breakdown is what tells you whether to fix the filter or widen the query.
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np

from ..utils import Config, write_json
from .antibody import RejectionLog, annotate_complex
from .dataset import DesignExample, build_example, save_examples
from .pdb import parse_structure
from .splits import Split, cluster_sequences, split_by_cluster

log = logging.getLogger(__name__)


def build_examples(
    cif_dir: str | Path,
    context_crop: int = 96,
    epitope_cutoff: float = 10.0,
    min_epitope: int = 5,
    limit: int | None = None,
) -> tuple[list[DesignExample], RejectionLog]:
    """Parse and annotate every mmCIF in ``cif_dir``."""
    paths = sorted(Path(cif_dir).glob("*.cif"))
    if limit:
        paths = paths[:limit]
    if not paths:
        raise FileNotFoundError(f"no .cif files in {cif_dir}; run `aidd fetch` first")

    rejections = RejectionLog()
    examples: list[DesignExample] = []
    for i, path in enumerate(paths):
        chains = parse_structure(path)
        ann = annotate_complex(
            chains, rejections, epitope_cutoff=epitope_cutoff, min_epitope=min_epitope
        )
        if ann is None:
            continue
        example = build_example(ann, context_crop=context_crop)
        if example is None:
            rejections.add("empty design region after cropping")
            continue
        examples.append(example)
        if (i + 1) % 100 == 0:
            log.info("processed %d/%d structures, %d usable", i + 1, len(paths), len(examples))

    log.info("built %d examples from %d structures", len(examples), len(paths))
    log.info(rejections.summary())
    return examples, rejections


def make_splits(examples: list[DesignExample], cfg: Config) -> tuple[Split, np.ndarray]:
    """Cluster the examples by sequence and split whole clusters."""
    h3 = [e.h3_seq for e in examples]
    # Heavy-chain proxy for near-duplicate detection: the residue identities
    # the model is allowed to see, which excludes the loop itself.
    from .dataset import SEG_HEAVY
    from .pdb import decode_sequence

    heavy = [
        decode_sequence(
            e.restype[(e.segment == SEG_HEAVY) & ~e.design_mask].cpu().numpy()
        )
        for e in examples
    ]
    labels = cluster_sequences(h3, heavy)
    split = split_by_cluster(
        labels, val_frac=cfg.data.val_frac, test_frac=cfg.data.test_frac, seed=cfg.data.split_seed
    )
    log.info("clustered %d examples into %d clusters", len(examples), labels.max() + 1)
    log.info("split: %s", split.summary(labels))
    _warn_on_leakage(examples, split, labels)
    return split, labels


def _warn_on_leakage(examples, split: Split, labels: np.ndarray) -> None:
    """Assert the invariant the split exists to guarantee.

    Cheap, and it fails loudly if the clustering or assignment is ever changed
    in a way that lets the same antibody appear on both sides.
    """
    train_clusters = {int(labels[i]) for i in split.train}
    for name in ("val", "test"):
        overlap = {int(labels[i]) for i in getattr(split, name)} & train_clusters
        if overlap:
            raise AssertionError(
                f"{len(overlap)} clusters appear in both train and {name}: {sorted(overlap)[:5]}"
            )

    exact = {examples[i].h3_seq for i in split.train}
    for name in ("val", "test"):
        shared = {examples[i].h3_seq for i in getattr(split, name)} & exact
        if shared:
            log.warning(
                "%d exact CDR-H3 sequences shared between train and %s: %s",
                len(shared),
                name,
                sorted(shared)[:3],
            )


def build_and_cache(cfg: Config, limit: int | None = None) -> tuple[list[DesignExample], Split]:
    """Full build: parse, annotate, cluster, split, write to disk."""
    examples, rejections = build_examples(
        cfg.data.cache_dir,
        context_crop=cfg.data.context_crop,
        epitope_cutoff=cfg.data.epitope_cutoff,
        min_epitope=cfg.data.min_epitope,
        limit=limit,
    )
    if not examples:
        raise RuntimeError("no usable examples; see the rejection summary above")

    split, labels = make_splits(examples, cfg)
    processed = Path(cfg.data.processed)
    save_examples(examples, processed)

    meta = {
        "n_examples": len(examples),
        "n_clusters": int(labels.max() + 1),
        "split_sizes": {k: len(getattr(split, k)) for k in ("train", "val", "test")},
        "split_indices": {k: getattr(split, k) for k in ("train", "val", "test")},
        "cluster_labels": labels.tolist(),
        "rejections": dict(rejections.counts),
        "loop_length_hist": _length_histogram(examples),
        "pdb_ids": [e.pdb_id for e in examples],
    }
    write_json(meta, processed.with_name("dataset_meta.json"))
    log.info("wrote %s and %s", processed, processed.with_name("dataset_meta.json"))
    return examples, split


def _length_histogram(examples: list[DesignExample]) -> dict[str, int]:
    hist: dict[str, int] = {}
    for e in examples:
        key = str(e.n_design)
        hist[key] = hist.get(key, 0) + 1
    return dict(sorted(hist.items(), key=lambda kv: int(kv[0])))


def load_cached(cfg: Config) -> tuple[list[DesignExample], Split]:
    """Load the cached dataset and its split."""
    import json

    from .dataset import load_examples

    processed = Path(cfg.data.processed)
    examples = load_examples(processed)
    meta = json.loads(processed.with_name("dataset_meta.json").read_text())
    idx = meta["split_indices"]
    return examples, Split(train=idx["train"], val=idx["val"], test=idx["test"])
