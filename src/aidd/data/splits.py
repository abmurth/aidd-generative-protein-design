"""Splitting by sequence cluster, not by structure.

Splitting antibody structures at random is the fastest way to get a beautiful
number that means nothing. The PDB holds many entries of the same antibody --
different resolutions, different crystal forms, point mutants, the same complex
with and without a ligand. Any of these in both train and test turns
"generalisation" into recall.

Clusters are built by single-linkage on two similarities, either of which is
enough to link two examples:

* the CDR-H3 loops are near-identical (normalised edit distance), or
* the whole heavy V domain is near-identical (k-mer Jaccard, which is cheap
  and good enough to catch re-depositions of the same antibody).

Single linkage is the conservative choice: it merges aggressively, so clusters
are large and the split is pessimistic. Chasing a higher score with complete
linkage would mean splitting genuinely related antibodies apart.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np

log = logging.getLogger(__name__)

H3_IDENTITY_THRESHOLD = 0.80
HEAVY_JACCARD_THRESHOLD = 0.70
KMER_SIZE = 4


def edit_distance(a: str, b: str) -> int:
    """Levenshtein distance. Loops are short, so the simple DP is fine."""
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, start=1):
        cur = [i]
        for j, cb in enumerate(b, start=1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def sequence_identity(a: str, b: str) -> float:
    """1 - normalised edit distance, in [0, 1]."""
    if not a and not b:
        return 1.0
    return 1.0 - edit_distance(a, b) / max(len(a), len(b))


def kmers(seq: str, k: int = KMER_SIZE) -> set[str]:
    return {seq[i : i + k] for i in range(max(0, len(seq) - k + 1))}


def jaccard(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


class _UnionFind:
    def __init__(self, n: int):
        self.parent = list(range(n))

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[rb] = ra


def cluster_sequences(
    h3_seqs: list[str],
    heavy_seqs: list[str],
    h3_threshold: float = H3_IDENTITY_THRESHOLD,
    heavy_threshold: float = HEAVY_JACCARD_THRESHOLD,
) -> np.ndarray:
    """Single-linkage cluster ids, shape ``(n,)``."""
    n = len(h3_seqs)
    uf = _UnionFind(n)
    heavy_kmers = [kmers(s) for s in heavy_seqs]

    for i in range(n):
        for j in range(i + 1, n):
            if uf.find(i) == uf.find(j):
                continue
            if jaccard(heavy_kmers[i], heavy_kmers[j]) >= heavy_threshold:
                uf.union(i, j)
            elif sequence_identity(h3_seqs[i], h3_seqs[j]) >= h3_threshold:
                uf.union(i, j)

    roots = {}
    labels = np.empty(n, dtype=np.int64)
    for i in range(n):
        root = uf.find(i)
        labels[i] = roots.setdefault(root, len(roots))
    return labels


@dataclass
class Split:
    train: list[int]
    val: list[int]
    test: list[int]

    def summary(self, labels: np.ndarray) -> str:
        parts = []
        for name in ("train", "val", "test"):
            idx = getattr(self, name)
            parts.append(f"{name}={len(idx)} ({len(set(labels[idx].tolist()))} clusters)")
        return "  ".join(parts)


def split_by_cluster(
    labels: np.ndarray,
    val_frac: float = 0.15,
    test_frac: float = 0.15,
    seed: int = 0,
) -> Split:
    """Assign whole clusters to splits, largest clusters first.

    Clusters are shuffled with a fixed seed and then placed greedily into
    whichever split is furthest below its target size. Assigning largest-first
    keeps the small splits from being swamped by one big cluster.
    """
    rng = np.random.default_rng(seed)
    unique, counts = np.unique(labels, return_counts=True)
    order = np.argsort(-counts + rng.random(len(counts)) * 1e-6)

    n = len(labels)
    targets = {
        "train": n * (1.0 - val_frac - test_frac),
        "val": n * val_frac,
        "test": n * test_frac,
    }
    assigned: dict[str, list[int]] = {"train": [], "val": [], "test": []}
    sizes = dict.fromkeys(assigned, 0)

    for ci in order:
        cluster = unique[ci]
        members = np.flatnonzero(labels == cluster).tolist()
        # Deficit relative to target, as a fraction of the target, so the
        # choice is scale-free.
        name = max(assigned, key=lambda k: (targets[k] - sizes[k]) / max(targets[k], 1e-9))
        assigned[name].extend(members)
        sizes[name] += len(members)

    return Split(
        train=sorted(assigned["train"]),
        val=sorted(assigned["val"]),
        test=sorted(assigned["test"]),
    )
