# Conditional SE(3) flow matching for antibody CDR-H3 design

Generate the sequence **and** 3D structure of an antibody's CDR-H3 loop,
conditioned on a fixed framework and a target epitope — then measure honestly
whether the designs are any good.

Everything here is built from scratch in PyTorch: the rotation-group
mathematics, invariant point attention, the flow-matching objective, a
diffusion ablation, an inverse-folding head, four baselines, and an in-silico
evaluation harness. Trains on an Apple-silicon laptop in about half an hour.

```
                  fixed framework                    generated
                 ┌──────────────┐                ┌──────────────┐
    heavy chain ─┤ FR1..FR3     ├─?  CDR-H3  ?─ ─┤ backbone +   │
                 │ + FR4        │                │ sequence     │
                 └──────────────┘                └──────────────┘
                        +                               ↑
                 epitope (target)  ─────── conditions ──┘
```

## The problem

An antibody binds its target mostly through six loops, and CDR-H3 is the one
that matters most: it is the longest, the most variable, and it sits at the
centre of the interface. Designing a new antibody against a known target
amounts to asking what loop, placed on this framework, would fit against this
surface.

That is a conditional generative modelling problem with hard geometric
structure. The answer is a set of rigid-body placements in 3D plus a sequence,
the conditioning is a protein surface, and the whole problem is invariant to
how the complex happens to be oriented in its coordinate file.

## Quickstart

```bash
make venv install          # uv virtualenv + editable install
make test                  # 123 tests, no network or data required

make fetch                 # ~2400 structures from the RCSB PDB (~1 GB)
make build                 # parse, annotate, cluster, split, cache
make train                 # ~30 min on an M-series laptop
make bench                 # the results table
make sample                # write designs as PDB files to look at
```

Or run the whole thing: `make all`. Without a GPU, nothing needs changing —
`configs/base.yaml` is the laptop config, and `configs/cuda.yaml` documents
what would scale up.

## How it works

### Frames, not coordinates

Each residue is represented as a rigid body — a rotation and a translation —
built from its N, CA and C atoms by Gram-Schmidt. Two reasons this is the right
choice:

1. **Correct degrees of freedom.** Bond lengths and the N-CA-C angle barely
   vary. Treating the three backbone atoms as nine free numbers invites the
   model to spend capacity, and make errors, on chemistry that is effectively
   fixed.
2. **Cheap equivariance.** A global rigid motion acts on frames by left
   multiplication, so anything expressed in local frames is invariant
   automatically.

### Invariant point attention

Each residue emits query and key *points* in its own local frame. Those points
are pushed into global coordinates and attention is computed on the squared
distances between them. Distances are unchanged by rigid motion, so every
feature is invariant — while still letting a residue ask a genuinely geometric
question that a plain distance matrix cannot express.

### The generative process

Conditional flow matching on SE(3). Translations follow a straight line,
rotations follow the SO(3) geodesic:

```
x_t = (1-t)·x₀ + t·x₁                      (translations)
R_t = R₀ · exp(t · log(R₀ᵀ R₁))            (rotations)
```

The network predicts the **displacement to the endpoint** — `x₁ - x_t` and
`log(R_tᵀ R₁)` — rather than the instantaneous velocity `(x₁ - x_t)/(1-t)`.
The two differ by a factor of `1-t` that diverges at the data end, so velocity
targets become unbounded exactly where accuracy matters most. Endpoint targets
are bounded (by π for rotations), and the `1/(1-t)` factor is reinstated at
sampling time where it is harmless.

Flow matching rather than diffusion, for two problem-specific reasons: the path
between two frames is given by geometry rather than a noise schedule, and SO(3)
has a closed-form geodesic where a diffusion model needs IGSO(3), an infinite
series with no closed form. Both are implemented, so the comparison is measured
rather than asserted — see `configs/ablation_diffusion.yaml`.

### Equivariance is arithmetic, not a hope

The network emits six numbers per residue *in that residue's own local frame*:
a body-frame rotation tangent and a translation velocity. Since all inputs are
invariant, those six numbers are invariant; mapping the translation back through
the residue's own rotation makes the field equivariant.

This is checked numerically, not assumed. `tests/test_model.py` applies random
rigid motions — including rotations near π — and asserts the predictions
transform exactly, to machine precision relative to the coordinate scale. This
matters because a non-equivariant model still trains and still shows a falling
loss curve; no training metric distinguishes the two cases.

### Sequence design

The problem is factored as `p(structure | context) · p(sequence | structure,
context)`, with a small autoregressive inverse-folding head for the second
factor. Factoring wins at this scale: the structure model gets the whole
capacity budget for geometry, and the sequence head can be evaluated on its own
against native recovery. The head is autoregressive along the loop because
residue identities within a CDR are strongly correlated — charge pairs,
prolines setting turns — which a per-position independent model cannot
represent at all.

## Evaluation

The benchmark exists to make it hard to fool yourself. Every method is scored
on the same held-out targets with the same seeds, and the table always includes
rows that could embarrass the model:

| row | why it is there |
|---|---|
| `prior` | the untrained prior. Lose to this and nothing was learned. |
| `linear` | loop placed on the straight line between anchors. Crude, but closes the loop and gets bond spacing right — so it beats a weak model on the metrics people like to quote. |
| `native` | the crystal structure, scored by the same pipeline. An oracle ceiling, and a check on the metrics themselves. |
| `PSSM` | position-specific scoring matrix over training loops: everything knowable about CDR-H3 sequence without looking at structure. |
| `ESM-2 infill` | a protein language model with no structural input (optional, `--esm`). |

Metrics fall into three groups, and are read together:

- **Is it a real chain?** Loop closure, peptide-bond spacing, steric clashes,
  backbone dihedrals in populated Ramachandran basins.
- **Is it like the native?** Loop RMSD (unaligned — see below) and sequence
  recovery.
- **Is it diverse and novel?** Within-target spread, and maximum identity to the
  training loops.

No single column settles anything. RMSD alone rewards memorisation; diversity
alone rewards noise. The novelty column is what catches a model that scores
well by copying.

**RMSD is reported unaligned.** The framework is shared and held fixed between
design and native, so both loops already sit in the same coordinate frame. A
Kabsch superposition would score a correctly-shaped loop in completely the wrong
place as perfect — and placement relative to the epitope is the entire point.

## Data

Built from the RCSB PDB, not a prepackaged dataset:

- Two targeted searches (Fab-antigen complexes with ≥3 protein entities, plus
  nanobody complexes with ≥2), unioned into 3137 candidate entries and recorded
  in `data/manifest.json`. Targeting matters: a single broad `antibody` search
  allowing two protein entities yields 20% usable complexes, because it is
  dominated by unbound Fab crystals. The two-query union yields 42%.
- Heavy and light V domains identified from two conserved landmarks — the
  framework cysteine and the J-region `W-G-x-G` / `F-G-x-G` motif — with Kabat
  CDR-H3 bounds between them. No ANARCI dependency.
- Every candidate is **verified structurally**, not trusted: contiguous loop,
  plausible length, and a non-immunoglobulin chain in real contact with it.
  Rejections are counted by reason and reported.

From 2892 downloaded structures this gives **1240 usable complexes in 839
sequence clusters**, split 868 / 186 / 186. The CDR-H3 loops run 3–24 residues
with a median of 11, which matches the known human repertoire distribution —
an independent check that the annotation is finding real CDR-H3s rather than
arbitrary windows.

Yield is 42%, and every rejection is counted by reason and printed by
`aidd build`: 901 structures had no non-immunoglobulin chain (unbound Fab
crystals — the search is full-text, so it finds them), 676 had no recognisable
heavy-chain V domain, 95 had an antigen too far from the loop to condition on,
and 10 had unmodelled residues inside CDR-H3.

**Splits are by sequence cluster, never by structure.** The PDB contains many
depositions of the same antibody: different resolutions, crystal forms, point
mutants. Random splitting turns generalisation into recall. Clusters are built
by single-linkage on CDR-H3 edit distance or heavy-chain k-mer similarity, and
the no-overlap invariant is asserted at build time.

## Repository layout

```
src/aidd/
  geometry/       so3.py       exp/log maps, geodesics, IGSO(3) sampling
                  frames.py    rigid frames, backbone reconstruction, virtual CB
  data/           fetch.py     RCSB search and download
                  pdb.py       mmCIF parsing to sequence + N/CA/C
                  antibody.py  V-domain, CDR-H3 and epitope identification
                  dataset.py   tensorisation, spatial cropping, batching
                  splits.py    sequence clustering and leakage-free splits
                  build.py     the full build, with rejection accounting
  model/          ipa.py       invariant point attention
                  denoiser.py  features and the equivariant velocity head
                  flow.py      SE(3) conditional flow matching
                  diffusion.py frame diffusion ablation (IGSO(3) + cosine)
                  inverse_folding.py  autoregressive sequence head
  eval/           metrics.py   geometry, accuracy, diversity, novelty
                  benchmark.py the full comparison table
                  export.py    PDB writers for visual inspection
  baselines.py    prior, linear, native, PSSM, uniform, ESM-2
  train.py        training loop, checkpointing, ablation switches
  cli.py          aidd fetch | build | train | sample | bench
tests/            123 tests: geometry, equivariance, metrics, data, end-to-end
configs/          smoke, base (laptop), cuda, and the two ablations
```

## Results

Full numbers, with their caveats, in **[REPORT.md](REPORT.md)**. Headlines, on
186 held-out complexes with 8 designs each:

| | flow (this project) | untrained prior | native (oracle) |
|---|---|---|---|
| Loop closure error | **0.77 Å** | 10.01 Å | 0.03 Å |
| Peptide-bond violations | **0.13** | 0.97 | 0.01 |
| Ramachandran favoured | **0.76** | 0.36 | 0.90 |
| RMSD to native loop | **3.54 Å** | 12.21 Å | 0.00 Å |
| Within-target diversity | 2.97 Å | 12.10 Å | — |
| Max identity to training loops | 0.58 | 0.47 | 0.53 |

Sequence design reaches 0.30 native CDR-H3 recovery on crystal backbones,
against 0.15 for a PSSM over training loops and 0.07 for ESM-2 35M infill.

Removing the epitope from the conditioning set costs 15% on RMSD and 70% on
closure error, so the model is genuinely using the target. Flow matching and
the diffusion ablation come out statistically indistinguishable at this scale —
the report says so rather than claiming a win.

## Honest limitations

- **The dataset is small** — 1240 complexes in 839 clusters, against the tens
  of thousands a published model would use. This is the binding constraint on
  everything. Conclusions about method A versus method B at this scale are weak
  evidence, and the report says so where it applies.
- **No forward-folding check.** The standard self-consistency protocol refolds
  a designed sequence (ESMFold, or a cofolding model) and measures scRMSD to
  the intended backbone. That is the single most informative missing metric;
  it needs a GPU, and `eval/metrics.py` is structured so it drops in as another
  column. Sequence recovery and the geometric checks are what is actually
  measured here, and they are weaker.
- **Backbone only.** Frames determine N, CA, C and a virtual CB. No side
  chains, so no packing, no explicit hydrogen bonding, no real energy function.
- **Ideal internal geometry.** Reconstructing atoms from frames assumes ideal
  bond lengths and angles. Real structures deviate slightly; that information
  is discarded by the representation on purpose.
- **Heuristic annotation.** The Kabat landmark rules are checked structurally
  but are not ANARCI. Unusual V domains will be missed, and nanobodies are
  under-represented relative to how much they matter for this application.
- **Ramachandran scoring is coarse.** Generous boxes over the populated basins,
  not a smoothed reference density with per-residue-type handling.

## A bug worth recording

The Ramachandran metric initially reported that *crystal structures* were 28%
favoured. The dihedral function had `b0 = p1 - p0` where the IUPAC convention
is `p0 - p1` — which offsets every angle by exactly 180°, not merely flipping
its sign, so the output was still a plausible-looking spread of angles.

It was caught by the `native` oracle row: if real protein fails a metric, the
metric is wrong. After the fix, real immunoglobulin chains score 96% favoured
with median (φ, ψ) = (−102°, +130°) — textbook β-sheet. The test that pins it
down asserts that four atoms in a cis arrangement give 0° rather than 180°.

This is why the benchmark carries oracle rows at all, and why metrics have
tests.

## References

The methods here are reimplementations of published work, built to understand
them rather than to improve on them:

- Jumper et al. (2021), *Highly accurate protein structure prediction with
  AlphaFold* — invariant point attention, frame representation.
- Yim et al. (2023), *SE(3) diffusion model with application to protein
  backbone generation* (FrameDiff) — IGSO(3) diffusion on frames.
- Yim et al. (2023), *Fast protein backbone generation with SE(3) flow
  matching* (FrameFlow) — flow matching on SE(3).
- Lipman et al. (2023), *Flow matching for generative modeling*.
- Watson et al. (2023), *De novo design of protein structure and function with
  RFdiffusion*.
- Dauparas et al. (2022), *Robust deep learning-based protein sequence design*
  (ProteinMPNN) — inverse folding and the self-consistency evaluation protocol.
- Lin et al. (2023), *Evolutionary-scale prediction of atomic-level protein
  structure with a language model* (ESM-2 / ESMFold).

Structures from the RCSB PDB. Antibody numbering follows Kabat.

## License

MIT.
