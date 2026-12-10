# Results

What was built, what it achieves, and what it does not. Written to be read by
someone deciding whether the person who wrote it understands the problem, so
the negative results are here too.

Everything below was produced on an M-series MacBook (MPS backend), from
`configs/base.yaml`, in 24 minutes per training run. Commands to reproduce are
in the README; the raw logs are committed under `runs/`.

## Summary

- A conditional SE(3) flow-matching model generates CDR-H3 backbones that are
  **roughly twice as close to the native conformation as an untrained prior**
  and far more physically plausible, while remaining diverse and novel.
- The **epitope conditioning demonstrably matters**: removing it costs 35–40%
  on translation accuracy. The effect is concentrated in *placement* rather
  than *orientation*, which is mechanistically what one would expect.
- The **sequence head is the weak part**: ~30% native CDR-H3 recovery against
  a 98% training recovery. It memorises. The number is in the published range
  for this task, but the generalisation gap is the honest headline.
- A **finding that reversed with more data**, recorded in full below, because
  it is the most useful thing in this report.

## The dataset

| | |
|---|---|
| Candidate entries from two RCSB searches | 3137 |
| Structures downloaded | 2892 |
| **Usable antibody–antigen complexes** | **1240** |
| Sequence clusters | 839 |
| Train / val / test | 868 / 186 / 186 |
| CDR-H3 length (min / median / max) | 3 / 11 / 24 |

Yield is 42%. Every rejection is counted by reason: 901 structures had no
non-immunoglobulin chain (unbound Fab crystals, which a full-text search for
"antibody" finds in quantity), 676 had no recognisable heavy-chain V domain,
95 had no antigen within 10 Å of the loop, and 10 had unmodelled residues
inside CDR-H3.

Two sanity checks on the pipeline, both of which it passes:

- The CDR-H3 length distribution (median 11, range 3–24) matches the known
  human repertoire. The annotation is finding real loops, not arbitrary
  windows between two motifs.
- No test loop is a copy of a training loop. Maximum identity to the nearest
  training CDR-H3 is 0.78, with a mean of 0.53 and no exact matches.

The second check is worth quantifying, because it is the difference between a
real held-out set and a lookup table. Splitting the same 1240 examples at
random instead of by cluster:

| split | mean max-identity to train | p95 | exact copies in test |
|---|---|---|---|
| **by sequence cluster** | 0.53 | 0.67 | **0** |
| at random | 0.72 | 1.00 | **71 of 186 (38%)** |

**A random split would hand 38% of the test set to the model verbatim.** The
PDB contains many depositions of the same antibody — different resolutions,
crystal forms, point mutants — so "generalisation" measured that way is mostly
recall. This is the single cheapest methodological decision in the project and
the one most likely to have inflated results had it been skipped.

**Targeting the search mattered more than any modelling choice made here.** A
single broad query allowing two protein entities yields 20% usable complexes;
the two-query union (Fab complexes with ≥3 protein entities, plus nanobody
complexes with ≥2) yields 42%. That difference is 7.7× the training data,
and — see below — it changed a headline conclusion.

## Training

Both runs: 1.27M parameters, 150 epochs, batch size 8, AdamW at 3e-4 with
cosine decay, ~24 minutes.

| | val loss | val translation (Å²) | val rotation (rad²) | val seq recovery |
|---|---|---|---|---|
| **flow + epitope** | **0.876** | **4.48** | **0.710** | 0.308 |
| flow, no epitope | 1.020 | 6.23 | 0.759 | 0.321 |

Translation error falls from 47.3 Å² to 4.5 Å² (an RMS displacement of ~2.1 Å)
and rotation error from 1.71 to 0.71 rad².

## The finding that reversed: are rotations learned at all?

Average rotation loss plateaus near 1.7 rad². That is almost exactly what a
model predicting **zero** scores, which looks like a model that has learned no
orientations whatsoever.

It is not that simple, and the reason is structural: the rotation prior is
**Haar-uniform on SO(3)**. At small flow times the noisy frame carries
essentially no information about the data frame, so the best achievable
prediction really is zero and the loss there is irreducible. Averaged over all
times, that irreducible mass swamps the part a model can affect — so the
average is close to uninformative.

The diagnostic that answers the question is a per-time-bin comparison against
predicting zero (`runs/*/time_bins.csv`, produced automatically after training).

**First run, 113 training examples** — rotations essentially flat against the
baseline, and *worse* than it at the data end:

| t | rotation MSE | predict-zero | gain |
|---|---|---|---|
| 0.06 | 4.288 | 4.375 | 1.02× |
| 0.69 | 0.416 | 0.512 | 1.23× |
| 0.94 | 0.024 | 0.022 | **0.92×** |

**Final run, 868 training examples** — rotations are learned at every time:

| t | rotation MSE | predict-zero | gain | translation MSE | predict-zero | gain |
|---|---|---|---|---|---|---|
| 0.06 | 2.572 | 4.639 | 1.80× | 10.75 | 127.57 | 11.9× |
| 0.19 | 1.534 | 3.540 | 2.31× | 9.61 | 97.86 | 10.2× |
| 0.31 | 0.848 | 2.456 | 2.90× | 7.25 | 67.71 | 9.3× |
| 0.44 | 0.510 | 1.683 | 3.30× | 5.48 | 46.34 | 8.5× |
| 0.56 | 0.284 | 1.010 | 3.55× | 3.47 | 27.82 | 8.0× |
| 0.69 | 0.148 | 0.518 | 3.49× | 1.97 | 14.22 | 7.2× |
| 0.81 | 0.065 | 0.191 | 2.93× | 0.97 | 5.18 | 5.3× |
| 0.94 | 0.015 | 0.021 | 1.36× | 0.25 | 0.56 | 2.3× |

Three things worth drawing out:

1. **The conclusion "the model cannot learn rotations" was an artefact of
   dataset size**, not of the method or the parameterisation. Had I reported
   the first run's average and stopped, I would have published a wrong claim
   with a plausible mechanism attached to it.
2. **Translations are easier than rotations throughout** (up to 11.9× versus
   3.6×). That is expected: the translation prior is a Gaussian centred on the
   known loop anchors, so it starts with real information, whereas the rotation
   prior is uniform and starts with none.
3. **Both gains collapse at t → 0.94.** Near the data the remaining
   displacement is small and dominated by detail the frame representation
   discards anyway, so there is little signal left to exploit. This is also
   where a velocity parameterisation would have divided by `1 − t ≈ 0.06`;
   predicting the endpoint displacement instead keeps the targets bounded.

The general lesson is the one worth taking to an interview: **an aggregate
metric over a quantity with an irreducible floor can hide the entire effect
you are looking for.** The fix was to pick a baseline the model must beat
(predict zero) and report the comparison conditioned on the variable that
drives the floor.

## Does the model use the epitope?

The point of the project is *conditional* design. If the model ignores the
target, the headline claim is unsupported — so this is tested by retraining
with the epitope removed from the conditioning set and nothing else changed
(same seeds, same batches, same data order; see `mask_segment`).

| t | translation MSE, with epitope | without | penalty |
|---|---|---|---|
| 0.06 | 10.75 | 17.15 | +60% |
| 0.19 | 9.61 | 15.79 | +64% |
| 0.31 | 7.25 | 12.35 | +70% |
| 0.44 | 5.48 | 8.86 | +62% |
| 0.56 | 3.47 | 5.20 | +50% |
| 0.69 | 1.97 | 2.32 | +18% |

Rotations are barely affected (2.572 → 2.652 at t = 0.06, a 3% penalty).

So the epitope conditioning is being used, and **it is used to decide where the
loop goes, not how its residues are oriented.** That is the mechanistically
sensible result: the target surface constrains which region of space the loop
must occupy to make contact, while local backbone orientation is governed
mostly by the loop's own chemistry and its attachment geometry. It is also a
result I would not have predicted in advance, and it is only visible because
the diagnostic separates the two components.

Note the penalty is largest early in the flow — exactly when the model has
nothing else to go on and conditioning information is worth most.

## Benchmark

186 held-out complexes, 8 designs each, identical seeds across methods. Full
table in `runs/base/bench/results.md`; per-target values in `per_target.json`.

**Structure quality** — lower is better except Ramachandran:

| method | closure err (Å) | bond violations | clashes (int / ctx) | Rama favoured | RMSD to native (Å) | diversity (Å) |
|---|---|---|---|---|---|---|
| **flow + inverse folding** | **0.77** | **0.13** | **0.43** / **0.87** | **0.76** | **3.54** | 2.97 |
| diffusion ablation | 0.56 | 0.22 | 0.41 / 1.05 | 0.70 | 3.71 | 3.15 |
| no-epitope ablation | 1.31 | 0.28 | 0.78 / 1.25 | 0.70 | 4.16 | 3.21 |
| prior (untrained) | 10.01 | 0.97 | 1.21 / 5.56 | 0.36 | 12.21 | 12.10 |
| linear baseline | 1.53 | 0.79 | 3.90 / 3.15 | 0.43 | 19.02 | 21.26 |
| *native (oracle)* | *0.03* | *0.01* | *0.06 / 0.15* | *0.90* | *0.00* | *0.00* |

**Sequence design**, all scored on native backbones so the comparison is only
about sequence modelling:

| method | native recovery | pairwise identity | max identity to train |
|---|---|---|---|
| *native sequence (ceiling)* | *1.00* | *1.00* | *0.53* |
| **inverse folding head** | **0.30** | 0.61 | 0.60 |
| PSSM over training loops | 0.15 | 0.16 | 0.50 |
| ESM-2 35M infill | 0.07 | 1.00 | 0.36 |
| uniform (floor) | 0.05 | 0.05 | 0.35 |

### What this shows

**The trained model dominates both naive baselines.** Against the untrained
prior it improves closure error 13×, bond violations 7.7×, and native RMSD 3.4×
(3.54 Å vs 12.21 Å), while reaching 0.76 of native-level Ramachandran quality.

**The `linear` baseline earned its place in the table.** It closes the loop
tolerably (1.53 Å) — better than the no-epitope ablation — so a table reporting
only closure would make it look competitive. Its RMSD is 19.0 Å, the worst of
any method including the untrained prior, and it has 9× the internal clashes of
the flow model. A loop can attach correctly at both ends and still be threaded
through the protein. This is precisely the reading-two-columns-together point
that the benchmark exists to force.

**Designs are diverse and not copied.** Within-target diversity is 2.97 Å RMSD
— the model is not emitting one answer eight times — while maximum identity to
any training loop is 0.58, in line with the 0.53 the *native* test loops
themselves score. Nothing is being recalled from training.

**Epitope conditioning helps sample quality, not just loss.** RMSD 3.54 vs
4.16 Å, closure 0.77 vs 1.31 Å, bond violations 0.13 vs 0.28. Consistent with
the per-time analysis above, and visible in the thing we actually care about.

**Flow and diffusion are statistically indistinguishable here.** Flow is better
on RMSD (3.54 vs 3.71) and bond geometry (0.13 vs 0.22); diffusion is better on
closure (0.56 vs 0.77). At 186 targets and this effect size, **this does not
support a claim that either method is superior** for the problem. The defensible
statements are the practical ones: flow matching needed one closed-form geodesic
where diffusion needed a numerically tabulated IGSO(3) density, and it samples
deterministically in few steps.

One trap worth naming: the diffusion run reaches a *lower validation loss*
(0.711 vs 0.876), which looks like a win and is not a comparison at all. The two
processes corrupt frames differently, so at the same nominal `t` the expected
endpoint displacement differs — the losses are on different scales. Only
generated-sample metrics compare the two, which is why the table above, not the
training curve, is the evidence.

**The inverse-folding head beats sequence-only methods by a clear margin** — 2×
the PSSM and 4× ESM-2 infill — so the structural conditioning is doing real
work rather than being decoration. But at 0.30 against a 1.00 ceiling, and 0.98
on its own training data, it is the weakest component.

Two caveats on the sequence rows. ESM-2 35M is the smallest model in the family
and its pairwise identity of 1.00 shows it returns the same answer every time
(it is decoded greedily); a larger ESM with sampling would do better, and its
0.07 should be read as "a small pLM with no structural input", not as a verdict
on protein language models. And recovery is measured against a single crystal
sequence, which penalises designs that are plausible but not native — the
metric that would not is the forward-folding check this project lacks.

### A qualitative check

Designs for three held-out targets (`make sample`, written as PDB files with
designed residues flagged at B-factor 100):

| target | native CDR-H3 | three designs |
|---|---|---|
| 1DQJ | `WGGDV` | `LYYDH`, `KGAVY`, `GGGKY` |
| 1JHL | `DDNYGAMDY` | `HDYYYYFDY`, `YYYYGSFDY`, `ERDYGYFDY` |
| 1JPS | `DTAAYFDY` | `GGGYAMDY`, `GYGWDFDF`, `RVGSAFDY` |

The model has learned the conserved C-terminal motif of CDR-H3 — the
J-region-derived `...FDY` / `...MDY` — and reproduces it in designs for both
nine- and eight-residue loops while varying the hypervariable middle. That is
the right division of behaviour: conserved where real repertoires are
conserved, diverse where they are diverse. It is also the kind of thing no
scalar metric in the table reports, which is why the PDB export exists.

## Limitations

Restating the README's list with what the runs now show:

- **No forward-folding self-consistency.** The standard protocol refolds the
  designed sequence and measures scRMSD to the intended backbone. It is the
  single most informative missing number, it needs a GPU, and `eval/metrics.py`
  is structured so it drops in as another column. What is measured here —
  geometric plausibility, native RMSD, recovery, diversity, novelty — is
  weaker, and no claim here should be read as designability.
- **The sequence head memorises.** 98% train recovery against ~30%
  validation. Dropout at 0.1 did not close it. At 868 training loops and 0.6M
  parameters in the head, that is unsurprising; the fixes in order of expected
  value are more data, a pretrained sequence encoder, and tying the head's
  capacity to the data rather than to the structure trunk.
- **Rotations remain much harder than translations**, and the gain collapses
  near the data end. A richer rotation prior — anything better than uniform,
  e.g. conditioned on the anchor frames — is the obvious next experiment.
- **1240 complexes in 839 clusters** is small. Every comparison here is weak
  evidence, and the reversal documented above is a direct demonstration of why.
- **Backbone only**, ideal internal geometry, coarse Ramachandran basins, and
  heuristic (not ANARCI) annotation. Nanobodies are under-represented.

## What I would do next, in order

1. **Forward-folding evaluation.** Without it, "designable" is not established.
   Everything else is secondary to this.
2. **More data.** The yield work suggests the ceiling is nearer 5–10k complexes
   with better queries plus SAbDab; the reversal above says this is where the
   returns are.
3. **A better rotation prior.** Uniform on SO(3) throws away the fact that a
   loop residue's orientation is strongly constrained by its neighbours.
4. **Regularise or replace the sequence head**, and evaluate it separately on
   crystal backbones so its errors are not confounded with the structure
   model's.
5. **Scale up** with `configs/cuda.yaml`: depth before width, since each IPA
   block is one round of geometric message passing.

## Two bugs worth recording

**A 180° dihedral error.** The Ramachandran metric reported that *crystal
structures* were 28% favoured. The dihedral used `b0 = p1 - p0` where the IUPAC
convention is `p0 - p1`; that negates both arguments of `atan2` and so shifts
every angle by exactly 180°, rather than merely flipping its sign — the output
was still a plausible-looking spread of angles. It was caught by the `native`
oracle row in the benchmark: if real protein fails a metric, the metric is
wrong. After the fix, real immunoglobulin chains score 96% favoured with median
(φ, ψ) = (−102°, +130°), textbook β-sheet.

**Three float64-on-MPS crashes.** Apple's MPS backend has no float64 at all.
Three separate places upcast for numerical reasons — the SVD in
`project_to_so3`, an index tensor in `clash_count`, and the IGSO(3) inverse-CDF
table. All three passed the entire 123-test suite, because every test runs on
the CPU, and all three surfaced only when something ran on the laptop GPU. The
last one took down a 150-epoch ablation 24 minutes in.

The structural fix was to stop making it a per-site decision: the CPU is now
the explicit boundary for all metrics and all random draws, which also makes
reported numbers and sampled designs identical across devices. The residual
lesson is that **device-conditional code needs device-conditional testing**,
and CI here cannot provide it — so the remaining defence is tests that pin the
dtype and the device each table is allowed to live on.
