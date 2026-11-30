# Simplicial Jet Classifier: Phase 0 & 1 Guide

This guide explains the rebuilt data and training pipeline for a reader who
knows some machine learning but **no particle physics**. It covers:

- what the data is
- what every feature means
- which file does what
- what was wrong before
- how to check that it now works

> Status:
> * **Phase 0** (sanity harness) and **Phase 1** (real features and correct complexes) are done.
> * **Phase 2** (the `sccnn` model: message passing within and *between* nodes, edges and triangles) is done. See §4.1.
> * **Phase 3** (training pipeline: configs, early stopping, held-out test evaluation, worker data loading) is done. See §4.2.
> * Phase 4 (ablations and radius scan at scale) is next.

---

## 1. The physics in five minutes

### 1.1 What is a jet?
At the LHC, protons collide and produce quarks and gluons. These are never seen
directly. Each one turns into a narrow spray of tens to hundreds of ordinary
particles. That spray is called a **jet**. The detector measures each particle in
the spray. These particles are the jet's **constituents**.

### 1.2 What are we classifying?
The data is the public **top-tagging reference dataset** (Kasieczka et al.,
[zenodo 2603256](https://zenodo.org/records/2603256)).

| Label | Name | What it is |
|---|---|---|
| `1` | **top jet** (signal) | A heavy *top quark* decayed into 3 lighter quarks. The jet usually has **3 sub-clusters ("prongs")** and a total mass of about 173 GeV. |
| `0` | **QCD jet** (background) | One ordinary quark or gluon. It usually has **one dense core** plus soft radiation and a lower mass. |

So the task is, roughly: *does this spray of particles have three-prong
structure, or one?* That is a question about the **shape** of a point cloud,
which is why topological and simplicial methods are a natural fit.

> The repository is named "QuarkGluon", but this dataset is top vs QCD (`is_signal_new`).
> A quark-vs-gluon dataset would need a different download.

### 1.3 How a particle is described
Each particle comes as a **four-momentum** `(px, py, pz, E)`:

* `px, py, pz`: momentum along the three axes, in GeV. The beam runs along `z`.
* `E`: energy, in GeV.

Physicists convert these into more natural coordinates:

| Symbol | Name | Meaning | Formula |
|---|---|---|---|
| `pT` | transverse momentum | How hard the particle moves *sideways* from the beam. This is the most important "size" of a particle. | `sqrt(px² + py²)` |
| `η` (eta) | pseudorapidity | Angle away from the beam, rescaled so that equal steps correspond roughly to equal detector area. η = 0 is perpendicular to the beam. | `asinh(pz / pT)` |
| `φ` (phi) | azimuth | Angle *around* the beam, in [-π, π). **It is periodic**: +3.1 and -3.1 are neighbours. | `atan2(py, px)` |
| `m` | invariant mass | Mass of a *group* of particles combined. It is large when the group came from a heavy particle such as the top. | `sqrt((ΣE)² − |Σp|²)` |

### 1.4 The (Δη, Δφ) plane
A jet occupies a small disc of radius about 0.8 in the (η, φ) plane. We
measure every particle **relative to the jet axis**, which is the direction of
the summed momentum of all constituents:

* `Δη = η − η_jet`
* `Δφ = wrap(φ − φ_jet)`, where `wrap` maps the difference back into [-π, π)
* `ΔR = sqrt(Δη² + Δφ²)`, the angular distance

**The (Δη, Δφ) plane is the "image" of the jet.** It is the space in which we
build the simplicial complex. Distances there are angles, which is physically
meaningful. Distances in raw `py` (GeV) are not.

---

## 2. From particles to a simplicial complex

A **simplicial complex** generalises a graph:

| Rank | Simplex | In a jet | Count (r = 0.2, mean) |
|---|---|---|---|
| 0 | node | one particle | ≈ 47 |
| 1 | edge | a pair of particles closer than `r` in (Δη, Δφ) | ≈ 255 |
| 2 | triangle (face) | three particles that are pairwise closer than `r` | ≈ 1050 |

This construction is the **Vietoris–Rips complex** at scale `r` (`--radius`,
default 0.2). Dense prongs become clusters of filled triangles. Gaps between
prongs stay empty. This is the topological signal we want the network to read.

**Boundary matrices** describe how the ranks connect:
* `B1` (nodes × edges): edge (i, j) has `-1` at node i and `+1` at node j.
* `B2` (edges × triangles): triangle (i, j, k) has `+1` on edge (j,k), `-1` on (i,k) and `+1` on (i,j).
* These signs give `B1 · B2 = 0` ("the boundary of a boundary is empty"). A unit test checks this exactly.

**Hodge Laplacians** give the "diffusion" operator for each rank:
* `L0 = B1 B1ᵀ`. This is the ordinary graph Laplacian (also tested).
* `L1 = B1ᵀ B1 + B2 B2ᵀ`. The first term couples edges that share a node; the second couples edges that share a triangle.
* `L2 = B2ᵀ B2`. This couples triangles that share an edge.

The network filters each rank's features with polynomials of its Laplacian
(Chebyshev filters). This is the "convolution" of a simplicial neural network.

---

## 3. Every feature, explained

All features are **standardised**: the mean and standard deviation are
computed on the *training split only* and applied to every split.

### 3.1 Node (particle) features: 7 per particle
| Name | Meaning | Why it helps |
|---|---|---|
| `log_pt` | log of the particle's pT | Hard (energetic) particles carry the decay information. Soft ones are mostly noise. Logs tame the heavy tail. |
| `log_e` | log of the particle's energy | Same idea, includes the longitudinal motion |
| `log_pt_rel` | log(pT / pT_jet) | Share of the jet's momentum, independent of the overall jet energy |
| `log_e_rel` | log(E / E_jet) | Same, for energy |
| `deta` | Δη to the jet axis | Position in the jet image |
| `dphi` | Δφ to the jet axis (wrapped) | Position in the jet image |
| `dr` | ΔR to the jet axis | How far from the core. Top jets spread energy wider. |

### 3.2 Edge (particle-pair) features: 4 per edge
These are the same pairwise quantities used by state-of-the-art taggers (ParticleNet, ParT).

| Name | Meaning | Why it helps |
|---|---|---|
| `dr_ij` | angular distance between the two particles | How collimated the pair is |
| `log_kt` | log(min(pT_i, pT_j) · ΔR_ij) | "Hardness" of a split. Heavy-particle decays produce hard, wide splits. QCD prefers soft or collinear ones. |
| `z` | min(pT_i, pT_j) / (pT_i + pT_j), in (0, 0.5] | Momentum sharing. Decays share momentum more evenly than QCD radiation. |
| `log_m2` | log of the pair's invariant mass² | Pairs from a W boson inside the top cluster near m_W ≈ 80 GeV |

### 3.3 Triangle (particle-triplet) features: 4 per face
| Name | Meaning | Why it helps |
|---|---|---|
| `log_m2` | log of the three-particle invariant mass² | Three-body mass. The top decays to three quarks. |
| `pt_frac` | (pT_i + pT_j + pT_k) / Σ pT of all constituents | How much of the jet a local cluster carries |
| `area` | triangle area in (Δη, Δφ) | Local density. Tight cores give tiny triangles. |
| `perimeter` | triangle perimeter in (Δη, Δφ) | Local spread |

### 3.4 Jet-level features: 5 per jet
These are appended to the pooled representation before the classifier head. They also make up the whole input of the logistic-regression baseline.

| Name | Meaning |
|---|---|
| `log_jet_pt` | log of the jet's total pT (roughly constant here: 550–650 GeV by dataset design) |
| `log_jet_e` | log of the jet's energy |
| `jet_mass` | invariant mass of all constituents. **This is the single strongest classical variable**: about 173 GeV for top, lower for QCD. |
| `n_constituents` | number of particles |
| `girth` | pT-weighted mean ΔR, i.e. how "wide" the jet is |

---

## 4. Which file does what

```
downloads/converted/{train,val,test}/*.parquet   <- produced earlier by datasets.py
        │  (flat per-particle arrays: x=px, y=py, z=pz, t=E, + jet_nparticles, label)
        ▼
simplicial_jets/data.py::iter_parquet_jets        split files into jets, label = is_signal_new
        ▼
simplicial_jets/data.py::process_jet
   ├─ keep the 64 highest-pT particles             (--max-constituents)
   ├─ kinematics.py::jet_kinematics               node + jet features, (Δη, Δφ)
   ├─ complex.py::rips_complex                    edges, triangles at radius r
   ├─ complex.py::edge_features / face_features
        ▼
preprocess_simplicial.py  ->  data_simplicial/r0.2/{split}.npz + {split}_meta.json
        ▼
simplicial_jets/data.py::SimplicialJetDataset     standardise (train stats) | 'random' ablation
        ▼
simplicial_jets/data.py::collate                  block-diagonal batch, B1, B2,
                                                  normalised Hodge Laplacians (HodgeOperator)
        ▼
simplicial_jets/models.py   JetLogReg | DeepSets | SCNN | SCCNN (Phase 2)  -> 1 logit per jet
        ▼
train_simplicial.py         (Phase 3) config file, BCEWithLogits, AdamW + OneCycle,
                            best-val-AUC checkpoint, early stopping, --test once,
                            JSONL logs + summary JSON in runs/
configs/sccnn.yaml          default Phase 2/3 run
simplicial_jets/metrics.py  accuracy, ROC-AUC, background rejection @ 30% signal eff.
tests/test_simplicial_pipeline.py   28 tests (see §7)
```

### Module details
* **`simplicial_jets/kinematics.py`**: four-momenta to pT, η, φ, mass, with Δφ wrapping. Has no state and uses only numpy.
* **`simplicial_jets/complex.py`**: builds the Rips complex in pure numpy. It is tested to give exactly the same simplices as `gudhi.RipsComplex`, so gudhi is not needed at runtime. Also builds boundary indices and edge/triangle features.
* **`simplicial_jets/data.py`**:
  * **On-disk format:** one `.npz` per split, CSR-style. Features of all jets are concatenated, and `*_ptr` arrays mark where each jet starts. Only edge and triangle *index lists* are stored. Laplacians are rebuilt per batch, so features and operators are never frozen into multi-GB pickles. The old `test_Ls.pt` was 5.4 GB. The new 20k-jet `train.npz` is 1.0 GB uncompressed, and about 80% of that is triangle features and indices at r = 0.2; a smaller r shrinks it sharply. For the full 1.2M jets, use a smaller r, `np.savez_compressed`, or per-chunk files.
  * **`collate`:** concatenates many jets into one big disconnected complex. Every operator is block-diagonal, so jets never exchange information. `batch0/1/2` record which jet each simplex belongs to, for pooling.
  * **`HodgeOperator`:** applies the normalised Laplacian `L̃ = 2L/b − I` **without forming L**:
    * It computes `L·x` as `Bᵀ(B·x) + B'(B'ᵀ·x)`. With about 1000 triangles per jet, `B2ᵀB2` has millions of non-zeros, while `B2` has exactly 3 per column. This made the model about 2× faster and batching about 10× faster.
    * `b` is a per-jet Gershgorin bound on the largest eigenvalue, which keeps the spectrum inside [-1, 1] as Chebyshev filters require. It replaces `scipy.eigsh`, which used to crash on jets with 1–3 particles.
* **`simplicial_jets/models.py`**:
  * `JetLogReg`: a linear model on the 5 jet features.
  * `DeepSets`: a per-particle MLP plus mean/max pooling. It uses no complex, so it shows what the topology adds.
  * `SCNN`: the original idea, corrected and vectorised:
    * per rank: embedding, then 3 residual blocks of (Chebyshev filter K = 3, LayerNorm, GELU)
    * mean and max pooling per rank per jet, concatenated with the jet features
    * MLP head (with a non-linearity, unlike before), giving 1 logit

  Ranks interact only at the readout. Phase 2 adds `B1`/`B2` messages *between* ranks.
* **`train_simplicial.py`**: one entry point for every model.
  * `--overfit N` turns off dropout and weight decay and evaluates on the same N jets.
  * `--features random` reproduces the old inputs: uniform noise features and zero jet features, on the true complex.
  * Logs one JSON line per epoch and saves the best-val-AUC checkpoint.

### 4.1 Phase 2: the `sccnn` message-passing model (`simplicial_jets/models.py::SCCNN`)

**Intuition.** In a graph neural network, each particle updates its state from its neighbours. Here that idea is extended to all three ranks:

* **Particles (nodes)** listen to:
  * nearby particles, through `L0`
  * the edges they belong to, through `B1`. A particle learns, for example, "I am part of a hard, evenly shared split".
* **Edges** listen to:
  * edges sharing a particle, through the *lower* Laplacian `B1ᵀB1`
  * edges sharing a triangle, through the *upper* Laplacian `B2B2ᵀ`
  * their two end particles, through `B1ᵀ`
  * the triangles they belong to, through `B2`
* **Triangles** listen to:
  * triangles sharing an edge, through `B2ᵀB2`
  * their three edges, through `B2ᵀ`

  A triangle inside a dense prong thus learns about the pairwise splittings it is made of.

After several rounds (`--layers`, default 3), information has travelled across ranks and along the jet. One layer for rank k is:

```
h_k  ←  h_k + Dropout(GELU(LayerNorm(
          W  · [h_k, T₁(L_down) h_k, T₁(L_up) h_k, ...]                      # same-rank neighbours
        + W_lo · [B_kᵀ h_{k-1},  mean over faces   of h_{k-1}]              # from the rank below
        + W_hi · [B_{k+1} h_{k+1}, mean over cofaces of h_{k+1}] )))        # from the rank above
```

* `T_j` are Chebyshev polynomials of the normalised **lower and upper** Laplacians, kept *separate* with their own weights. Mixing them into one Hodge Laplacian, as `scnn` does, loses the distinction between "shares a particle" and "shares a triangle".
* The **signed** message `Bᵀ h` gives oriented differences: for edge i→j it is `h_j − h_i`, a "gradient" along the edge. The **unsigned, averaged** message gives plain neighbourhood means. Both are given to the network.
* All ranks are updated *simultaneously* from the previous layer's states. The readout is mean+max per rank, concatenated with the jet features, then a 3-layer MLP producing 1 logit.
* `--ranks 0,1` or `--ranks 0` drops ranks and their messages cleanly, for the Phase 4 ablations.
* The Laplacians are applied in factored form (§4, `HodgeOperator`), so there is no dense or explicit `B2ᵀB2`. A batch with no triangles at all is handled.

### 4.2 Phase 3: the training pipeline (`train_simplicial.py`)
| Feature | Flag | Notes |
|---|---|---|
| One entry point for all models | `--model logreg\|deepsets\|scnn\|sccnn` | Replaces the loops in `scnn/model.py` and `scnn/model_lightning.py`, which are deprecated |
| Config files | `--config configs/sccnn.yaml` | YAML or JSON. CLI flags override the file. **Unknown keys raise an error**, so a typo can't silently do nothing. |
| Loss | — | 1 logit + `BCEWithLogitsLoss`. Non-finite loss raises with the offending jet ids. Prints a warning if classes are unbalanced. |
| Optimiser | `--lr --weight-decay` | AdamW + OneCycle schedule, gradient clipping at 1.0 |
| Model selection | `--patience` | Keeps the best val-AUC checkpoint (`<tag>.pt`). Early-stops after N epochs without a gain. |
| Held-out test | `--test` | Reloads the **best** checkpoint and evaluates `test.npz` **once**, written to `<tag>_summary.json` |
| Fast data loading | `--workers N` | Batching (`collate`) runs in N background processes with prefetching. Tested to give identical batches. |
| Device | `--device auto\|cpu\|cuda`, `--threads` | Apple MPS lacks the sparse ops used, so it runs on CPU or CUDA |
| Reproducibility | `--seed` | The full config is written as the first line of the JSONL log |
| Overfit gate | `--overfit N` | Removes dropout and weight decay; evaluates on the same N jets |

---

## 5. What was wrong before, and how it was fixed

| # | Old behaviour | Effect | Fix |
|---|---|---|---|
| 1 | Node/edge/face inputs were `torch.rand(...)` | The network saw noise. Loss stuck at ln 2 = 0.693, and test accuracy stayed at 0.4418 (always one class). | §3 physics features |
| 2 | Complex built on `['y', 'phi']`, where `y` is **p_y in GeV**, not rapidity | Distances dominated by GeV; `filtration_val=25` meaningless | (Δη, Δφ) relative to the jet axis, radius in angle units |
| 3 | `max_dimension=1` (no triangles), but the model indexed `Ls[2]` | IndexError on every jet, silently swallowed by `try/except: continue` | `max_dim=2`; empty ranks handled; no exception swallowing |
| 4 | `del all_labels[i]` inside a loop over `i` | Every label after the first failure shifted by one | No deletion; each jet carries its `jet_id` and label (tested) |
| 5 | `eigsh(k=1)` normalisation | Crashed on 1–3-particle jets | Gershgorin bound (tested: spectrum ⊆ [-1, 1]) |
| 6 | Test loop compared against `labels_grnd` (a *training* label) | Meaningless test accuracy | Shared `run_epoch` for train and val |
| 7 | Loss on 2 logits vs one-hot labels, accuracy `int(sum/2)` | Confusing metrics | 1 logit + `BCEWithLogitsLoss`; AUC and background rejection |
| 8 | Classifier head Linear → Dropout → Linear with no activation | Head collapsed to a linear map | MLP with GELU |
| 9 | Python loops over batch × channel in `chebyshev.assemble`; batch size 1 | Very slow | Vectorised sparse ops on block-diagonal batches |
| 10 | `vector.zip({'px','py','z','E'})` and `'pt'` column called `jet_pt` | Confusing names | Kinematics recomputed directly from (px, py, pz, E) |

The legacy files (`scnn/model.py`, `scnn/model_lightning.py`,
`coordinates_extract.py`) are **left untouched** for reference. The new
pipeline does not import them.

---

## 6. How to run

Environment: the `torch-nightly` conda env, which has torch, numpy, scipy, awkward and gudhi. gudhi is only used by one test.

```bash
PY=python   # the interpreter of your environment

# 1. preprocess (about 8 s for 25k jets)
$PY preprocess_simplicial.py --splits train val test --max-jets 20000 5000 5000 --radius 0.2 --out data_simplicial/r0.2

# 2. tests
$PY -m unittest tests.test_simplicial_pipeline -v

# 3. Phase-0 gate: must reach ~100% accuracy
$PY train_simplicial.py --model scnn --overfit 256 --epochs 60 --batch-size 64 --lr 3e-3 --out runs/smoke

# 4. baselines, model, and the random-feature ablation
$PY train_simplicial.py --model logreg   --epochs 10 --lr 1e-2 --out runs/smoke
$PY train_simplicial.py --model deepsets --epochs 10            --out runs/smoke
$PY train_simplicial.py --model scnn     --epochs 5             --out runs/smoke
$PY train_simplicial.py --model scnn --features random --epochs 5 --out runs/smoke

# 5. Phase 2/3: message-passing model from the config, with one final test evaluation
$PY train_simplicial.py --model sccnn --overfit 256 --epochs 40 --batch-size 64 --lr 3e-3 --out runs/smoke
$PY train_simplicial.py --config configs/sccnn.yaml --test
```

Use `--ranks 0` or `--ranks 0,1` to run the SCNN on nodes only or on nodes and edges.

### Reading the metrics
* **acc**: fraction of jets classified correctly at logit > 0.
* **auc**: probability that a random top jet scores higher than a random QCD jet. 0.5 means guessing; 1.0 means perfect.
* **rej30**: 1/ε_B at ε_S = 30%. If we keep 30% of top jets, this is how many QCD jets we see per one that passes. **This is the field's standard number**: published taggers range from about 1/0.0016 ≈ 600 (simple) to about 1600–2000 (ParticleNet/ParT) on the full 1.2M-jet training set.

---

## 7. Test suite (`tests/test_simplicial_pipeline.py`)

| Test | Checks |
|---|---|
| `TestKinematics.*` | pT/η/φ against hand-computed values; Δφ wrap across ±π; jet mass; no NaNs |
| `test_matches_gudhi` | numpy Rips complex has exactly gudhi's edges and triangles |
| `test_boundary_of_boundary_is_zero` | `B1·B2 = 0`; `L0` equals the graph Laplacian D − A |
| `test_wrapping_creates_edge_across_pi` | particles at φ = ±(π − 0.02) are connected |
| `test_tiny_jets_do_not_crash` | 1-, 2- and 3-particle jets give finite features |
| `test_edge_and_face_features` | ΔR, kT, z, area and perimeter on a hand-built triangle |
| `test_labels_stay_aligned` | label ↔ jet_id stays correct, including degenerate jets |
| `test_collate_block_structure_and_spectrum` | no cross-jet entries; symmetric; eigenvalues in [-1, 1]; B1·B2 = 0 in a batch |
| `test_factored_operator_matches_explicit_hodge_laplacian` | `HodgeOperator` equals the explicit `diag(s)·L − I` |
| `test_batched_forward_equals_single_jet_forward` | batching does not mix jets: batched outputs equal per-jet outputs |
| `test_random_feature_mode` | ablation features are deterministic and the right shape |
| `test_saved_npz_roundtrip` | disk format round-trips |
| `TestMetrics.*` | AUC against brute force; background rejection |
| `test_scnn_overfits_small_set` | **Phase-0 gate**: SCNN memorises 64 synthetic jets |
| `TestSCCNN.test_up_down_operators_match_explicit` | separate lower/upper edge Laplacians are correct, with spectrum in [-1, 1] |
| `test_normalised_incidence_is_a_mean` | unsigned messages are true averages over faces and cofaces |
| `test_inter_rank_messages_flow` | changing *triangle* features changes the output with ranks 0,1,2 but not with rank 0 alone |
| `test_messages_cross_ranks_inside_a_layer` | node updates depend on edge states through `B1` |
| `TestSCCNN.test_batched_forward_equals_single_jet_forward` | message passing never leaks between jets in a batch |
| `test_handles_batches_without_triangles` | a batch with zero triangles runs |
| `test_sccnn_overfits_small_set` | Phase-0 gate for the new model |
| `test_end_to_end_with_config_early_stop_and_test` | full `train_simplicial.main` on temporary train/val/test files: YAML config applied, early stop, checkpoint saved, test metrics in the summary |
| `test_unknown_config_key_is_rejected` | a typo in a config raises an error |
| `test_worker_dataloader_matches_inline` | multi-process loading gives the same batches in the same order |
| `TestRealData` | parquet reader splits jets correctly; labels and η match the stored columns; all constituents within the jet cone |

---

## 8. Smoke-run results (20k train / 5k val jets, CPU)

All runs use 20k training jets and 5k validation jets (1.7% of the full training set), r = 0.2, on CPU. Treat them as **smoke tests, not benchmarks**. With 5k validation jets, a rejection of 405 vs 810 is a difference of about 3 QCD jets passing the cut, so **rej30 is very noisy here; compare AUC.**

### 8.1 Phase-0 gate (memorise 256 real jets)
| Model | Result |
|---|---|
| `scnn` (lr 3e-3, 60 epochs) | **Passed**: 100% accuracy, loss 4e-4 by epoch 30 |
| `sccnn` (lr 3e-3, 40 epochs planned) | **Not passed.** Validation AUC reached 0.9999 by epoch 14, but training loss swung between 0.06 and 1.75 and train accuracy never held at 100%. Early stopping (patience 5 on val AUC) ended the run at epoch 19. **Likely causes:** a confirmed harness bug, where early stopping should not apply in overfit mode (now fixed), and, probably, lr 3e-3 being too high for the deeper model. The unstable loss suggests this, but it is not yet verified. The synthetic overfit test (`test_sccnn_overfits_small_set`, lr 3e-3, full batch) passes. **Re-run at lr 1e-3, 40 epochs, no early stopping: passed** (100% train accuracy, loss 0.0008; `runs/ablation/overfit/`). |

### 8.2 Baselines and ablations run so far
| Run | What it tests | Epochs | Val acc | Val AUC | Val rej30 |
|---|---|---|---|---|---|
| `logreg` (5 jet-level numbers) | How far classical jet variables go | 10 | 0.900 | 0.925 | 20 |
| `deepsets` (particles, **no complex**) | Value of per-particle features without topology | 10 | 0.905 | 0.961 | 128 |
| `scnn` physics features, ranks 0,1,2 | Corrected original model (intra-rank filters only) | 5 | 0.919 | 0.974 | 810 |
| `scnn` **random features**, ranks 0,1,2 | The old setup's inputs on correct complexes: how much the shape alone carries | 5 | 0.813 | 0.886 | 30 |
| `sccnn` physics features, ranks 0,1,2 | Phase-2 message passing | 5 | 0.928 | 0.978 | 486 |

**Reading the table:**
* **Physics features matter most.** On the same model, switching from random to physics features raises AUC from 0.886 to 0.974.
* **The complex alone carries signal.** Even with pure-noise features, the correctly built complex reaches AUC 0.886. The jet's three-prong vs one-core *shape* is visible to the network through the Laplacians and the simplex counts. So the old pipeline's AUC of 0.5 was caused **mainly by its bugs** (wrong coordinates, shifted labels, silently skipped jets), not only by the noise inputs.
* **Topology adds to particles.** Both simplicial models beat DeepSets (0.961) after only 5 epochs, against 10 for DeepSets. SCCNN is slightly ahead of SCNN (0.978 vs 0.974). That gap is within what a 5-epoch, single-seed run can resolve, so it needs the full Phase 4 runs to confirm.
* **Train vs val:** val metrics are *above* train metrics for every model, because dropout is active during training and the OneCycle learning rate is high early on. This is not leakage. Standardisation statistics come from train only, and val is a different set of files.

### 8.3 Held-out test (5k test jets, best-val checkpoint, evaluated once)
| Run | Test acc | Test AUC | Test rej30 |
|---|---|---|---|
| `sccnn` physics, ranks 0,1,2 | 0.918 | 0.974 | 321 |
| `scnn` physics, ranks 0,1,2 | 0.913 | 0.970 | 214 |

### 8.4 Radius × simplex-level ablation (100k train / 10k val / 30k test jets)
`sccnn`, physics features, at most 5 epochs, early-stopping patience 2, seed 0. Every run's best epoch was its
last one (epoch 5), so all models were still improving. Data in `data_full/r{0.1,0.2}`, logs in
`runs/ablation/r{0.1,0.2}/`, full log `runs/ablation/ablation.log`.

| Radius | Levels used (`--ranks`) | Params | Test acc | Test AUC | Test rej30 | Sec / epoch |
|---|---|---|---|---|---|---|
| 0.1 | particles, no links (`0`) | 43k | 0.920 | 0.9737 | 290 | 16 |
| 0.1 | + edges (`0,1`) | 150k | 0.927 | 0.9779 | 408 | 72 |
| 0.1 | + edges, triangles (`0,1,2`) | 258k | 0.927 | 0.9769 | 368 | 218 |
| 0.2 | particles, no links (`0`) | 43k | 0.920 | 0.9737 | 290 | 31 |
| 0.2 | + edges (`0,1`) | 150k | **0.931** | **0.9808** | 520 | 174 |
| 0.2 | + edges, triangles (`0,1,2`) | 258k | **0.932** | 0.9801 | **539** | 805 |

**How to read this:**
* **"No links" means no message passing at all.** With only rank 0 selected, the model also switches off the
  particle-to-particle Laplacian L0 (`models.py`, `SCCNN.forward`: L0 is used only when rank 1 is present). Each
  particle is embedded on its own and then pooled, much like DeepSets. That is why the two "no links" rows are
  identical: the radius changes the links, and this model uses none. A true "particle graph only" run (L0 on,
  no edge features) has not been done.
* **Edges help clearly:** +0.004 to +0.007 AUC, and rejection rises from 290 to 408 or 520.
* **A larger radius helps:** r = 0.2 beats r = 0.1 for both the edges and the triangles variants.
* **Triangles show no clear gain** at this budget: −0.001 AUC at both radii, with rejection −40 at r = 0.1 and +19
  at r = 0.2. That is within single-seed noise. They cost 3–5× the time per epoch.

### 8.5 Still to do
* Final run of the best configuration (r = 0.2, `--ranks 0,1`) for ~20 epochs with 3 seeds.
* A "particle graph only" ablation (L0 on, ranks 1 and 2 off) and a Chebyshev order (`--K`) scan.
* `sccnn` with random features at 100k jets.
* Pileup robustness on the ATLAS Top Tagging Open Data Set (slice being downloaded by `fetch_atlas.py`,
  pT window 1100–1350 GeV).

---

## 9. Known limitations and next steps
* **Triangle count:** at r = 0.2 there are about 1050 triangles per jet, and rank 2 dominates compute (about 6 ms per jet per step on CPU). Phase 4 scans r ∈ {0.1, 0.15, 0.2, 0.3}; smaller r gives far fewer triangles.
* **Small runs only.** Results use 20k of the 1.2M training jets for a few epochs. They are smoke tests, not benchmarks.
* **Test split unused.** `test` should be preprocessed and used once, at the end.
