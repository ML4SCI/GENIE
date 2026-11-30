# Non-Local GNNs for Jet Classification: Going beyond Graphs

Simplicial neural networks for classifying particle jets as **top quark** vs **QCD** (light quark/gluon).
Each jet is turned into a *Vietoris–Rips simplicial complex*: particles are nodes, nearby pairs are edges, and nearby triplets are filled triangles. The network then passes messages within and *between* these levels.

This started as a Google Summer of Code 2024 project with ML4SCI (mentors: Tom Magorsch, Prof. Sergei Gleyzer).
Background and motivation are in the blog post [*Non-Local GNNs for Jet Classification: Going beyond Graphs*](https://medium.com/@pankajbakshi88/non-local-gnns-for-jet-classification-going-beyond-graphs-5b62286e5c58).
There is also a short write-up in [`report/report.pdf`](report/report.pdf) and a beginner-friendly guide to the whole pipeline in [`docs/SIMPLICIAL_PIPELINE.md`](docs/SIMPLICIAL_PIPELINE.md).

![Architecture](report/figures/architecture.png)

## Main findings

**Results are on the Top Quark Tagging Reference Dataset ([Kasieczka et al.](https://zenodo.org/records/2603256)).**
Training used 100k jets, with 10k for validation and 30k for testing, on a single CPU.
Each run trained for at most 5 epochs with one seed.
The best epoch was always the last, so all numbers are lower bounds rather than converged results.

| Rips radius r | Simplices used | Params | Test acc | Test AUC | 1/ε_B at ε_S = 0.3 | s / epoch |
|---|---|---|---|---|---|---|
| — | particles, no links | 43k | 0.920 | 0.9737 | 290 | 16–31 |
| 0.1 | + edges | 150k | 0.927 | 0.9779 | 408 | 72 |
| 0.1 | + edges, triangles | 258k | 0.927 | 0.9769 | 368 | 218 |
| **0.2** | **+ edges** | 150k | **0.931** | **0.9808** | **520** | 174 |
| 0.2 | + edges, triangles | 258k | 0.932 | 0.9801 | 539 | 805 |

![Ablation](report/figures/ablation.png)

1. **The pipeline learns.** The original pipeline fed random features to the simplicial network and stayed at AUC ≈ 0.5. With physics features, an SCCNN reaches a test AUC of 0.981 and a background rejection of 520 at 30% signal efficiency. For context, ParticleNet reports about 0.986 AUC and about 1600 rejection on the same dataset.
2. **The complex's structure alone carries signal.** An SCNN given *random* features still reaches 0.886 validation AUC, using only the shape of each jet's complex (20k-jet smoke runs).
3. **Edges help clearly.** Connecting particles through edges, instead of treating them as an unconnected set, raises rejection from 290 to 408 at r = 0.1 and to 520 at r = 0.2.
4. **A larger radius helps.** r = 0.2 beats r = 0.1 in both configurations that use edges.
5. **Triangles give no clear gain yet.** The AUC change is within ±0.001, which is inside single-seed noise, and triangles cost 3–5× more time per epoch. One likely reason is that most triangles involve very soft particles: 79% have a corner carrying less than 1% of the jet's pT. That motivated the persistence pruning below.

![Learning curves](report/figures/learning_curves.png)

*Validation AUC on the 20k-jet smoke runs. Logistic regression on 5 jet-level numbers: 0.925. DeepSets (particles without connections): 0.961. SCNN: 0.974. SCCNN: 0.978.*

### Work in progress: pileup and persistence pruning

**Dataset.** Pileup robustness is tested on the [ATLAS Top Tagging Open Data Set](https://opendata.cern.ch/record/80030), which uses full detector simulation with Run-2 pileup.
We use jets with pT between 1100 and 1350 GeV, where the classes are naturally balanced, at r = 0.1.
At this pT the jets are about twice as boosted as in the clean dataset, so r = 0.1 covers roughly the same physical structure as r = 0.2 does there.

**Preliminary result** (particles + edges, 5 epochs): test AUC 0.952 and rejection 395, against 0.981 and 520 on the clean dataset.
The ATLAS jets also have twice the pT of the clean ones, so pileup is not the only difference.

**Persistence-based pruning** (`--prune-delta`) aims to drop spurious soft triangles:
1. Particles enter a filtration hardest-first, at f = −ln(pT share of the jet).
2. The pipeline computes connected-component (H0) persistence over that filtration.
3. Edges and triangles are kept only among particles at least as hard as the softest *long-lived* component (persistence ≥ δ).
4. Soft particles stay in the complex as unconnected nodes.

On ATLAS this cuts the triangles per jet from about 1,780 to 770, 510 and 140 for δ = 0.5, 1 and 2.
The ablation over δ is running; see `scripts/run_atlas_ablation.sh`.

## Input features

All features are computed per jet from the constituents' four-momenta, and standardised using statistics from the training split only.
A jet keeps its 64 highest-pT constituents.

| Level | Features | Meaning |
|---|---|---|
| **Particles** (0-simplices), 7 | `log_pt`, `log_e` | log transverse momentum and energy |
| | `log_pt_rel`, `log_e_rel` | log share of the jet's pT and energy |
| | `deta`, `dphi`, `dr` | position relative to the jet axis (φ wrapped), and distance to the axis |
| **Pairs / edges** (1-simplices), 4 | `dr_ij` | angular distance between the two particles |
| | `log_kt` | log(min(pT_i, pT_j)·ΔR_ij): how hard the splitting is |
| | `z` | min(pT_i, pT_j)/(pT_i + pT_j): how evenly momentum is shared |
| | `log_m2` | log invariant mass² of the pair |
| **Triplets / triangles** (2-simplices), 4 | `log_m2` | log invariant mass² of the three particles |
| | `pt_frac` | the three particles' share of the jet's pT |
| | `area`, `perimeter` | triangle shape in the (Δη, Δφ) plane |
| **Jet** (global), 5 | `log_jet_pt`, `log_jet_e`, `jet_mass`, `n_constituents`, `girth` | whole-jet summary; girth is the pT-weighted mean distance of particles from the axis |

**Complex construction.** Two particles are joined by an edge when ΔR = √(Δη² + Δφ²) ≤ r, and three mutually joined particles form a triangle. This is the Vietoris–Rips complex, implemented in numpy and checked against gudhi in the tests.
The complex defines boundary maps B1 and B2, which satisfy B1·B2 = 0, and Hodge Laplacians L0 = B1B1ᵀ, L1 = B1ᵀB1 + B2B2ᵀ and L2 = B2ᵀB2.
The Laplacians are applied in factored form and rescaled to the range [−1, 1] using a Gershgorin bound.

![A top jet and a QCD jet as simplicial complexes](report/figures/jets_complex.png)

*A typical top jet (three-prong structure) and QCD jet as Rips complexes at r = 0.1. Marker size shows the particle's pT share.*

## Models

| Model | What it is |
|---|---|
| `logreg` | Logistic regression on the 5 jet features (sanity floor) |
| `deepsets` | Per-particle MLP plus pooling; no connectivity |
| `scnn` | Chebyshev filters on each Hodge Laplacian, separately per level ([Ebli et al. 2020](https://arxiv.org/abs/2010.03633)) |
| `sccnn` | Separate lower and upper Laplacian filters, plus messages *between* levels through B1 and B2 ([Yang & Isufi 2023](https://arxiv.org/abs/2301.11163)). Readout is mean + max per level, concatenated with the jet features, then an MLP. |

## Repository layout

```
simplicial_jets/        the pipeline (package)
  kinematics.py         per-particle and per-jet features
  complex.py            Rips complex, boundary maps, edge/triangle features, persistence pruning
  data.py               readers (parquet, ATLAS h5), dataset builder, batching, Hodge operators
  models.py             logreg, DeepSets, SCNN, SCCNN
  metrics.py            AUC, background rejection, accuracy
preprocess_simplicial.py  parquet jets -> data_*/<split>.npz
preprocess_atlas.py       ATLAS slice -> data_atlas/<split>.npz
fetch_atlas.py            download a pT-windowed ATLAS slice (streams and filters shards)
train_simplicial.py       train / validate / test any model (CLI or YAML config)
configs/sccnn.yaml        default SCCNN run
scripts/                  ablation drivers
tests/                    unit + integration tests (unittest)
report/                   LaTeX report and figure script
docs/SIMPLICIAL_PIPELINE.md   detailed guide for non-physicists
datasets.py, preprocess_dask.py   original download + h5 -> parquet conversion (still used)
scnn/, coordinates_extract.py, data_arrange.py   original GSoC pipeline (kept for reference, superseded)
```

## Quick start

```bash
pip install -r requirements.txt

# 1. Download the top-tagging dataset and convert it to parquet (original scripts)
python datasets.py

# 2. Build the simplicial datasets (r = 0.2)
python preprocess_simplicial.py --splits train val test --max-jets 100000 10000 30000 \
    --radius 0.2 --out data_full/r0.2

# 3. Pipeline check: must memorise 256 jets (~100% train accuracy)
python train_simplicial.py --data data_full/r0.2 --model sccnn --overfit 256 --epochs 40 --lr 1e-3

# 4. Train and test the best configuration found so far
python train_simplicial.py --config configs/sccnn.yaml --data data_full/r0.2 --ranks 0,1 --test --out runs/final

# Tests
python -m unittest tests.test_simplicial_pipeline
```

Optional pileup study:

```bash
python fetch_atlas.py --split test  --pt 1100 1350 --target 15000
python fetch_atlas.py --split train --pt 1100 1350 --target 56000
python preprocess_atlas.py --radius 0.1 --prune-delta 1.0 --out data_atlas/pt1100-1350_r0.1_d1.0
```

**Outputs.** Each run writes its config plus one line per epoch to `<tag>.jsonl`, the best checkpoint to `<tag>.pt`, and the best-epoch and test metrics to `<tag>_summary.json`.
The CPU is used by default, because the sparse operations needed are not supported on Apple's MPS backend.
Use `--workers 4` to build batches in parallel.

## Citation / references

- G. Kasieczka et al., *The Machine Learning Landscape of Top Taggers*, SciPost Phys. 7, 014 (2019).
- S. Ebli, M. Defferrard, G. Spreemann, *Simplicial Neural Networks*, NeurIPS TDA Workshop (2020), arXiv:2010.03633.
- M. Yang, E. Isufi, *Convolutional Learning on Simplicial Complexes*, arXiv:2301.11163 (2023).
- C. Bodnar et al., *Weisfeiler and Lehman Go Topological: Message Passing Simplicial Networks*, ICML (2021).
- H. Qu, L. Gouskos, *ParticleNet: Jet Tagging via Particle Clouds*, Phys. Rev. D 101, 056019 (2020).
- ATLAS Collaboration, *ATLAS Top Tagging Open Data Set with systematic uncertainties*, CERN Open Data record 80030 (2024).
