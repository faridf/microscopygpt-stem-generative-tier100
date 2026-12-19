# MicroscopyGPT C2DB STEM: pure generative full-structure reconstruction ($100 tier)

This repository reproduces a **purely generative** reconstruction of the **full 2D crystal
structure** (lattice *a*, *b*, *c*, *α*, *β*, *γ*, elements and fractional coordinates, written as
POSCAR) from a simulated STEM image and the chemical formula, for the
[MicroscopyGPT C2DB STEM challenge](https://huggingface.co/datasets/knc6/microscopygpt-c2db-stem)
scored on the seven `c2db_stem` benchmarks of
[JARVIS-Leaderboard](https://github.com/atomgptlab/jarvis_leaderboard).

**Scope of the claim.** The held-out test lattice-*a* MAE is **0.0653 Å** (as stored in the
submission file; 0.0661 Å from the unrounded predictions). That is below the **$100 tier
threshold (< 0.1 Å)** and well below the current #1 entry `qwen3vl8b_wide_lora` (0.1784 Å).
This result does **not** reach the $500 tier (< 0.05 Å) or the $1,000 tier (< 0.01 Å), and no
such claim is made here.

**Eligibility.** Following Dr. Kamal Choudhary's clarification
([X post, Dec 19 2026](https://x.com/dr_k_choudhary/status/2134307251787804967)), the challenge is
for generative AI models that reconstruct the structure directly from the image (VLMs, LLMs,
diffusion / flow models); template retrieval and GBDT pipelines are not eligible. The model here,
**STEM-FlowMM**, is a vision-conditioned crystal **flow-matching** generative model with
**physics-based differentiable forward-STEM guidance**. It uses **no template / prototype
retrieval, no k-NN lookup into the training set and no GBDT / tree models**. Every candidate
structure is sampled by the neural network from noise, conditioned on the image and the formula;
the guidance step only refines those generated candidates by comparing a differentiable
forward-STEM simulation with the observed image.

## Results

| Benchmark (held-out test, N = 352) | #1 `qwen3vl8b_wide_lora` | 5-fold out-of-fold (N = 3,155) | **STEM-FlowMM 5-fold ensemble, held-out test** |
|---|---|---|---|
| Valid POSCAR | 99.4 % | 100.0 % | **100.0 %** (352/352) |
| Lattice *a* MAE | 0.1784 Å | 0.0656 Å (median 0.0050) | **0.0653 Å** in submission file (0.0661 Å raw, median 0.0050) |
| Lattice *b* MAE | 0.2017 Å | 0.0841 Å | **0.0627 Å** in submission file (0.0637 Å raw) |
| Lattice *c* MAE | 0.3030 Å | 0.2254 Å | **0.2124 Å** |
| *α* / *β* MAE | 0.0° / 0.0° | 0.0° / 0.0° | **0.0° / 0.0°** |
| *γ* MAE | 1.455° | 0.633° | **0.634°** |
| Official StructureMatcher match (ltol 0.3, stol 0.5, angle_tol 10°) | 93.8 % | 95.6 % | **94.6 %** (333/352) |
| Official LB_RMSD (mean over matched) | 0.0593 | 0.1065 (median 0.0591) | **0.0956** (median 0.0467) |

Additional held-out diagnostics: exact reduced formula 100 % (351/352 = 99.72 % if the
JARVIS reduced-formula *strings* are compared literally, which differ only in element order for
`ReCu2F6` vs `Cu2ReF6`); Z multiplicity (atom count) accuracy 98.30 %; standard match
(0.2/0.3/5°) 71.31 %; tight match (0.05/0.1/2°) 53.98 %.

The scalar values in the submission `.csv.zip` files are rounded to 2 decimals (as produced by
`src/make_jarvis_zips.py`), which is why the submission-file MAE differs slightly from the raw MAE,
and why the submission-file median *a* error is 0.00 Å (raw median 0.0050 Å).

All numbers above were recomputed from the files in this repository:
`results/heldout_submission_metrics.json` (from `submission/*.csv.zip`),
`results/heldout_raw_metrics.json` and `results/oof_5fold_metrics.json`.

## Method

1. **Encoder.** A dual-domain image encoder: the 256×256 STEM image, its 64×64 FFT spectrum and
   its Patterson map, with CoordConv channels, produce image tokens and a global image embedding.
   The reduced formula is embedded as a set of element tokens with physical element features.
2. **Generative model.** Riemannian flow matching on the torus T² (fractional *x*, *y*) × R
   (out-of-plane offset), plus a Euclidean flow on the lattice variables
   (log *a*, log *b*, log *c*, cos *γ*, sin *γ*), with per-species optimal-transport (Hungarian)
   coupling between noise and data atoms. *α* = *β* = 90°. A classifier head predicts the
   in-plane multiplicity Z ∈ {1, 2, 4}, which fixes how many copies of the formula units are in
   the cell (at most 12 atoms).
3. **Training.** Five folds of `train.parquet` (KFold, 5 splits, shuffle, seed 42; 2,524 train /
   631 validation per fold), 110 epochs each, AdamW, cosine schedule, EMA weights
   (axis-preserving flips only, so *a*/*b* are never swapped by augmentation).
   `src/run_5fold_pipeline.py`, model in `src/model_v2.py`.
4. **Sampling and physics guidance.** For each image the model draws candidate structures
   (20 per fold model for out-of-fold evaluation; 40 in total, 8 per model, for the 5-model
   held-out ensemble). Candidates are scored by a rotation-aware (0/45°) differentiable
   forward-STEM comparison with the observed image, the best ones are refined by gradient descent
   through the forward-STEM model with a multi-harmonic 2D autocorrelation lattice lock
   (`src/diff_stem_v3.py`), and the refined candidate with the best posterior is kept. The
   out-of-plane *c* is the median of the top same-Z generated candidates, with *z* fractional
   coordinates rescaled to keep the physical slab thickness.
5. **No test leakage.** All training uses only `train.parquet`. The held-out `test.parquet`
   (352 images) was evaluated once with the 5-fold ensemble.

## Repository layout

```
src/run_5fold_pipeline.py   training of the 5 folds, out-of-fold evaluation, 5-fold held-out ensemble
src/model_v2.py             STEM-FlowMM model (encoder, formula encoder, flow-matching decoder, Z head)
src/diff_stem_v3.py         differentiable forward-STEM simulation, scoring and physics guidance
src/make_jarvis_zips.py     writes the 7 official JARVIS-Leaderboard .csv.zip files + predicted_structures.jsonl
src/eval_metrics.py         7-benchmark evaluator for prediction JSON files (official StructureMatcher settings)
scripts/download_data.py    downloads train/test parquet from Hugging Face and checks SHA-256
scripts/prepare_data.py     builds the cached image arrays, metadata and 5-fold split from the parquet files
scripts/evaluate_submission.py  re-evaluates the packaged submission .csv.zip files
reproduce.sh                end-to-end reproduction script
checkpoints/fold{0..4}.pt   the five trained fold models (EMA weights, 110 epochs, ~15.2 M parameters each)
results/cv5/                published predictions (oof_fold*.json, oof_all5.json, test_ens5_preds.json) and training log
results/*_metrics.json      metrics recomputed for this release
submission/                 the 7 official .csv.zip files and predicted_structures.jsonl for the held-out test
data/ptable.json            element features used by the model
data/splits.json            5-fold assignment (regenerated identically by scripts/prepare_data.py)
```

The only code changes relative to the original run are path defaults: absolute local paths were
replaced by paths relative to the repository root (and a `--test-parquet` option in
`src/make_jarvis_zips.py`). The numerical code is unchanged.

Later experimental variants (v4) are **not** part of this result and are not included.

## Reproduction

### Setup

```bash
git clone https://github.com/faridf/microscopygpt-stem-generative-tier100.git
cd microscopygpt-stem-generative-tier100
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

The dataset is **not** committed (train.parquet is ~113 MB, above GitHub's 100 MB limit).
Download it from <https://huggingface.co/datasets/knc6/microscopygpt-c2db-stem> and prepare the
cached arrays:

```bash
python scripts/download_data.py    # data/train.parquet (3,155) and data/test.parquet (352), SHA-256 checked
python scripts/prepare_data.py     # writes train_imgs_p{1,2}.npz, test_imgs.npz, *_meta.json, splits.json
```

`scripts/prepare_data.py` was checked against the arrays used in the original run: the images are
identical, and the metadata agree to float32 rounding (~1e-6).

The five checkpoints are committed directly in `checkpoints/` (about 61 MB each, below the
100 MB GitHub limit), so no separate download is needed. SHA-256:

```
fold0.pt  665806dc49cecb666330e8c58c3315d9a0b5b59bac7e3194ea045656d50d8d46
fold1.pt  a21df25f44e51236c27842215d9bd84d14b8ef20c681fdb765e8f7856a9f9caa
fold2.pt  c7d345b0c3fa4e75e090a162c3d456c37201ad7dc43c5e144d9403f725f0122c
fold3.pt  d54ed3ffc827bca9ea5dee64f797e567b2cc7dd973903e39789301c14cef2e6e
fold4.pt  0e28209445c41820db236a1025cbb204a0e2ce5aa535b4381e046419bbb2a5d1
```

### Inference from the checkpoints

```bash
python src/run_5fold_pipeline.py --run-test --workers 6
```

Because the checkpoints already exist, nothing is retrained. The script evaluates each fold on its
held-out fold (out-of-fold predictions `runs/cv5/oof_fold*.json`, merged `oof_all5.json`) and then
runs the 5-model ensemble on the held-out test set (`runs/cv5/test_ens5_preds.json`).
Use `--folds` to restrict the out-of-fold part. Then package and evaluate:

```bash
python src/make_jarvis_zips.py --preds runs/cv5/test_ens5_preds.json --out-dir runs/submission
python scripts/evaluate_submission.py --submission-dir runs/submission   # metrics from the .csv.zip files
python src/eval_metrics.py --preds runs/cv5/test_ens5_preds.json --split test
python src/eval_metrics.py --preds runs/cv5/oof_all5.json --split train
```

Or run everything with `./reproduce.sh`.

To check the published files without rerunning inference:

```bash
python scripts/evaluate_submission.py --submission-dir submission
python src/eval_metrics.py --preds results/cv5/test_ens5_preds.json --split test
python src/eval_metrics.py --preds results/cv5/oof_all5.json --split train
```

### Training from scratch

```bash
TRAIN=1 ./reproduce.sh
# or manually, after moving the shipped checkpoints out of checkpoints/:
python src/run_5fold_pipeline.py --run-test --epochs 110 --workers 6
```

If a `checkpoints/fold{k}.pt` file is missing, that fold is trained (seed 100 + k) and saved.

### Hardware and runtime

The published run was trained and evaluated on a **Mac mini (Apple M4, 10-core CPU, 16 GB RAM)**
with **PyTorch 2.5.1 on the MPS backend** for model sampling; the physics-guidance refinement runs
on CPU in a process pool (`--workers 6`). From `results/cv5/pipeline.log`:

- training: ~22 min per fold (≈ 1 h 50 min for 5 folds)
- out-of-fold sampling + guidance: ~13–14 min per fold (≈ 1 h 10 min)
- held-out test, 5-model ensemble: ~28 min

So inference from the checkpoints takes roughly 1.5 h, and training from scratch roughly 3.5 h on
that machine. CUDA or CPU also work (`mps` is used only when available), but will differ in speed,
and bit-exact agreement across devices/backends is not guaranteed because sampling draws random
noise.

## Limitations

- Re-running inference reproduces the method, but individual samples depend on random sampling and
  on the hardware backend; small differences from the published numbers are possible on other
  machines. The published predictions are included so the reported metrics can be checked exactly.
- The result clears the $100 tier only. Lattice *c* and LB_RMSD are weaker than the #1 entry's
  LB_RMSD (0.0956 vs 0.0593).
