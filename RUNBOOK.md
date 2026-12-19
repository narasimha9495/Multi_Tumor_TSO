# Runbook

Every command, in order, from a clean machine to a running web application.
Windows PowerShell; on Linux or macOS swap `\` for `/` and `venv\Scripts\activate`
for `source venv/bin/activate`.

---

## 1. Environment

```powershell
cd multi-tumor-tso
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
pip install -r requirements-app.txt
```

Check it:

```powershell
python -m pytest tests\ -q
```

Expect `27 passed`. If a file was saved incorrectly, this fails here rather
than three hours into a run.

---

## 2. Features

Feature extraction needs a GPU and is the only stage that does. It was run on
Google Colab with `notebooks/colab_extract.py`, which streams the TCGA-UT
WebDataset shards straight into ResNet50 without writing images to disk, and
returns six `.npy` files (about 1.1 GB).

Place them at `features/resnet50/`:

```
train_features.npy   (190080, 2048) float16
train_labels.npy     (190080,)      int16
test_features.npy    (40860, 2048)
test_labels.npy      (40860,)
test_patients.npy    (40860,)       TCGA barcodes
train_label_names.npy                cancer type per tile
```

Confirm the pipeline can see them:

```powershell
python scripts\doctor.py
```

---

## 3. Search

The full protocol: four optimisers, 30 independent repeats each, 100
iterations of 30 candidates. About 2.7 hours on 8 cores.

```powershell
python scripts\03_optimize.py --backbone resnet50 --runs 30 --iters 100 --ga-mut 5
```

Leave the window alone until it finishes; typing into it kills the job.
Progress can be watched from a second window:

```powershell
(Get-ChildItem runs\search_resnet50\_runs_s_position_centroid_p30_i100_L3_m5 -Filter *.npz).Count
```

Every finished run is checkpointed, so an interruption costs the runs in
flight, not the hours already spent. Re-running the same command resumes.

---

## 4. Results

```powershell
python scripts\04_evaluate.py  --backbone resnet50 --ga-mut 5
python scripts\05_figures.py   --backbone resnet50
python scripts\06_front_stats.py --backbone resnet50 --ga-mut 5
```

- `04` trains the final classifier on the knee subset of the median-hypervolume
  run and reports tile- and patient-level metrics.
- `05` writes five 300 dpi figures to `runs\figures_resnet50\`.
- `06` aggregates every run into the paper's results table and runs the
  Wilcoxon tests.

---

## 5. Web application

Train and persist the model once (stage 04 trains and discards; this keeps it):

```powershell
python scripts\07_train_final.py --backbone resnet50 --ga-mut 5
```

Start the server:

```powershell
python -m uvicorn app.main:app --port 8000
```

Open <http://127.0.0.1:8000>.

**Browse** works immediately — it reads the stored features, so it needs no
GPU and no torch. **Diagnose** encodes uploaded images and needs torch:

```powershell
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
```

The Diagnose tab disables itself when torch is absent.

### Why uploads land in the right feature space

The app encodes images with `src.features._load_backbone` — the pipeline's own
loader, not a second copy. That matters: ResNet50's `IMAGENET1K_V2` weights
come with their own transforms (resize 232, centre crop 224), and the more
familiar `IMAGENET1K_V1` uses resize 256 with different pretrained weights
entirely. Encoding with the wrong one puts features in a different space and
every prediction becomes confident nonsense with nothing visibly wrong.

Features are also rounded through float16 before classification, because the
stored features are float16 and that is what the scaler was fitted on.

No stain normalisation is applied, because the extraction that produced the
stored features applied none either.

### Out-of-distribution guard

A softmax head always returns an answer, including for a photograph of a cat.
`07_train_final.py` records how far a genuine training tile sits from the
scaled feature mean; the app compares uploads against that range and shows a
warning instead of presenting a meaningless diagnosis as real.

---

## Reproducing a specific result

Every run is identified by a tag covering each parameter that changes an
outcome: `<transfer>_<estimator>_p<pop>_i<iters>_L<leader_scale>_m<ga_mut>`.
Checkpoints live in `runs\search_resnet50\_runs_<tag>\` and results in
`results__<tag>.json`, so arms never overwrite one another.

| Arm | Command |
|---|---|
| Headline | `--runs 30 --iters 100 --ga-mut 5` |
| Weak-GA baseline | `--runs 30 --iters 100` |
| Broken transfer (ablation) | `--runs 30 --iters 100 --transfer v_position` |
| V-shaped on step | `--runs 30 --iters 100 --transfer v_step` |
| Sharper leader encoding | `--runs 30 --iters 100 --ga-mut 5 --leader-scale 5` |

---

## Disclaimer

Research software. Not a diagnostic device, and not validated for clinical use.