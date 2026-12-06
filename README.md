# Multi-Tumor Classification (ResNet50 / foundation model + multi-objective TSO)

Classifies histopathology tiles into multiple tumour types. A binary
multi-objective Tuna Swarm Optimization search reduces the deep feature
vector to its informative subset, producing a Pareto front of
accuracy-versus-compactness trade-offs rather than one arbitrary subset.

## Why it is laid out this way

Feature extraction is the only stage that needs a GPU. It writes `.npy`
files and never runs again. Every stage after that reads those arrays, so
the whole team can run optimization experiments on their own laptops in
seconds instead of reprocessing images for hours.

```
tiles -> [GPU, once] features/*.npy -> [laptop] search -> classify -> report
```

## Setup (Windows PowerShell)

```powershell
cd D:\projects\multi-tumor-tso

python -m venv venv
.\venv\Scripts\Activate.ps1
# if activation is blocked:
# Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass

pip install -r requirements.txt

# CPU only (laptops running the search):
pip install torch torchvision

# with an NVIDIA GPU (the extraction machine):
# pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121

git init
git config user.email "budhilreddy024@gmail.com"
```

## Run it end to end, today, with no data

```powershell
python scripts/00_dummy_data.py
python scripts/01_manifest.py
python scripts/02_extract.py --backbone dummy
python scripts/03_optimize.py --backbone dummy --runs 3 --iters 20 --pop 10
python scripts/04_evaluate.py --backbone dummy
```

That exercises every stage. Once real tiles are in `data/tiles/`, drop
`--backbone dummy` and the same commands run the real thing.

## Tile layout the manifest expects

```
data/tiles/<class_name>/<patient_barcode>_tile_<n>.png
```

TCGA barcodes are parsed down to the patient (`TCGA-BH-A0B3`), which is
what the split is keyed on.

## The one rule nobody may break

The dataset is split **by patient**, never by tile. Tiles from one slide
look nearly identical, so a patient appearing in both train and test turns
a meaningless model into a 99% result. `data.assert_patient_disjoint()`
runs after every split and raises rather than warns. Do not remove it.

## Swapping the backbone

`src/features.py` holds the registry:

| name | source | dim | notes |
|---|---|---|---|
| `resnet50` | torchvision | 2048 | ImageNet, the baseline arm |
| `uni2` | MahmoodLab/UNI2-h | 1536 | gated on HuggingFace |
| `virchow2` | paige-ai/Virchow2 | 2560 | gated on HuggingFace |
| `dummy` | none | 256 | synthetic, for pipeline tests |

UNI2 and Virchow2 need access approval on HuggingFace, which takes days.
Request it before you need it. Keep `resnet50` as a live arm either way:
the comparison between it and a pathology foundation model is a result,
not a footnote.

## Tests

```powershell
python -m pytest tests/ -v
```

The split tests and the front-validity tests are the ones that protect
against silent, unrecoverable errors. Run them before every commit.

## Team split

| Track | Owns |
|---|---|
| Data | `src/data.py`, `src/stain.py`, scripts 00 and 01 |
| Features | `src/features.py`, script 02, the Kaggle extraction run |
| Search | `src/search.py`, `src/algorithms.py`, script 03 |
| Results | `src/classify.py`, `src/evaluate.py`, script 04, figures |

Tracks 3 and 4 only need the `.npy` files, so they can start the moment
track 2 produces one set of features.
