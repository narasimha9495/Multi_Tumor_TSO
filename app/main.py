"""
Web application for the ResNet50-TSO multi-tumour classifier.

    python scripts/07_train_final.py --backbone resnet50 --ga-mut 5
    python -m uvicorn app.main:app --port 8000

Three things it does:

  Diagnose  Upload one or many tiles from the same case. Each tile is
            encoded, classified, and the probabilities are averaged into a
            single case-level diagnosis - the same aggregation rule the
            reported patient-level accuracy was computed with.

  Browse    Any patient from the held-out test split, scored against ground
            truth. Uses the stored features, so it shows exactly what the
            published numbers came from and needs no GPU or torch.

  Model     The model card: which run supplied the subset, how many
            features survived, what it scores, which cancer types it knows.

ON MATCHING THE EXTRACTION
Uploaded images must land in the same feature space as the training data or
every prediction is quietly meaningless. Two things guarantee that here:

  1. The encoder comes from src.features._load_backbone - the project's own
     loader, the same function the offline pipeline uses. ResNet50 with
     IMAGENET1K_V2 weights and that weight set's own transforms (resize 232,
     centre crop 224). Hard-coding a second copy of this is how a demo ends
     up on IMAGENET1K_V1 and silently returns nonsense.
  2. Features are rounded through float16 before classification, because
     the stored features are float16 and that is what the scaler was fitted
     on.

No stain normalisation is applied, because the extraction that produced the
stored features did not apply any either.
"""

import io
import sys
from pathlib import Path

import joblib
import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import HTMLResponse

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import configs, features  # noqa: E402

MAX_TILES = 64
MAX_BYTES = 12 * 1024 * 1024
BATCH = 16

app = FastAPI(title="Multi-Tumour Classification: ResNet50-TSO")
STATE = {}


# ----------------------------------------------------------------- loading

def store():
    """Load the model and the test split once, on first use."""
    if "bundle" in STATE:
        return STATE

    cfg = configs.load(str(ROOT / "config.yaml"))
    backbone = cfg.features.backbone
    mdir = ROOT / cfg.paths.runs_dir / f"model_{backbone}_mo_tso"
    path = mdir / "classifier.joblib"
    if not path.exists():
        raise HTTPException(503, f"no trained model at "
                                 f"{path.relative_to(ROOT).as_posix()}. Run: "
                                 f"python scripts/07_train_final.py "
                                 f"--backbone {backbone} --ga-mut 5")

    bundle = joblib.load(path)
    fdir = ROOT / cfg.features.out_dir / backbone
    pte = np.load(fdir / "test_patients.npy", allow_pickle=True).astype(str)

    STATE.update(
        bundle=bundle, backbone=backbone,
        Xte=np.load(fdir / "test_features.npy", mmap_mode="r"),
        yte=np.load(fdir / "test_labels.npy"),
        pte=pte, patients=np.unique(pte),
    )
    return STATE


def torch_ready():
    try:
        import torch  # noqa: F401
        import torchvision  # noqa: F401
        return True
    except Exception:
        return False


def encoder():
    """The project's own backbone loader. One definition, no drift."""
    if "encoder" in STATE:
        return STATE["encoder"]
    import torch
    net, tf = features._load_backbone(store()["backbone"], "cpu")
    STATE["encoder"] = (net, tf, torch)
    return STATE["encoder"]


# ----------------------------------------------------------------- helpers

def label_of(bundle, code):
    classes = list(bundle["classes"])
    try:
        return bundle["class_names"][classes.index(int(code))].replace("_", " ")
    except (ValueError, IndexError):
        return str(code)


def typicality(X):
    """Mean absolute z-score of the selected features.

    A real tile sits near the training mean, so this lands close to 0.8 (the
    expected value for standard-normal features). Something that is not
    histopathology at all lands far away, and the softmax head would
    otherwise report a confident diagnosis for it.
    """
    b = store()["bundle"]
    X = np.asarray(X, dtype=np.float32)
    return np.abs(b["scaler"].transform(X[:, b["mask"]])).mean(1)


def ood_flags(X):
    b = store()["bundle"]
    ref = b.get("ood")
    if not ref:
        return None
    t = typicality(X)
    limit = max(ref["p999"], ref["max"]) * 1.5
    return {"score": round(float(t.mean()), 3),
            "typical_range": round(ref["p999"], 3),
            "out_of_distribution": bool(t.mean() > limit)}


def probabilities(X):
    """Feature matrix -> class probabilities, through the fitted pipeline."""
    b = store()["bundle"]
    X = np.asarray(X, dtype=np.float32)
    if X.shape[1] != b["total_features"]:
        raise HTTPException(500, f"got {X.shape[1]} features, model expects "
                                 f"{b['total_features']}")
    return b["model"].predict_proba(b["scaler"].transform(X[:, b["mask"]]))


def ranked(proba_mean, k=5):
    b = store()["bundle"]
    order = np.argsort(-proba_mean)[:k]
    return [{"label": label_of(b, b["classes"][i]),
             "p": round(float(proba_mean[i]), 4)} for i in order]


def votes(proba, n):
    """How the individual tiles voted, most common first."""
    b = store()["bundle"]
    picked = b["classes"][np.argmax(proba, axis=1)]
    conf = proba.max(1)
    acc = {}
    for c, pr in zip(picked, conf):
        key = label_of(b, c)
        e = acc.setdefault(key, {"label": key, "tiles": 0, "mean_conf": 0.0})
        e["tiles"] += 1
        e["mean_conf"] += float(pr)
    for e in acc.values():
        e["mean_conf"] = round(e["mean_conf"] / e["tiles"], 3)
        e["share"] = round(e["tiles"] / n, 4)
    return sorted(acc.values(), key=lambda e: -e["tiles"])


# ------------------------------------------------------------------ routes

@app.get("/health")
def health():
    return {"ok": True, "model_loaded": "bundle" in STATE,
            "torch": torch_ready()}


@app.get("/api/info")
def info():
    s = store()
    b = s["bundle"]
    return {
        "backbone": b["backbone"],
        "algorithm": b["algorithm"].replace("_", "-").upper(),
        "run_index": b["run_index"],
        "tag": b["tag"],
        "n_features": b["n_features"],
        "total_features": b["total_features"],
        "reduction_pct": round(100 * (1 - b["n_features"] / b["total_features"]), 1),
        "class_names": [n.replace("_", " ") for n in b["class_names"]],
        "n_classes": len(b["class_names"]),
        "tile_accuracy": round(b["tile_accuracy"], 4),
        "patient_accuracy": round(b["patient_accuracy"], 4),
        "n_test_patients": int(len(s["patients"])),
        "n_test_tiles": int(len(s["yte"])),
        "upload_enabled": torch_ready(),
        "max_tiles": MAX_TILES,
    }


@app.get("/api/patients")
def patients(limit: int = 500):
    s = store()
    out = []
    for p in s["patients"][:limit]:
        idx = np.flatnonzero(s["pte"] == p)
        out.append({"id": p, "tiles": int(idx.size),
                    "truth": label_of(s["bundle"], s["yte"][idx[0]])})
    return {"patients": out, "total": int(len(s["patients"]))}


@app.get("/api/patient/{pid}")
def patient(pid: str):
    s = store()
    idx = np.flatnonzero(s["pte"] == pid)
    if idx.size == 0:
        raise HTTPException(404, f"{pid} is not in the test split")

    proba = probabilities(np.asarray(s["Xte"][idx]))
    mean = proba.mean(0)
    final = int(s["bundle"]["classes"][int(np.argmax(mean))])
    truth = int(s["yte"][idx[0]])
    return {
        "source": "stored features (held-out test split)",
        "case": pid,
        "n_tiles": int(idx.size),
        "prediction": label_of(s["bundle"], final),
        "truth": label_of(s["bundle"], truth),
        "correct": bool(final == truth),
        "confidence": round(float(mean.max()), 4),
        "top5": ranked(mean),
        "tile_votes": votes(proba, int(idx.size)),
    }


@app.post("/api/diagnose")
async def diagnose(files: list[UploadFile] = File(...)):
    """Encode uploaded tiles and aggregate them into one case diagnosis."""
    if not torch_ready():
        raise HTTPException(503,
            "torch is not installed, so images cannot be encoded. Either use "
            "Browse, or install it: pip install torch torchvision "
            "--index-url https://download.pytorch.org/whl/cpu")
    if not files:
        raise HTTPException(400, "no files received")
    if len(files) > MAX_TILES:
        raise HTTPException(400, f"{len(files)} tiles; the limit is {MAX_TILES}")

    from PIL import Image
    net, tf, torch = encoder()

    images, names = [], []
    for f in files:
        raw = await f.read()
        if len(raw) > MAX_BYTES:
            raise HTTPException(400, f"{f.filename} is over "
                                     f"{MAX_BYTES // 1024 // 1024} MB")
        try:
            images.append(Image.open(io.BytesIO(raw)).convert("RGB"))
        except Exception:
            raise HTTPException(400, f"{f.filename} is not a readable image")
        names.append(f.filename or f"tile_{len(names)}")

    feats = []
    with torch.no_grad():
        for i in range(0, len(images), BATCH):
            batch = torch.stack([tf(im) for im in images[i:i + BATCH]])
            feats.append(net(batch).cpu().numpy())
    # The stored features are float16; the scaler was fitted on those values,
    # so round through float16 before classifying.
    X = np.vstack(feats).astype(np.float16).astype(np.float32)

    ood = ood_flags(X)
    proba = probabilities(X)
    mean = proba.mean(0)
    b = store()["bundle"]
    final = int(b["classes"][int(np.argmax(mean))])

    per_tile = [{
        "name": n,
        "label": label_of(b, b["classes"][int(np.argmax(p))]),
        "p": round(float(p.max()), 4),
    } for n, p in zip(names, proba)]

    return {
        "source": "uploaded images",
        "n_tiles": len(images),
        "prediction": label_of(b, final),
        "confidence": round(float(mean.max()), 4),
        "top5": ranked(mean),
        "tile_votes": votes(proba, len(images)),
        "per_tile": per_tile,
        "ood": ood,
        # The out-of-distribution warning has its own banner; repeating it
        # here just makes the reader scan the same sentence twice.
        "note": ("one tile is a weak diagnosis; upload several tiles from the "
                 "same case for a case-level result"
                 if len(images) == 1 else
                 f"averaged over {len(images)} tiles from one case"),
    }


@app.get("/", response_class=HTMLResponse)
def index():
    page = Path(__file__).with_name("index.html")
    if not page.exists():
        raise HTTPException(500, "app/index.html is missing")
    return HTMLResponse(page.read_text(encoding="utf-8"))