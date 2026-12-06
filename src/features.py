"""
Backbone registry and feature extraction.

Extraction is the only GPU stage. Its whole purpose is to run ONCE and
write .npy files; everything downstream reads those arrays and runs on a
laptop. Adding a new backbone means adding one entry to BACKBONES.
"""

from pathlib import Path

import numpy as np
from tqdm import tqdm

# name -> (hf_or_tv_id, feature_dim, needs_auth)
BACKBONES = {
    "resnet50":  ("torchvision/resnet50",     2048, False),
    "uni2":      ("MahmoodLab/UNI2-h",        1536, True),
    "virchow2":  ("paige-ai/Virchow2",        2560, True),
    "dummy":     ("none",                      256, False),
}


def feature_dim(name):
    if name not in BACKBONES:
        raise KeyError(f"Unknown backbone {name!r}. Known: {list(BACKBONES)}")
    return BACKBONES[name][1]


def _load_backbone(name, device):
    import torch
    import torchvision

    if name == "resnet50":
        m = torchvision.models.resnet50(
            weights=torchvision.models.ResNet50_Weights.IMAGENET1K_V2)
        m.fc = torch.nn.Identity()
        tf = torchvision.models.ResNet50_Weights.IMAGENET1K_V2.transforms()
        return m.eval().to(device), tf

    # UNI2 / Virchow2 are gated on HuggingFace - request access early,
    # approval takes days and it will block this stage.
    import timm
    from huggingface_hub import login  # noqa: F401  (login() if not cached)

    repo = BACKBONES[name][0]
    m = timm.create_model(f"hf-hub:{repo}", pretrained=True, num_classes=0)
    cfg = timm.data.resolve_data_config({}, model=m)
    tf = timm.data.create_transform(**cfg, is_training=False)
    return m.eval().to(device), tf


def extract(manifest, backbone="resnet50", out_dir="features",
            batch_size=64, stain_norm=True, device=None, seed=42):
    """
    Run the backbone over every tile in the manifest and save one .npy
    per split. Returns {split: (features, labels, patients)}.

    backbone="dummy" produces deterministic random vectors with a real
    class signal, so the rest of the pipeline can be tested before any
    slide is downloaded and before torch is installed.
    """
    out_dir = Path(out_dir) / backbone
    out_dir.mkdir(parents=True, exist_ok=True)
    dim = feature_dim(backbone)
    results = {}

    if backbone != "dummy":
        import torch
        device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        model, tf = _load_backbone(backbone, device)

    for split in ["train", "val", "test"]:
        sub = manifest[manifest.split == split].reset_index(drop=True)
        if len(sub) == 0:
            continue

        fpath = out_dir / f"{split}_features.npy"
        if fpath.exists():
            X = np.load(fpath)
            y = np.load(out_dir / f"{split}_labels.npy")
            p = np.load(out_dir / f"{split}_patients.npy", allow_pickle=True)
            results[split] = (X, y, p)
            print(f"  {split}: loaded cached {X.shape}")
            continue

        if backbone == "dummy":
            X = _dummy_features(sub, dim, seed)
        else:
            X = _real_features(sub, model, tf, device, batch_size, stain_norm)

        y = sub["label_id"].to_numpy()
        p = sub["patient"].to_numpy()

        np.save(fpath, X)
        np.save(out_dir / f"{split}_labels.npy", y)
        np.save(out_dir / f"{split}_patients.npy", p)
        results[split] = (X, y, p)
        print(f"  {split}: extracted {X.shape} -> {fpath}")

    return results


def _dummy_features(sub, dim, seed):
    """Random features with a genuine class signal in the first 40 dims."""
    rng = np.random.default_rng(seed + len(sub))
    y = sub["label_id"].to_numpy()
    X = rng.normal(0, 1, (len(sub), dim)).astype(np.float32)
    for c in np.unique(y):
        X[y == c, :40] += rng.normal(c * 1.5, 0.3, 40)
    return X


def _real_features(sub, model, tf, device, batch_size, stain_norm):
    import torch
    from PIL import Image
    from .stain import normalise

    feats = []
    for i in tqdm(range(0, len(sub), batch_size), desc="  extracting"):
        chunk = sub.iloc[i:i + batch_size]
        batch = []
        for path in chunk["path"]:
            img = Image.open(path).convert("RGB")
            if stain_norm:
                img = Image.fromarray(normalise(np.array(img)))
            batch.append(tf(img))

        with torch.no_grad():
            out = model(torch.stack(batch).to(device))
        feats.append(out.cpu().numpy())

    return np.vstack(feats).astype(np.float32)
