"""
Train the final classifier once and SAVE it, so the demo app and any later
analysis load a model instead of retraining.

    python scripts/07_train_final.py --backbone resnet50 --ga-mut 5

Stage 04 trains, reports and discards. That is fine for a results table and
useless for a demo: every page load would retrain on 190,080 tiles. This
writes one bundle holding the feature mask, the fitted scaler, the fitted
network and the class names, which is everything needed to go from a tile's
features to a named cancer type.
"""

import argparse
import json
import sys
from pathlib import Path

import joblib
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import classify, configs, evaluate  # noqa: E402


def load_class_names(fdir, n_classes):
    """Real cancer-type names if the extractor saved them, else codes."""
    for name in ("train_label_names.npy", "label_names.npy",
                 "test_label_names.npy"):
        p = fdir / name
        if p.exists():
            names = sorted({str(x) for x in np.load(p, allow_pickle=True)})
            if len(names) == n_classes:
                return names
    return [f"class_{i}" for i in range(n_classes)]


def pick_run(ckpt_dir, algo, how):
    files = sorted(ckpt_dir.glob(f"{algo}_*.npz"))
    if not files:
        return None
    hv = []
    for p in files:
        with np.load(p) as d:
            hv.append(float(d["hv"]))
    hv = np.array(hv)
    if how == "median":
        idx = int(np.argsort(hv)[len(hv) // 2])
    elif how == "best":
        idx = int(np.argmax(hv))
    else:
        idx = int(how)
    with np.load(files[idx]) as d:
        return d["masks"], d["objs"], idx, float(hv[idx])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbone", default=None)
    ap.add_argument("--algorithm", default="mo_tso")
    ap.add_argument("--run", default="median")
    ap.add_argument("--transfer", default="s_position")
    ap.add_argument("--estimator", default="centroid")
    ap.add_argument("--leader-scale", type=float, default=None)
    ap.add_argument("--ga-mut", type=float, default=None)
    ap.add_argument("--pop", type=int, default=None)
    ap.add_argument("--iters", type=int, default=None)
    args = ap.parse_args()

    cfg = configs.load()
    configs.set_seed(cfg.seed)
    backbone = args.backbone or cfg.features.backbone
    n_pop = args.pop or cfg.search.n_pop
    n_iter = args.iters or cfg.search.n_iter

    fdir = Path(cfg.features.out_dir) / backbone
    Xtr, ytr = np.load(fdir / "train_features.npy"), np.load(fdir / "train_labels.npy")
    Xte, yte = np.load(fdir / "test_features.npy"), np.load(fdir / "test_labels.npy")
    pte = np.load(fdir / "test_patients.npy", allow_pickle=True)

    sdir = Path(cfg.paths.runs_dir) / f"search_{backbone}"
    tag = f"{args.transfer}_{args.estimator}_p{n_pop}_i{n_iter}"
    if args.leader_scale is not None or args.ga_mut is not None:
        L = 3.0 if args.leader_scale is None else args.leader_scale
        g = 1.0 if args.ga_mut is None else args.ga_mut
        tag += f"_L{L:g}_m{g:g}"

    ckpt_dir = sdir / f"_runs_{tag}"
    chosen = pick_run(ckpt_dir, args.algorithm, args.run) if ckpt_dir.is_dir() else None
    if chosen is None:
        avail = sorted(p.name for p in sdir.glob("_runs_*"))
        raise SystemExit(f"\n  no runs of {args.algorithm} in {ckpt_dir.name}\n"
                         f"  available: {', '.join(avail) if avail else 'none'}\n")
    masks, objs, run_idx, run_hv = chosen

    mask = masks[evaluate.knee_point(objs)]
    n_classes = int(len(np.unique(np.concatenate([ytr, yte]))))
    class_names = load_class_names(fdir, n_classes)

    print(f"{args.algorithm} run {run_idx}, hv {run_hv:.4f}")
    print(f"{int(mask.sum())}/{Xtr.shape[1]} features, {n_classes} classes")
    print("training on", f"{len(Xtr):,}", "tiles ...")

    clf = classify.TumorClassifier(
        mask, hidden=cfg.classify.hidden, dropout=cfg.classify.dropout,
        epochs=cfg.classify.epochs, lr=cfg.classify.lr, seed=cfg.seed).fit(Xtr, ytr)

    pred, _, _ = clf.predict(Xte)
    proba = clf.predict_proba(Xte)
    pats = np.unique(pte)
    s_proba = np.vstack([proba[pte == p].mean(0) for p in pats])
    s_pred = clf.classes_[np.argmax(s_proba, axis=1)]
    s_true = np.array([yte[pte == p][0] for p in pats])

    tile_acc = float((pred == yte).mean())
    pat_acc = float((s_pred == s_true).mean())
    print(f"sanity: tile acc {tile_acc:.4f}, patient acc {pat_acc:.4f}")

    # Out-of-distribution guard. A classifier with a softmax head always
    # returns a confident answer, including for a photograph of a cat. Record
    # how far a genuine training tile sits from the scaled feature mean, so
    # the app can decline anything that lands nowhere near that range.
    z = np.abs(clf.scaler.transform(Xtr[:, mask.astype(bool)])).mean(1)
    ood = {"p50": float(np.percentile(z, 50)),
           "p99": float(np.percentile(z, 99)),
           "p999": float(np.percentile(z, 99.9)),
           "max": float(z.max())}
    print(f"typicality on training tiles: median {ood['p50']:.3f}, "
          f"99.9th pct {ood['p999']:.3f}")

    out = Path(cfg.paths.runs_dir) / f"model_{backbone}_{args.algorithm}"
    out.mkdir(parents=True, exist_ok=True)
    joblib.dump({
        "ood": ood,
        "mask": mask.astype(bool),
        "scaler": clf.scaler,
        "model": clf.model,
        "classes": clf.classes_,
        "class_names": class_names,
        "backbone": backbone,
        "algorithm": args.algorithm,
        "run_index": run_idx,
        "tag": tag,
        "n_features": int(mask.sum()),
        "total_features": int(Xtr.shape[1]),
        "tile_accuracy": tile_acc,
        "patient_accuracy": pat_acc,
    }, out / "classifier.joblib", compress=3)

    with open(out / "model_card.json", "w", encoding="utf-8") as f:
        json.dump({"backbone": backbone, "algorithm": args.algorithm,
                   "run_index": run_idx, "tag": tag,
                   "n_features": int(mask.sum()),
                   "total_features": int(Xtr.shape[1]),
                   "n_classes": n_classes, "class_names": class_names,
                   "tile_accuracy": tile_acc,
                   "patient_accuracy": pat_acc, "ood": ood}, f, indent=2)

    size = (out / "classifier.joblib").stat().st_size / 1e6
    print(f"\nwrote {out / 'classifier.joblib'} ({size:.1f} MB)")
    print(f"wrote {out / 'model_card.json'}")


if __name__ == "__main__":
    main()