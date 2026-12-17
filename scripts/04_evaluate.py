"""
Train the final classifier on the knee-point feature subset and report
tile-level and slide-level results on the held-out test split.

    python scripts/04_evaluate.py
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import classify, configs, evaluate  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbone", default=None)
    ap.add_argument("--algorithm", default="mo_tso")
    args = ap.parse_args()

    cfg = configs.load()
    configs.set_seed(cfg.seed)
    backbone = args.backbone or cfg.features.backbone

    fdir = Path(cfg.features.out_dir) / backbone
    Xtr, ytr = np.load(fdir / "train_features.npy"), np.load(fdir / "train_labels.npy")
    Xte, yte = np.load(fdir / "test_features.npy"), np.load(fdir / "test_labels.npy")
    pte = np.load(fdir / "test_patients.npy", allow_pickle=True)

    sdir = Path(cfg.paths.runs_dir) / f"search_{backbone}"
    mfile = sdir / f"{args.algorithm}_masks.npy"
    if not mfile.exists():
        ck = sdir / "_runs"
        done = len(list(ck.glob(f"{args.algorithm}_*.npz"))) if ck.exists() else 0
        total = len(list(ck.glob("*.npz"))) if ck.exists() else 0
        raise SystemExit(
            f"\n  {mfile} does not exist yet.\n"
            f"  Stage 03 writes it only after ALL runs of {args.algorithm} finish.\n"
            f"  Checkpointed so far: {done} run(s) of {args.algorithm}, "
            f"{total} overall.\n"
            f"  Let stage 03 finish, then run this again.\n")

    masks = np.load(mfile)
    objs = np.load(sdir / f"{args.algorithm}_objectives.npy")

    k = evaluate.knee_point(objs)
    mask = masks[k]
    print(f"{args.algorithm} knee point: {int(mask.sum())}/{Xtr.shape[1]} features "
          f"({100 * (1 - mask.mean()):.1f}% reduction)\n")

    clf = classify.TumorClassifier(
        mask, hidden=cfg.classify.hidden, dropout=cfg.classify.dropout,
        epochs=cfg.classify.epochs, lr=cfg.classify.lr, seed=cfg.seed).fit(Xtr, ytr)

    pred, conf, uncertain = clf.predict(Xte, threshold=cfg.classify.conf_threshold)
    tile = evaluate.classification_metrics(yte, pred)

    proba = clf.predict_proba(Xte)
    s_pat, s_pred, s_conf = evaluate.aggregate_to_slide(proba, pte)
    s_true = np.array([yte[pte == p][0] for p in s_pat])
    slide = evaluate.classification_metrics(s_true, s_pred)

    print(f"tile level : balanced acc {tile['balanced_accuracy']:.4f} "
          f"| macro F1 {tile['macro_f1']:.4f} | kappa {tile['cohen_kappa']:.4f}")
    print(f"slide level: balanced acc {slide['balanced_accuracy']:.4f} "
          f"| macro F1 {slide['macro_f1']:.4f} | {len(s_pat)} patients")
    print(f"flagged uncertain: {uncertain.sum()}/{len(pred)} tiles "
          f"(threshold {cfg.classify.conf_threshold})")

    out = Path(cfg.paths.runs_dir) / f"eval_{backbone}_{args.algorithm}"
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "metrics.json", "w", encoding="utf-8") as f:
        json.dump({"n_features": int(mask.sum()), "total_features": int(Xtr.shape[1]),
                   "tile": tile, "slide": slide,
                   "uncertain_rate": float(uncertain.mean())}, f, indent=2)
    print(f"\nwrote {out / 'metrics.json'}")


if __name__ == "__main__":
    main()