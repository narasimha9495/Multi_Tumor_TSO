"""
Train the final classifier on a knee-point feature subset and report
tile-level and patient-level results on the held-out test split.

    python scripts/04_evaluate.py --backbone resnet50
    python scripts/04_evaluate.py --backbone resnet50 --run 0
    python scripts/04_evaluate.py --backbone resnet50 --ga-mut 5

Which run supplies the subset matters. Stage 03 writes the fronts of run 0
to {algo}_masks.npy, but run 0 is an arbitrary seed, and quoting its knee
beside hypervolumes averaged over 30 runs mixes a single sample with a mean.
The default here is the run whose hypervolume is the MEDIAN - a defensible,
stated choice. Use --run 0 to reproduce the old behaviour.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import classify, configs, evaluate  # noqa: E402


def pick_run(ckpt_dir, algo, how):
    """Return (masks, objs, run_index, hv) for the chosen run."""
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
        if not 0 <= idx < len(files):
            raise SystemExit(f"\n  --run {idx} out of range: {len(files)} runs\n")

    with np.load(files[idx]) as d:
        return d["masks"], d["objs"], idx, float(hv[idx])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbone", default=None)
    ap.add_argument("--algorithm", default="mo_tso")
    ap.add_argument("--run", default="median",
                    help="median (default), best, or a run index")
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
        # Fall back to the stitched run-0 files stage 03 also writes.
        mfile = sdir / f"{args.algorithm}_masks.npy"
        if not mfile.exists():
            avail = sorted(p.name for p in sdir.glob("_runs_*"))
            raise SystemExit(
                f"\n  no runs of {args.algorithm} found.\n"
                f"  looked in: {ckpt_dir.name}\n"
                f"  available: {', '.join(avail) if avail else 'none'}\n"
                f"  Let stage 03 finish, or pass the flags matching the run "
                f"you want.\n")
        masks = np.load(mfile)
        objs = np.load(sdir / f"{args.algorithm}_objectives.npy")
        run_idx, run_hv = 0, float("nan")
        print(f"no checkpoint dir {ckpt_dir.name}; using stitched run 0\n")
    else:
        masks, objs, run_idx, run_hv = chosen

    k = evaluate.knee_point(objs)
    mask = masks[k]
    print(f"{args.algorithm}, run {run_idx} ({args.run}), hypervolume {run_hv:.4f}")
    print(f"knee point: {int(mask.sum())}/{Xtr.shape[1]} features "
          f"({100 * (1 - mask.mean()):.1f}% reduction)\n")

    clf = classify.TumorClassifier(
        mask, hidden=cfg.classify.hidden, dropout=cfg.classify.dropout,
        epochs=cfg.classify.epochs, lr=cfg.classify.lr, seed=cfg.seed).fit(Xtr, ytr)

    pred, conf, uncertain = clf.predict(Xte, threshold=cfg.classify.conf_threshold)
    proba = clf.predict_proba(Xte)
    tile = evaluate.classification_metrics(yte, pred)
    tile["top5_accuracy"] = evaluate.top_k_accuracy(yte, proba, clf.classes_, k=5)

    # One mean probability vector per patient, then argmax - a pathologist
    # diagnoses a person, not a square of tissue.
    pats = np.unique(pte)
    s_proba = np.vstack([proba[pte == p].mean(0) for p in pats])
    s_pred = clf.classes_[np.argmax(s_proba, axis=1)]
    s_true = np.array([yte[pte == p][0] for p in pats])
    slide = evaluate.classification_metrics(s_true, s_pred)
    slide["top5_accuracy"] = evaluate.top_k_accuracy(s_true, s_proba, clf.classes_, k=5)

    def line(name, m, extra=""):
        print(f"{name:<13} acc {m['accuracy']:.4f} | balanced acc "
              f"{m['balanced_accuracy']:.4f} | macro F1 {m['macro_f1']:.4f} "
              f"| top-5 {m['top5_accuracy']:.4f}{extra}")

    line("tile level :", tile, f" | kappa {tile['cohen_kappa']:.4f}")
    line("patient lvl:", slide, f" | {len(pats)} patients")
    print(f"\nflagged uncertain: {uncertain.sum()}/{len(pred)} tiles "
          f"({uncertain.mean():.1%}, threshold {cfg.classify.conf_threshold})")
    if uncertain.mean() > 0.5:
        print("  that threshold rejects most tiles - set it from the "
              "validation score distribution, or gate at patient level")

    out = Path(cfg.paths.runs_dir) / f"eval_{backbone}_{args.algorithm}"
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "metrics.json", "w", encoding="utf-8") as f:
        json.dump({"algorithm": args.algorithm, "tag": tag,
                   "run_index": run_idx, "run_selection": args.run,
                   "run_hypervolume": run_hv,
                   "n_features": int(mask.sum()),
                   "total_features": int(Xtr.shape[1]),
                   "tile": tile, "slide": slide,
                   "n_patients": int(len(pats)),
                   "uncertain_rate": float(uncertain.mean())}, f, indent=2)
    print(f"\nwrote {out / 'metrics.json'}")


if __name__ == "__main__":
    main()