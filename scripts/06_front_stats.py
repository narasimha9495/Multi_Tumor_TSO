"""
Aggregate front statistics across every run, for the paper's results table.

Stage 03 prints the knee of run 0 alongside hypervolumes averaged over all
runs. Those are not comparable: one arbitrary seed against a 30-run mean.
This reads every checkpoint and reports each quantity the same way - mean
and standard deviation over runs - plus the paired win counts that make the
Wilcoxon p-value interpretable.

    python scripts/06_front_stats.py --backbone resnet50
    python scripts/06_front_stats.py --backbone resnet50 --transfer v_position
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import configs, evaluate  # noqa: E402


def load_runs(ckpt_dir, algo):
    """Every checkpoint for one algorithm, in run order."""
    out = []
    for p in sorted(ckpt_dir.glob(f"{algo}_*.npz")):
        with np.load(p) as d:
            out.append({"hv": float(d["hv"]), "masks": d["masks"],
                        "objs": d["objs"]})
    return out


def per_run_stats(runs, D):
    """One row of numbers per run, so every column can be averaged alike."""
    rows = []
    for r in runs:
        objs, masks = r["objs"], r["masks"]
        k = evaluate.knee_point(objs)
        rows.append({
            "hv": r["hv"],
            "knee_features": int(masks[k].sum()),
            "knee_accuracy": 1.0 - float(objs[k, 0]),
            "front_size": len(objs),
            "best_accuracy": 1.0 - float(objs[:, 0].min()),
            "fewest_features": int(round(float(objs[:, 1].min()) * D)),
        })
    return rows


def ms(rows, key):
    v = np.array([r[key] for r in rows], dtype=float)
    return v.mean(), (v.std(ddof=1) if len(v) > 1 else 0.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbone", default=None)
    ap.add_argument("--transfer", default="s_position")
    ap.add_argument("--estimator", default="centroid")
    ap.add_argument("--pop", type=int, default=None)
    ap.add_argument("--iters", type=int, default=None)
    ap.add_argument("--leader-scale", type=float, default=None,
                    help="omit for the original run, which had no L tag")
    ap.add_argument("--ga-mut", type=float, default=None)
    ap.add_argument("--reference", default="mo_tso")
    args = ap.parse_args()

    cfg = configs.load()
    backbone = args.backbone or cfg.features.backbone
    n_pop = args.pop or cfg.search.n_pop
    n_iter = args.iters or cfg.search.n_iter

    run_dir = Path(cfg.paths.runs_dir) / f"search_{backbone}"
    tag = f"{args.transfer}_{args.estimator}_p{n_pop}_i{n_iter}"
    if args.leader_scale is not None or args.ga_mut is not None:
        L = 3.0 if args.leader_scale is None else args.leader_scale
        g = 1.0 if args.ga_mut is None else args.ga_mut
        tag += f"_L{L:g}_m{g:g}"
    ckpt_dir = run_dir / f"_runs_{tag}"
    if not ckpt_dir.is_dir():
        avail = sorted(p.name for p in run_dir.glob("_runs_*"))
        raise SystemExit(
            f"\n  no checkpoint directory {ckpt_dir.name}\n"
            f"  available: {', '.join(avail) if avail else 'none'}\n")

    D = None
    fdir = Path(cfg.features.out_dir) / backbone
    if (fdir / "train_features.npy").exists():
        D = np.load(fdir / "train_features.npy", mmap_mode="r").shape[1]

    stats, hv_by = {}, {}
    for algo in cfg.search.algorithms:
        runs = load_runs(ckpt_dir, algo)
        if not runs:
            continue
        d = D or runs[0]["masks"].shape[1]
        rows = per_run_stats(runs, d)
        stats[algo] = rows
        hv_by[algo] = [r["hv"] for r in rows]

    if args.reference not in stats:
        raise SystemExit(f"\n  reference {args.reference} has no runs\n")

    print(f"\n{ckpt_dir.name}, {len(stats[args.reference])} runs per algorithm\n")
    head = (f"{'algorithm':>8} {'hypervolume':>18} {'knee feats':>14} "
            f"{'knee acc':>15} {'front':>7}")
    print(head)
    print("-" * len(head))
    for algo, rows in stats.items():
        hm, hs = ms(rows, "hv")
        km, ks = ms(rows, "knee_features")
        am, asd = ms(rows, "knee_accuracy")
        fm, _ = ms(rows, "front_size")
        print(f"{algo:>8} {hm:8.4f} +/- {hs:.4f} {km:8.1f} +/- {ks:4.1f} "
              f"{am:8.4f} +/- {asd:.4f} {fm:7.1f}")

    print(f"\n{'algorithm':>8} {'best acc (any point)':>22} "
          f"{'fewest feats (any point)':>26}")
    for algo, rows in stats.items():
        bm, bs = ms(rows, "best_accuracy")
        fm, fs = ms(rows, "fewest_features")
        print(f"{algo:>8} {bm:12.4f} +/- {bs:.4f} {fm:16.1f} +/- {fs:4.1f}")

    # The representative run for figures: the one whose hypervolume is the
    # median. Plotting run 0 shows whatever that seed happened to do.
    print(f"\nrepresentative run (median hypervolume), use this one in figures:")
    for algo, rows in stats.items():
        v = np.array([r["hv"] for r in rows])
        idx = int(np.argsort(v)[len(v) // 2])
        print(f"  {algo:>8}: run {idx:>3}  hv {v[idx]:.4f}  "
              f"knee {rows[idx]['knee_features']} feats @ "
              f"{rows[idx]['knee_accuracy']:.4f}")

    ref = np.asarray(hv_by[args.reference], dtype=float)
    print(f"\nWilcoxon signed-rank vs {args.reference}  "
          f"(floor at n={len(ref)} is {2 / 2 ** len(ref):.4e}):")
    comparison = []
    for algo, v in hv_by.items():
        if algo == args.reference:
            continue
        v = np.asarray(v, dtype=float)
        if len(v) != len(ref):
            print(f"  {algo:>8}: {len(v)} runs vs {len(ref)}, not paired")
            continue
        p = float(wilcoxon(ref, v).pvalue)
        wins = int((ref > v).sum())
        at_floor = abs(p - 2 / 2 ** len(ref)) < 1e-12
        print(f"  {algo:>8}: p = {p:.4e}  |  {args.reference} ahead in "
              f"{wins}/{len(ref)} paired runs"
              f"{'  (p is at the test floor)' if at_floor else ''}")
        comparison.append({"method": algo, "p_value": p, "wins": wins,
                           "n_runs": int(len(ref)),
                           "p_floor": 2 / 2 ** len(ref)})

    out = {
        "tag": tag, "reference": args.reference,
        "per_algorithm": {
            a: {k: {"mean": float(ms(r, k)[0]), "sd": float(ms(r, k)[1])}
                for k in ("hv", "knee_features", "knee_accuracy",
                          "front_size", "best_accuracy", "fewest_features")}
            for a, r in stats.items()},
        "comparison": comparison,
    }
    dest = run_dir / f"front_stats__{tag}.json"
    with open(dest, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"\nwrote {dest}")


if __name__ == "__main__":
    main()