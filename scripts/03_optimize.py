"""
Run every optimizer for n_runs independent repeats and save the fronts.

All four algorithms get an identical evaluation budget, identical CV folds
and the same seed sequence, which is the only way the comparison holds up.

    python scripts/03_optimize.py
    python scripts/03_optimize.py --runs 5 --iters 30
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import algorithms, configs, evaluate, features, search  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbone", default=None)
    ap.add_argument("--runs", type=int, default=None)
    ap.add_argument("--iters", type=int, default=None)
    ap.add_argument("--pop", type=int, default=None)
    args = ap.parse_args()

    cfg = configs.load()
    configs.set_seed(cfg.seed)

    backbone = args.backbone or cfg.features.backbone
    n_runs = args.runs or cfg.search.n_runs
    n_iter = args.iters or cfg.search.n_iter
    n_pop = args.pop or cfg.search.n_pop

    fdir = Path(cfg.features.out_dir) / backbone
    X = np.load(fdir / "train_features.npy")
    y = np.load(fdir / "train_labels.npy")
    print(f"features {X.shape}, {len(np.unique(y))} classes, backbone {backbone}")
    print(f"{len(cfg.search.algorithms)} algorithms x {n_runs} runs "
          f"x {n_pop} pop x {n_iter} iters\n")

    run_dir = configs.new_run_dir(cfg, f"search_{backbone}")
    hv = {a: [] for a in cfg.search.algorithms}
    summary = []

    for algo in cfg.search.algorithms:
        fn = algorithms.REGISTRY[algo]
        t0 = time.time()

        for r in range(n_runs):
            seed = cfg.seed + r
            fit = search.Fitness(X, y, n_folds=cfg.search.cv_folds,
                                 subsample=cfg.search.eval_subsample, seed=seed)
            masks, objs, _ = fn(fit, n_pop=n_pop, n_iter=n_iter,
                                archive_cap=cfg.search.archive_cap, seed=seed)

            hv[algo].append(evaluate.hypervolume_2d(objs))
            if r == 0:
                np.save(run_dir / f"{algo}_masks.npy", masks)
                np.save(run_dir / f"{algo}_objectives.npy", objs)

        s = evaluate.summarise_front(objs, masks, X.shape[1])
        s.update(algorithm=algo, runs=n_runs, seconds=round(time.time() - t0, 1),
                 cache_hit_rate=round(fit.cache_hit_rate, 3))
        summary.append(s)
        print(f"{algo:>8}: hv {np.mean(hv[algo]):.4f} +/- {np.std(hv[algo], ddof=1) if n_runs > 1 else 0:.4f} "
              f"| knee {s['knee_features']} feats @ {s['knee_accuracy']:.4f} "
              f"| {s['seconds']}s | cache {s['cache_hit_rate']:.0%}")

    comparison = evaluate.compare_methods(hv, reference="mo_tso")
    with open(run_dir / "results.json", "w", encoding="utf-8") as f:
        json.dump({"summary": summary, "comparison": comparison,
                   "hypervolumes": {k: list(map(float, v)) for k, v in hv.items()}},
                  f, indent=2)

    print("\nWilcoxon signed-rank vs mo_tso:")
    for row in comparison:
        if "p_value" in row:
            print(f"  {row['method']:>8}: p = {row['p_value']:.4g} "
                  f"{'(significant)' if row['significant'] else ''}")
    print(f"\nwrote {run_dir / 'results.json'}")


if __name__ == "__main__":
    main()
