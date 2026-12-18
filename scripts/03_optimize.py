"""
Run every optimizer for n_runs independent repeats and save the fronts.

All four algorithms get an identical evaluation budget, identical CV folds
and the same seed sequence, which is the only way the comparison holds up.

    python scripts/03_optimize.py
    python scripts/03_optimize.py --runs 5 --iters 30
"""

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import partial
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import algorithms, configs, evaluate, features, search  # noqa: E402


def subsample(X, y, n, seed):
    """
    Draw this run's evaluation sample in the PARENT.

    Passing the full feature matrix to each worker pickles ~780 MB per
    task; across 30 runs that is tens of gigabytes of copying and the
    machine thrashes. The fitness function only ever looks at a few
    thousand rows, so send those instead - about 12 MB.
    """
    if not n or len(X) <= n:
        return X, y
    idx = np.random.default_rng(seed).choice(len(X), n, replace=False)
    return X[idx], y[idx]


def one_run(task, algo, cfg, n_pop, n_iter, estimator, transfer="s_position",
            leader_scale=3.0, ga_mut=1.0):
    """One independent repeat. Module level so ProcessPoolExecutor can pickle it."""
    # Windows spawns workers, so each one re-imports src.search with the
    # module default. The mode has to be set inside the worker or the
    # --transfer flag silently does nothing.
    search.TRANSFER = transfer
    search.LEADER_SCALE = leader_scale
    algorithms.GA_MUT_SCALE = ga_mut

    seed, Xs, ys = task
    fit = search.Fitness(Xs, ys, n_folds=cfg.search.cv_folds,
                         subsample=None, seed=seed, estimator=estimator)
    masks, objs, history = algorithms.REGISTRY[algo](
        fit, n_pop=n_pop, n_iter=n_iter,
        archive_cap=cfg.search.archive_cap, seed=seed)

    # Collapse each iteration's archive to one number so the convergence
    # curve comes out of the same job. Keeping whole archives would be
    # ~160 KB a run for a figure that only needs the trace.
    curve = np.array([evaluate.hypervolume_2d(f) for f in history],
                     dtype=np.float32)
    return (evaluate.hypervolume_2d(objs), masks, objs,
            fit.cache_hit_rate, curve)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbone", default=None)
    ap.add_argument("--runs", type=int, default=None)
    ap.add_argument("--iters", type=int, default=None)
    ap.add_argument("--pop", type=int, default=None)
    ap.add_argument("--estimator", default="centroid", choices=["centroid", "knn"],
                    help="fitness proxy for the search; the real head is stage 04")
    ap.add_argument("--transfer", default="s_position",
                    choices=["s_position", "v_step", "v_position"],
                    help="continuous -> binary mapping; v_position is the "
                         "broken arm, kept for the ablation")
    ap.add_argument("--leader-scale", type=float, default=3.0,
                    help="magnitude a leader's mask is written at. Larger = a "
                         "sharper copy, so leader-following methods can reach "
                         "sparser subsets")
    ap.add_argument("--ga-mut", type=float, default=1.0,
                    help="GA mutation rate as a multiple of 1/D")
    ap.add_argument("--jobs", type=int, default=0,
                    help="parallel runs; 0 = all cores but one")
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

    # On Windows every worker re-imports numpy/scipy/sklearn from scratch
    # and each one's DLLs count against the system commit limit, so a large
    # pool dies with "the paging file is too small" long before it runs out
    # of RAM. Eight is plenty: the work is CPU-bound and already fast.
    cores = os.cpu_count() or 2
    jobs = args.jobs or min(8, max(1, cores - 1))
    jobs = min(jobs, n_runs)          # more workers than runs buys nothing

    # Without this each worker's BLAS starts one thread per core, so 8
    # workers on a 32-core box ask for 256 threads and spend their time
    # context-switching. One thread each, parallelism comes from the pool.
    for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        os.environ[var] = "1"
    sub = cfg.search.eval_subsample

    # Each run gets its own sample, drawn here, so every algorithm sees an
    # identical sample for the same run index and the comparison is fair.
    tasks = [(cfg.seed + r, *subsample(X, y, sub, cfg.seed + r))
             for r in range(n_runs)]
    mb = tasks[0][1].nbytes / 1e6
    print(f"estimator={args.estimator}, transfer={args.transfer}, "
          f"leader_scale={args.leader_scale:g}, ga_mut={args.ga_mut:g}x, "
          f"{jobs} of {cores} core(s), "
          f"{tasks[0][1].shape[0]} rows/run ({mb:.0f} MB per task)\n")

    # The checkpoint directory is keyed by everything that changes a result.
    # run_dir is a stable path, so a bare "_runs" would let a new run silently
    # resume from checkpoints produced under a different transfer function or
    # a different budget - mixing arms and reporting the blend as one result.
    tag = (f"{args.transfer}_{args.estimator}_p{n_pop}_i{n_iter}"
           f"_L{args.leader_scale:g}_m{args.ga_mut:g}")
    ckpt_dir = run_dir / f"_runs_{tag}"
    ckpt_dir.mkdir(exist_ok=True)
    print(f"checkpoints -> {ckpt_dir.name}\n")

    for algo in cfg.search.algorithms:
        t0 = time.time()
        work = partial(one_run, algo=algo, cfg=cfg, n_pop=n_pop,
                       n_iter=n_iter, estimator=args.estimator,
                       transfer=args.transfer,
                       leader_scale=args.leader_scale, ga_mut=args.ga_mut)

        # Resume: a finished run is on disk, so a crash costs the runs in
        # flight, not the hours already spent.
        todo = [(r, t) for r, t in enumerate(tasks)
                if not (ckpt_dir / f"{algo}_{r:03d}.npz").exists()]
        done_already = n_runs - len(todo)
        if done_already:
            print(f"{algo:>8}: {done_already} run(s) already on disk, resuming")

        def save(r, res):
            np.savez_compressed(ckpt_dir / f"{algo}_{r:03d}.npz",
                                hv=res[0], masks=res[1], objs=res[2],
                                cache=res[3], curve=res[4])

        if jobs > 1 and len(todo) > 1:
            with ProcessPoolExecutor(max_workers=jobs) as ex:
                futures = {ex.submit(work, t): r for r, t in todo}
                for i, fut in enumerate(as_completed(futures), 1):
                    save(futures[fut], fut.result())
                    if i % 5 == 0 or i == len(todo):
                        print(f"{algo:>8}: {i}/{len(todo)} runs "
                              f"({time.time()-t0:.0f}s)")
        else:
            for i, (r, t) in enumerate(todo, 1):
                save(r, work(t))
                print(f"{algo:>8}: {i}/{len(todo)} runs ({time.time()-t0:.0f}s)")

        loaded = [np.load(ckpt_dir / f"{algo}_{r:03d}.npz") for r in range(n_runs)]
        hv[algo] = [float(d["hv"]) for d in loaded]
        masks, objs, cache = loaded[0]["masks"], loaded[0]["objs"], float(loaded[0]["cache"])
        np.save(run_dir / f"{algo}_masks.npy", masks)
        np.save(run_dir / f"{algo}_objectives.npy", objs)
        curves = [d["curve"] for d in loaded if "curve" in d]
        if curves:
            np.save(run_dir / f"{algo}_curves.npy", np.vstack(curves))
        # a copy under the arm tag, so an ablation run cannot overwrite the
        # headline run's fronts
        np.save(run_dir / f"{algo}_objectives__{tag}.npy", objs)

        s = evaluate.summarise_front(objs, masks, X.shape[1])
        s.update(algorithm=algo, runs=n_runs, seconds=round(time.time() - t0, 1),
                 cache_hit_rate=round(cache, 3), estimator=args.estimator,
                 transfer=args.transfer, leader_scale=args.leader_scale,
                 ga_mut=args.ga_mut)
        summary.append(s)
        print(f"{algo:>8}: hv {np.mean(hv[algo]):.4f} +/- {np.std(hv[algo], ddof=1) if n_runs > 1 else 0:.4f} "
              f"| knee {s['knee_features']} feats @ {s['knee_accuracy']:.4f} "
              f"| {s['seconds']}s | cache {s['cache_hit_rate']:.0%}")

    comparison = evaluate.compare_methods(hv, reference="mo_tso")
    payload = {"transfer": args.transfer, "estimator": args.estimator,
               "leader_scale": args.leader_scale, "ga_mut": args.ga_mut,
               "n_pop": n_pop, "n_iter": n_iter, "runs": n_runs,
               "summary": summary, "comparison": comparison,
               "hypervolumes": {k: list(map(float, v)) for k, v in hv.items()}}
    for fname in ("results.json", f"results__{tag}.json"):
        with open(run_dir / fname, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)

    print("\nWilcoxon signed-rank vs mo_tso:")
    for row in comparison:
        if "p_value" in row:
            print(f"  {row['method']:>8}: p = {row['p_value']:.4g} "
                  f"{'(significant)' if row['significant'] else ''}")
    print(f"\nwrote {run_dir / 'results.json'}")


if __name__ == "__main__":
    main()