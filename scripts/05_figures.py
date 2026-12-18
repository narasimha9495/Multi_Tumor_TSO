"""
Build the paper figures from whatever stages 03 and 04 have produced.

    python scripts/05_figures.py --backbone resnet50

Writes 300 dpi PNGs to runs/figures_<backbone>/:
    pareto_fronts.png     accuracy against subset size, all algorithms
    hypervolume.png       the 30-run distribution per algorithm
    convergence.png       hypervolume per iteration, mean and IQR
    confusion_matrix.png  31x31, needs stage 04
    per_class_f1.png      which cancers are hard, needs stage 04

Figures are static, so there is no hover layer and one colour mode is
enough. Every series carries a distinct marker and a direct label as well
as its colour, so identity never rests on colour alone.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib                                   # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt                     # noqa: E402

from src import configs, evaluate                   # noqa: E402

# Validated categorical slots 1-4 (light surface). Fixed order, never cycled.
SERIES = {
    "mo_tso": ("#257de0", "o", "MO-TSO"),
    "mo_pso": ("#f47230", "s", "MO-PSO"),
    "mo_ga":  ("#00b894", "^", "MO-GA"),
    "mo_gwo": ("#f2a600", "D", "MO-GWO"),
}
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
SEQ = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]


def style(ax):
    """Recessive chrome: the data should be the only assertive thing."""
    ax.set_facecolor("white")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
        ax.spines[side].set_linewidth(0.8)
    ax.tick_params(colors=MUTED, labelsize=9, length=3, width=0.8)
    ax.grid(True, color=GRID, linewidth=0.6, alpha=0.9)
    ax.set_axisbelow(True)
    return ax


def fig_pareto(search_dir, out, D):
    """Each algorithm's front: fewer features to the left, better up."""
    fig, ax = plt.subplots(figsize=(7.6, 4.6), dpi=300)
    style(ax)
    ends = []

    for algo, (colour, marker, label) in SERIES.items():
        f = search_dir / f"{algo}_objectives.npy"
        if not f.exists():
            continue
        objs = np.load(f)
        k = objs[:, 1] * D
        acc = 1.0 - objs[:, 0]
        ax.plot(k, acc, color=colour, linewidth=2.0, marker=marker,
                markersize=4.5, markeredgecolor="white", markeredgewidth=0.6,
                zorder=3)
        ends.append([k[-1], acc[-1], label, colour])

    if not ends:
        plt.close(fig)
        return None

    ax.set_xlabel("features retained (of %d)" % D, color=MUTED, fontsize=10)
    ax.set_ylabel("balanced accuracy", color=MUTED, fontsize=10)
    ax.set_title("Pareto fronts: accuracy against subset size",
                 color=INK, fontsize=12, loc="left", pad=12)
    ax.margins(x=0.06)

    # Direct labels instead of a legend. Fronts often end at nearly the same
    # accuracy, so nudge them apart vertically first - overlapping labels are
    # worse than no labels, and these are the relief for the contrast warning.
    lo, hi = ax.get_ylim()
    gap = (hi - lo) * 0.062
    ends.sort(key=lambda e: e[1])
    for i in range(1, len(ends)):
        if ends[i][1] - ends[i - 1][1] < gap:
            ends[i][1] = ends[i - 1][1] + gap

    x_label = ax.get_xlim()[1]
    for _, y, label, colour in ends:
        ax.annotate(label, (x_label, y), xytext=(8, 0),
                    textcoords="offset points", color=colour,
                    fontsize=9.5, va="center", annotation_clip=False)
    ax.set_ylim(lo, max(hi, ends[-1][1] + gap * 0.5))
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return out


def fig_convergence(search_dir, out):
    """
    Mean hypervolume per iteration, with a band for the spread across
    runs. A single run's trace is noise; the band is the honest picture.
    """
    series = []
    for algo, (colour, marker, label) in SERIES.items():
        f = search_dir / f"{algo}_curves.npy"
        if f.exists():
            series.append((np.load(f), colour, marker, label))
    if not series:
        return None

    fig, ax = plt.subplots(figsize=(7.6, 4.4), dpi=300)
    style(ax)
    ends = []

    for curves, colour, marker, label in series:
        it = np.arange(1, curves.shape[1] + 1)
        mean = curves.mean(0)
        lo = np.percentile(curves, 25, axis=0)
        hi = np.percentile(curves, 75, axis=0)
        ax.fill_between(it, lo, hi, color=colour, alpha=0.13, linewidth=0)
        ax.plot(it, mean, color=colour, linewidth=2.0, zorder=3)
        step = max(1, len(it) // 8)
        ax.plot(it[::step], mean[::step], linestyle="none", marker=marker,
                markersize=4.5, color=colour, markeredgecolor="white",
                markeredgewidth=0.6, zorder=4)
        ends.append([it[-1], mean[-1], label, colour])

    ax.set_xlabel("iteration", color=MUTED, fontsize=10)
    ax.set_ylabel("hypervolume", color=MUTED, fontsize=10)
    n = series[0][0].shape[0]
    ax.set_title(f"Convergence: mean over {n} runs, shaded interquartile range",
                 color=INK, fontsize=12, loc="left", pad=12)
    ax.margins(x=0.04)

    lo_y, hi_y = ax.get_ylim()
    gap = (hi_y - lo_y) * 0.062
    ends.sort(key=lambda e: e[1])
    for i in range(1, len(ends)):
        if ends[i][1] - ends[i - 1][1] < gap:
            ends[i][1] = ends[i - 1][1] + gap
    x_label = ax.get_xlim()[1]
    for _, y, label, colour in ends:
        ax.annotate(label, (x_label, y), xytext=(8, 0),
                    textcoords="offset points", color=colour,
                    fontsize=9.5, va="center", annotation_clip=False)
    ax.set_ylim(lo_y, max(hi_y, ends[-1][1] + gap * 0.5))

    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return out


def fig_hypervolume(results, out):
    """
    The statistical comparison. One box per algorithm over the repeats,
    with the individual runs shown - a box alone hides how few points
    are behind it.
    """
    hv = results.get("hypervolumes", {})
    algos = [a for a in SERIES if a in hv and hv[a]]
    if not algos:
        return None

    fig, ax = plt.subplots(figsize=(6.4, 4.2), dpi=300)
    style(ax)
    rng = np.random.default_rng(0)

    for i, algo in enumerate(algos):
        colour, marker, label = SERIES[algo]
        vals = np.asarray(hv[algo], dtype=float)
        bp = ax.boxplot([vals], positions=[i], widths=0.5, patch_artist=True,
                        showfliers=False, zorder=2)
        bp["boxes"][0].set(facecolor="white", edgecolor=colour, linewidth=1.6)
        for part in ("whiskers", "caps"):
            for art in bp[part]:
                art.set(color=colour, linewidth=1.2)
        bp["medians"][0].set(color=colour, linewidth=2.0)
        ax.scatter(i + rng.uniform(-0.13, 0.13, len(vals)), vals,
                   s=14, color=colour, marker=marker, alpha=0.55,
                   edgecolor="white", linewidth=0.4, zorder=3)

    ax.set_xticks(range(len(algos)))
    ax.set_xticklabels([SERIES[a][2] for a in algos], color=MUTED, fontsize=10)
    ax.set_ylabel("hypervolume", color=MUTED, fontsize=10)
    n = len(hv[algos[0]])
    ax.set_title(f"Hypervolume across {n} independent runs (higher is better)",
                 color=INK, fontsize=12, loc="left", pad=12)

    # significance against the proposed method, where the test ran
    notes = {r["method"]: r for r in results.get("comparison", [])}
    for i, algo in enumerate(algos):
        row = notes.get(algo, {})
        if "p_value" in row:
            mark = "*" if row["p_value"] < 0.05 else "n.s."
            ax.annotate(f"p={row['p_value']:.3g} {mark}",
                        (i, max(hv[algo])), xytext=(0, 9),
                        textcoords="offset points", ha="center",
                        fontsize=8, color=MUTED)
    ax.margins(y=0.16)
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return out


def fig_confusion(metrics, classes, out, level="slide"):
    """Row-normalised, so a big class cannot drown the rest."""
    cm = np.asarray(metrics[level]["confusion_matrix"], dtype=float)
    if cm.size == 0:
        return None
    norm = cm / np.maximum(cm.sum(1, keepdims=True), 1)

    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list("seq_blue", SEQ)

    side = max(7.0, 0.26 * len(cm))
    fig, ax = plt.subplots(figsize=(side, side * 0.92), dpi=300)
    im = ax.imshow(norm, cmap=cmap, vmin=0, vmax=1, aspect="auto")

    names = classes if len(classes) == len(cm) else [str(i) for i in range(len(cm))]
    short = [n.replace("_", " ")[:28] for n in names]
    ax.set_xticks(range(len(cm)))
    ax.set_yticks(range(len(cm)))
    ax.set_xticklabels(short, rotation=90, fontsize=6.5, color=MUTED)
    ax.set_yticklabels(short, fontsize=6.5, color=MUTED)
    ax.set_xlabel("predicted", color=MUTED, fontsize=10)
    ax.set_ylabel("true", color=MUTED, fontsize=10)
    ax.set_title(f"{level.capitalize()}-level confusion matrix (row-normalised)",
                 color=INK, fontsize=12, loc="left", pad=12)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(length=0)

    cb = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02)
    cb.outline.set_visible(False)
    cb.ax.tick_params(colors=MUTED, labelsize=8, length=0)
    cb.set_label("fraction of true class", color=MUTED, fontsize=9)

    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return out


def fig_per_class(metrics, classes, out, level="slide"):
    """Per-class F1, sorted. This is where a 31-class result is actually read."""
    rep = metrics[level].get("report", {})
    rows = [(k, v) for k, v in rep.items()
            if isinstance(v, dict) and "f1-score" in v
            and k not in ("accuracy", "macro avg", "weighted avg")]
    if not rows:
        return None

    try:
        labelled = [(classes[int(k)] if k.isdigit() and int(k) < len(classes) else k, v)
                    for k, v in rows]
    except (ValueError, IndexError):
        labelled = rows

    labelled.sort(key=lambda kv: kv[1]["f1-score"])
    names = [n.replace("_", " ")[:34] for n, _ in labelled]
    f1 = [v["f1-score"] for _, v in labelled]
    support = [int(v.get("support", 0)) for _, v in labelled]

    fig, ax = plt.subplots(figsize=(7.4, max(4.0, 0.26 * len(f1))), dpi=300)
    style(ax)
    ax.grid(axis="y", visible=False)

    bars = ax.barh(range(len(f1)), f1, height=0.68,
                   color=SERIES["mo_tso"][0], zorder=3)
    for b in bars:
        b.set_linewidth(0)
    ax.set_yticks(range(len(f1)))
    ax.set_yticklabels(names, fontsize=7.5, color=MUTED)
    ax.set_xlim(0, 1.0)
    ax.set_xlabel("F1 score", color=MUTED, fontsize=10)
    ax.set_title(f"Per-class F1 at {level} level (n in parentheses)",
                 color=INK, fontsize=12, loc="left", pad=12)

    for i, (v, s) in enumerate(zip(f1, support)):
        ax.annotate(f"{v:.2f} ({s})", (v, i), xytext=(4, 0),
                    textcoords="offset points", va="center",
                    fontsize=7, color=MUTED)
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbone", default=None)
    ap.add_argument("--algorithm", default="mo_tso")
    ap.add_argument("--level", default="slide", choices=["tile", "slide"])
    args = ap.parse_args()

    cfg = configs.load(ROOT / "config.yaml")
    backbone = args.backbone or cfg.features.backbone
    runs = ROOT / cfg.paths.runs_dir
    out_dir = runs / f"figures_{backbone}"
    out_dir.mkdir(parents=True, exist_ok=True)

    meta_f = ROOT / cfg.features.out_dir / backbone / "meta.json"
    meta = json.loads(meta_f.read_text()) if meta_f.exists() else {}
    classes = meta.get("classes", [])
    D = meta.get("dim", 2048)

    made = []
    search_dir = runs / f"search_{backbone}"
    if search_dir.exists():
        p = fig_pareto(search_dir, out_dir / "pareto_fronts.png", D)
        if p:
            made.append(p)
        p = fig_convergence(search_dir, out_dir / "convergence.png")
        if p:
            made.append(p)
        rf = search_dir / "results.json"
        if rf.exists():
            p = fig_hypervolume(json.loads(rf.read_text()),
                                out_dir / "hypervolume.png")
            if p:
                made.append(p)
    else:
        print(f"  no {search_dir} - run stage 03 first")

    eval_dir = runs / f"eval_{backbone}_{args.algorithm}"
    mf = eval_dir / "metrics.json"
    if mf.exists():
        metrics = json.loads(mf.read_text())
        for fn, name in ((fig_confusion, "confusion_matrix.png"),
                         (fig_per_class, "per_class_f1.png")):
            p = fn(metrics, classes, out_dir / name, level=args.level)
            if p:
                made.append(p)
    else:
        print(f"  no {mf} - run stage 04 for the classification figures")

    print(f"\n{len(made)} figure(s) in {out_dir}:")
    for p in made:
        print(f"  {p.name:<24} {p.stat().st_size/1024:6.0f} KB")


if __name__ == "__main__":
    main()