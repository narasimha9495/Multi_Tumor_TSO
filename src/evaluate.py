"""
Reporting: hypervolume for comparing methods, knee point for picking the
one operating solution, and the per-class metrics that actually matter.
"""

import numpy as np
from scipy.stats import wilcoxon
from sklearn.metrics import (accuracy_score, balanced_accuracy_score,
                             classification_report, cohen_kappa_score,
                             confusion_matrix, f1_score)


def hypervolume_2d(F, ref=(1.0, 1.0)):
    """
    Area dominated by the front, bounded by ref. Both objectives minimised.
    One scalar per run - this is what goes into the Wilcoxon test.
    """
    F = np.asarray(F, dtype=float)
    F = F[(F[:, 0] < ref[0]) & (F[:, 1] < ref[1])]
    if len(F) == 0:
        return 0.0

    F = F[np.argsort(F[:, 0])]
    hv, prev = 0.0, ref[1]
    for f1, f2 in F:
        if f2 < prev:
            hv += (ref[0] - f1) * (prev - f2)
            prev = f2
    return hv


def knee_point(F):
    """Index of the solution furthest from the line joining the extremes."""
    F = np.asarray(F, dtype=float)
    if len(F) <= 2:
        return int(np.argmin(F[:, 0]))

    lo, hi = F.min(0), F.max(0)
    span = np.where(hi - lo < 1e-12, 1.0, hi - lo)
    N = (F - lo) / span

    a, b = N[np.argmin(N[:, 0])], N[np.argmin(N[:, 1])]
    ab = b - a
    norm = np.linalg.norm(ab)
    if norm < 1e-12:
        return 0

    v = a - N
    d = np.abs(ab[0] * v[:, 1] - ab[1] * v[:, 0]) / norm
    return int(np.argmax(d))


def summarise_front(objs, masks, D):
    k = knee_point(objs)
    err, frac = objs[k]
    return {
        "front_size": len(objs),
        "hypervolume": hypervolume_2d(objs),
        "knee_features": int(masks[k].sum()),
        "knee_accuracy": 1.0 - err,
        "reduction_pct": 100.0 * (1.0 - frac),
        "best_accuracy": 1.0 - objs[:, 0].min(),
        "fewest_features": int(objs[:, 1].min() * D),
    }


def compare_methods(hv_by_method, reference="mo_tso"):
    """
    Wilcoxon signed-rank of the proposed method against each baseline,
    over the repeated runs. Returns one row per comparison.
    """
    rows = []
    ref = np.asarray(hv_by_method[reference], dtype=float)
    for name, vals in hv_by_method.items():
        v = np.asarray(vals, dtype=float)
        row = {"method": name, "hv_mean": v.mean(), "hv_std": v.std(ddof=1) if len(v) > 1 else 0.0}
        if name != reference and len(v) == len(ref) and len(v) >= 5:
            if np.allclose(v, ref):
                row["p_value"] = 1.0
            else:
                row["p_value"] = float(wilcoxon(ref, v).pvalue)
            row["significant"] = row["p_value"] < 0.05
        rows.append(row)
    return rows


def top_k_accuracy(y_true, proba, classes, k=5):
    """Fraction of samples whose true class is in the k highest-scoring.

    Pathology papers usually report Acc@1 alongside Acc@5, because several
    of the 31 types are genuinely hard to tell apart on a single tile.
    """
    classes = np.asarray(classes)
    k = min(k, proba.shape[1])
    topk = np.argsort(-proba, axis=1)[:, :k]
    return float((classes[topk] == np.asarray(y_true)[:, None]).any(1).mean())


def classification_metrics(y_true, y_pred, labels=None):
    """
    Both accuracies, deliberately.

    Balanced accuracy averages per-class recall and is the honest measure
    on these badly imbalanced classes. Overall accuracy is what most
    published work on this dataset reports, so omitting it invites readers
    to compare a balanced figure against an unbalanced one and conclude
    the method is worse than it is. Report the pair.
    """
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
        "macro_f1": f1_score(y_true, y_pred, average="macro"),
        "weighted_f1": f1_score(y_true, y_pred, average="weighted"),
        "cohen_kappa": cohen_kappa_score(y_true, y_pred),
        "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
        "report": classification_report(y_true, y_pred, target_names=labels,
                                        zero_division=0, output_dict=True),
    }


def aggregate_to_slide(tile_pred_proba, patients):
    """
    A pathologist diagnoses a patient, not a tile. Average the probabilities
    across every tile of one patient and take the argmax.
    """
    patients = np.asarray(patients)
    out_p, out_y, out_conf = [], [], []
    for p in np.unique(patients):
        mean = tile_pred_proba[patients == p].mean(0)
        out_p.append(p)
        out_y.append(int(np.argmax(mean)))
        out_conf.append(float(mean.max()))
    return np.array(out_p), np.array(out_y), np.array(out_conf)