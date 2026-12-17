"""
The tests that matter. Run before every commit.

    python -m pytest tests/ -v
"""

import sys
from pathlib import Path

from unittest import mock

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import algorithms, data, evaluate, search  # noqa: E402


def _fake_manifest(n_patients=12, tiles=5, classes=3):
    rows = []
    for p in range(n_patients):
        pid = f"TCGA-ZZ-{1000 + p:04d}"
        for t in range(tiles):
            rows.append({"path": f"/x/{pid}_{t}.png",
                         "label": f"C{p % classes}",
                         "patient": pid})
    df = pd.DataFrame(rows)
    df["label_id"] = pd.Categorical(df["label"]).codes
    return df


def test_patient_id_parsing():
    assert data.patient_id_from("TCGA-BH-A0B3-01Z-00-DX1_tile_0042.png") == "TCGA-BH-A0B3"
    assert data.patient_id_from("patient17_tile_3.jpg") == "patient17"


def test_split_never_leaks_a_patient():
    df = data.patient_level_split(_fake_manifest(), (0.7, 0.15, 0.15), seed=0)
    assert set(df.split.unique()) <= {"train", "val", "test"}
    data.assert_patient_disjoint(df)


def test_leakage_is_raised_not_warned():
    df = data.patient_level_split(_fake_manifest(), (0.7, 0.15, 0.15), seed=0)
    df.loc[df.index[0], "split"] = "test"
    df.loc[df.index[1], "split"] = "train"
    with pytest.raises(AssertionError, match="PATIENT LEAKAGE"):
        data.assert_patient_disjoint(df)


def test_split_works_when_to_numpy_is_read_only():
    """Newer pandas hands back a read-only view; shuffling it must still work."""
    orig = pd.Index.to_numpy

    def read_only(self, *a, **k):
        out = orig(self, *a, **k)
        out.flags.writeable = False
        return out

    with mock.patch.object(pd.Index, "to_numpy", read_only):
        df = data.patient_level_split(_fake_manifest(), (0.7, 0.15, 0.15), seed=0)
    data.assert_patient_disjoint(df)


@pytest.mark.parametrize("n_patients", [9, 12, 24, 48, 120])
def test_no_split_is_ever_empty(n_patients):
    df = data.patient_level_split(
        _fake_manifest(n_patients=n_patients), (0.7, 0.15, 0.15), seed=0)
    for name in ("train", "val", "test"):
        assert (df.split == name).sum() > 0, f"{name} split is empty"
        assert df[df.split == name].label.nunique() == 3, f"{name} is missing a class"


def test_too_few_patients_raises_rather_than_silently_emptying():
    with pytest.raises(AssertionError, match="EMPTY SPLIT"):
        data.patient_level_split(_fake_manifest(n_patients=3), (0.7, 0.15, 0.15), seed=0)


def test_dominance():
    assert search.dominates(np.array([0.1, 0.2]), np.array([0.2, 0.3]))
    assert not search.dominates(np.array([0.1, 0.9]), np.array([0.9, 0.1]))
    assert not search.dominates(np.array([0.1, 0.2]), np.array([0.1, 0.2]))


def test_front_is_mutually_non_dominated():
    rng = np.random.default_rng(0)
    F = rng.random((40, 2))
    front = F[search.non_dominated_sort(F)[0]]
    for i in range(len(front)):
        for j in range(len(front)):
            if i != j:
                assert not search.dominates(front[i], front[j])


def test_hypervolume_rewards_a_better_front():
    good = np.array([[0.1, 0.1], [0.2, 0.05]])
    worse = good + 0.1
    assert evaluate.hypervolume_2d(good) > evaluate.hypervolume_2d(worse)
    assert evaluate.hypervolume_2d(np.empty((0, 2))) == 0.0


def test_fitness_cache_returns_identical_values():
    rng = np.random.default_rng(0)
    X, y = rng.normal(size=(60, 20)), rng.integers(0, 3, 60)
    fit = search.Fitness(X, y, n_folds=3, subsample=None, seed=0)
    m = (rng.random(20) < 0.5).astype(int)
    a, b = fit(m), fit(m.copy())
    assert a == b
    assert fit.n_calls == 1 and fit.n_requests == 2


@pytest.mark.parametrize("algo", list(algorithms.REGISTRY))
def test_every_algorithm_returns_a_valid_front(algo):
    rng = np.random.default_rng(0)
    y = rng.integers(0, 3, 90)
    X = rng.normal(0, 1, (90, 30))
    for c in range(3):
        X[y == c, :6] += c * 1.5

    fit = search.Fitness(X, y, n_folds=3, subsample=None, seed=0)
    masks, objs, hist = algorithms.REGISTRY[algo](fit, n_pop=8, n_iter=6, seed=0)

    assert len(masks) == len(objs) > 0
    assert masks.min() >= 0 and masks.max() <= 1
    assert (masks.sum(axis=1) > 0).all(), "a mask selected zero features"
    assert len(hist) == 6
    for i in range(len(objs)):
        for j in range(len(objs)):
            if i != j:
                assert not search.dominates(objs[i], objs[j])


def test_slide_aggregation():
    proba = np.array([[0.9, 0.1], [0.8, 0.2], [0.2, 0.8]])
    pats = np.array(["p1", "p1", "p2"])
    ids, preds, conf = evaluate.aggregate_to_slide(proba, pats)
    assert list(ids) == ["p1", "p2"]
    assert list(preds) == [0, 1]
    assert conf[0] == pytest.approx(0.85)


# --------------------------------------------------------------------------
# Dataset audit: the gate that decides whether a candidate dataset is usable
# --------------------------------------------------------------------------

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import audit_dataset  # noqa: E402


def _records(pairs):
    """pairs: list of (filename, class). Patient is parsed from the name."""
    from src.data import patient_id_from
    return [(f"/x/{c}/{f}", c, patient_id_from(f), f) for f, c in pairs]


def test_audit_accepts_proper_tcga_naming():
    pairs = []
    for ci, cls in enumerate(["BRCA", "LUAD", "LGG"]):
        for p in range(5):
            for t in range(4):
                pairs.append((f"TCGA-{chr(65+ci)}{chr(65+p)}-{1000+p:04d}-01Z_t{t}.png", cls))
    assert audit_dataset.check_patient_ids(_records(pairs))["ok"]


def test_audit_rejects_sequential_names_that_collapse_to_one_id():
    """img_00001.png all parse to 'img' - looks grouped, is meaningless."""
    pairs = [(f"img_{i:05d}.png", c)
             for c in ["brain", "breast", "lung"] for i in range(40)]
    out = audit_dataset.check_patient_ids(_records(pairs))
    assert not out["ok"]
    assert out["cross_class"], "an id spanning classes must be detected"


def test_audit_rejects_names_with_no_grouping_at_all():
    """Every tile its own patient - the other direction of the same failure."""
    pairs = [(f"{i:05d}-unique-{i}.png", c)
             for c in ["brain", "breast"] for i in range(30)]
    out = audit_dataset.check_patient_ids(_records(pairs))
    assert not out["ok"]


def test_audit_flags_a_patient_appearing_under_two_classes():
    pairs = [("TCGA-AA-1000-01Z_t0.png", "BRCA"),
             ("TCGA-AA-1000-01Z_t1.png", "LUAD")]
    for p in range(1, 12):
        for c in ["BRCA", "LUAD", "LGG"]:
            for t in range(3):
                pairs.append((f"TCGA-B{chr(65+p)}-{2000+p:04d}-01Z_t{t}.png", c))
    out = audit_dataset.check_patient_ids(_records(pairs))
    assert not out["ok"]
    assert "TCGA-AA-1000" in out["cross_class"]


def test_manifest_reads_tcga_ut_nested_layout(tmp_path):
    """
    TCGA-UT nests as <class>/<resolution>/<barcode>/<region>.jpg, so the
    barcode is a folder, not part of the filename. Parsing the filename
    alone would give every tile the id 'region'.
    """
    from PIL import Image
    import numpy as np

    rng = np.random.default_rng(0)
    for ci, cls in enumerate(["Breast_invasive_carcinoma", "Lung_adenocarcinoma"]):
        for res in ["0", "3"]:
            for p in range(4):
                pid = f"TCGA-{chr(65 + ci)}{chr(72 + p)}-A0B{p}"
                d = tmp_path / cls / res / pid
                d.mkdir(parents=True)
                for t in range(3):
                    arr = rng.integers(0, 255, (16, 16, 3), dtype=np.uint8)
                    Image.fromarray(arr).save(d / f"region-{t}-256.jpg")

    df = data.build_manifest(tmp_path, resolution="0")
    assert len(df) == 2 * 4 * 3, "resolution filter did not isolate one magnification"
    assert df.patient.str.startswith("TCGA-").all(), "barcode not recovered from folder"
    assert df.patient.nunique() == 8
    assert (df.groupby("patient").label.nunique() == 1).all()


def test_manifest_rejects_a_missing_resolution_folder(tmp_path):
    (tmp_path / "BRCA" / "0").mkdir(parents=True)
    (tmp_path / "LUAD" / "0").mkdir(parents=True)
    with pytest.raises(FileNotFoundError, match="resolution"):
        data.build_manifest(tmp_path, resolution="9")


def test_fitness_estimators_agree_on_ranking():
    """
    The search uses a cheap proxy; it only has to RANK subsets like the
    real classifier would. If that correlation ever breaks, the selected
    features stop being meaningful.
    """
    from scipy.stats import spearmanr

    rng = np.random.default_rng(0)
    y = rng.integers(0, 6, 400)
    X = rng.normal(0, 1, (400, 128)).astype(np.float32)
    for c in range(6):
        X[y == c, :25] += c * 0.9

    masks = []
    for _ in range(12):
        k = int(rng.integers(10, 90))
        m = np.zeros(128, int)
        m[rng.choice(128, k, replace=False)] = 1
        masks.append(m)

    f_fast = search.Fitness(X, y, subsample=None, seed=0, estimator="centroid")
    f_ref = search.Fitness(X, y, subsample=None, seed=0, estimator="knn")
    a = [f_fast(m)[0] for m in masks]
    b = [f_ref(m)[0] for m in masks]

    rho, _ = spearmanr(a, b)
    assert rho > 0.7, f"fitness proxies disagree on ranking (rho={rho:.2f})"


def test_unknown_estimator_is_rejected():
    rng = np.random.default_rng(0)
    with pytest.raises(KeyError, match="estimator"):
        search.Fitness(rng.normal(size=(40, 8)), rng.integers(0, 2, 40),
                       estimator="magic")