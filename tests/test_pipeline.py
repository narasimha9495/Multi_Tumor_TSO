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
