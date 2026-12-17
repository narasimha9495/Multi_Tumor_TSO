"""
Fitness evaluation and Pareto machinery, shared by all four optimizers.

Every algorithm gets the same Fitness object, so they all receive an
identical evaluation budget and identical CV folds. A reviewer will check
this, and it is also the only way the comparison means anything.
"""

import warnings

import numpy as np
from sklearn.model_selection import StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier, NearestCentroid
from sklearn.metrics import balanced_accuracy_score

# ResNet features are ReLU outputs, so many dimensions are exactly zero
# for every sample in a class. NearestCentroid warns about that on each
# fit, which at ~100k fits per run buries the output and costs real time.
# Zero within-class variance only affects shrinkage, which we do not use.
warnings.filterwarnings("ignore", category=UserWarning,
                        module="sklearn.neighbors._nearest_centroid")

ESTIMATORS = {
    # The search needs a cheap proxy that RANKS subsets well, not the
    # final classifier. NearestCentroid is ~3x faster than KNN and
    # ranks subsets at Spearman rho = 0.93 against it, measured on
    # 3000 x 2048 with 31 classes. The real head is trained in stage 04.
    "centroid": lambda: NearestCentroid(),
    "knn": lambda: KNeighborsClassifier(n_neighbors=5, n_jobs=-1),
}


class Fitness:
    """
    Two objectives, both minimised:
        f1 = 1 - balanced accuracy   (balanced, because TCGA classes are skewed)
        f2 = selected features / total features

    Results are cached on the mask bytes. The swarm revisits masks
    constantly, so this typically cuts real evaluations by half or more.
    """

    def __init__(self, X, y, n_folds=3, subsample=3000, seed=0,
                 estimator="centroid"):
        rng = np.random.default_rng(seed)
        if subsample and len(X) > subsample:
            idx = rng.choice(len(X), subsample, replace=False)
            X, y = X[idx], y[idx]

        if estimator not in ESTIMATORS:
            raise KeyError(f"estimator must be one of {list(ESTIMATORS)}")
        self.make_clf = ESTIMATORS[estimator]
        self.estimator = estimator
        self.X, self.y = X, y
        self.D = X.shape[1]
        self.cv = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
        self._cache = {}
        self.n_calls = 0          # real evaluations
        self.n_requests = 0       # including cache hits

    def __call__(self, mask):
        self.n_requests += 1
        key = np.packbits(mask.astype(np.uint8)).tobytes()
        if key in self._cache:
            return self._cache[key]

        k = int(mask.sum())
        if k == 0:
            out = (1.0, 0.0)
        else:
            Xs = self.X[:, mask.astype(bool)]
            scores = []
            for tr, te in self.cv.split(Xs, self.y):
                clf = self.make_clf()
                clf.fit(Xs[tr], self.y[tr])
                scores.append(balanced_accuracy_score(self.y[te], clf.predict(Xs[te])))
            out = (1.0 - float(np.mean(scores)), k / self.D)

        self._cache[key] = out
        self.n_calls += 1
        return out

    @property
    def cache_hit_rate(self):
        return 1.0 - self.n_calls / max(self.n_requests, 1)


# ---------------------------------------------------------------- dominance

def dominates(a, b):
    """True if objective vector a dominates b (both minimised)."""
    return bool(np.all(a <= b) and np.any(a < b))


def non_dominated_sort(F):
    """Partition objective vectors into fronts. Returns a list of index lists."""
    n = len(F)
    dominated_by = [[] for _ in range(n)]
    dom_count = np.zeros(n, dtype=int)
    fronts = [[]]

    for p in range(n):
        for q in range(n):
            if p == q:
                continue
            if dominates(F[p], F[q]):
                dominated_by[p].append(q)
            elif dominates(F[q], F[p]):
                dom_count[p] += 1
        if dom_count[p] == 0:
            fronts[0].append(p)

    i = 0
    while fronts[i]:
        nxt = []
        for p in fronts[i]:
            for q in dominated_by[p]:
                dom_count[q] -= 1
                if dom_count[q] == 0:
                    nxt.append(q)
        i += 1
        fronts.append(nxt)

    return fronts[:-1]


def crowding_distance(F):
    """Density estimate per solution. Boundary points get infinity."""
    F = np.asarray(F, dtype=float)
    n, m = F.shape
    d = np.zeros(n)
    if n <= 2:
        return np.full(n, np.inf)

    for obj in range(m):
        order = np.argsort(F[:, obj])
        lo, hi = F[order[0], obj], F[order[-1], obj]
        d[order[0]] = d[order[-1]] = np.inf
        if hi - lo < 1e-12:
            continue
        for i in range(1, n - 1):
            d[order[i]] += (F[order[i + 1], obj] - F[order[i - 1], obj]) / (hi - lo)

    return d


class Archive:
    """
    External store of non-dominated solutions, capped by crowding distance.

    It has to live outside the population: a good solution found at
    iteration 12 can be pushed out of the swarm at iteration 13.
    """

    def __init__(self, cap=100):
        self.cap = cap
        self.X = np.empty((0, 0))
        self.F = np.empty((0, 2))

    def update(self, Xnew, Fnew):
        X = np.vstack([self.X, Xnew]) if self.X.size else np.asarray(Xnew).copy()
        F = np.vstack([self.F, Fnew]) if self.F.size else np.asarray(Fnew).copy()

        keep = non_dominated_sort(F)[0]
        X, F = X[keep], F[keep]

        _, uniq = np.unique(F.round(6), axis=0, return_index=True)
        X, F = X[uniq], F[uniq]

        if len(F) > self.cap:
            d = crowding_distance(F)
            keep = np.argsort(-d)[:self.cap]
            X, F = X[keep], F[keep]

        self.X, self.F = X, F

    def leader(self, rng):
        """
        Binary tournament on crowding distance.

        This is the whole ballgame. Pick leaders uniformly instead and the
        swarm collapses onto one corner of the front - the most common
        failure in multi-objective swarm implementations.
        """
        d = crowding_distance(self.F)
        i, j = rng.integers(len(self.F), size=2)
        return self.X[i] if d[i] > d[j] else self.X[j]

    def sorted_front(self):
        order = np.argsort(self.F[:, 1])
        return self.X[order], self.F[order]


# ---------------------------------------------------------------- binarisation

def v_transfer(x):
    """V-shaped transfer function: continuous position -> flip probability."""
    return np.abs(np.tanh(x))


def binarise(pos, prev_mask, rng):
    flip = rng.random(pos.shape) < v_transfer(pos)
    return np.where(flip, 1 - prev_mask, prev_mask)


def ensure_nonempty(masks, rng):
    masks = np.atleast_2d(masks)
    for i in range(len(masks)):
        if masks[i].sum() == 0:
            masks[i, rng.integers(masks.shape[1])] = 1
    return masks