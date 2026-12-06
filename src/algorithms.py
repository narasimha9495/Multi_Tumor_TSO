"""
Four multi-objective feature-selection algorithms sharing one interface:

    run(fitness, n_pop, n_iter, archive_cap, seed) -> (masks, objectives)

MO-TSO is the proposed method. The other three are the baselines it has to
beat. All are written out rather than imported from a library, because the
update equations have to be defensible at a viva and "the library handled
it" is not an answer.
"""

import numpy as np

from .search import (Archive, binarise, dominates, ensure_nonempty,
                     non_dominated_sort, crowding_distance)


def _init(fitness, n_pop, rng, init_rate=0.1):
    D = fitness.D
    masks = ensure_nonempty((rng.random((n_pop, D)) < init_rate).astype(int), rng)
    F = np.array([fitness(m) for m in masks])
    return masks, F


def _elitist_replace(masks, F, new_masks, new_F):
    """Keep the child unless the parent strictly dominates it.

    Using a scalar comparison here is the bug that quietly turns a
    multi-objective algorithm back into a single-objective one.
    """
    for i in range(len(masks)):
        if not dominates(F[i], new_F[i]):
            masks[i], F[i] = new_masks[i], new_F[i]
    return masks, F


# ---------------------------------------------------------------- MO-TSO

def mo_tso(fitness, n_pop=30, n_iter=100, archive_cap=100, seed=0,
           a=0.7, z=0.05, verbose=False):
    """
    Multi-objective Tuna Swarm Optimization.

    The original TSO update rules reference a single X_best. In the
    multi-objective setting there is no single best, so each tuna draws its
    own leader from the archive, biased toward sparse regions of the front.
    """
    rng = np.random.default_rng(seed)
    D = fitness.D

    pos = rng.uniform(-2, 2, (n_pop, D))
    masks, F = _init(fitness, n_pop, rng)

    archive = Archive(cap=archive_cap)
    archive.update(masks, F)
    history = []

    for t in range(1, n_iter + 1):
        frac = t / n_iter
        a1 = a + (1 - a) * frac
        a2 = (1 - a) - (1 - a) * frac
        p = (1 - frac) ** frac
        l = np.exp(3 * np.cos(((n_iter + 1 / t) - 1) * np.pi))

        new_pos = pos.copy()
        for i in range(n_pop):
            if rng.random() < z:
                new_pos[i] = rng.uniform(-2, 2, D)
                continue

            leader_mask = archive.leader(rng)
            leader_pos = np.where(leader_mask == 1, 1.0, -1.0)

            if rng.random() < 0.5:
                # spiral foraging
                b = rng.random()
                beta = np.exp(b * l) * np.cos(2 * np.pi * b)
                ref = leader_pos if rng.random() < frac else pos[rng.integers(n_pop)]
                prev = pos[i] if i == 0 else new_pos[i - 1]
                new_pos[i] = a1 * (ref + beta * np.abs(ref - pos[i])) + a2 * prev
            else:
                # parabolic foraging
                tf = rng.choice([-1.0, 1.0])
                if rng.random() < 0.5:
                    new_pos[i] = (leader_pos
                                  + rng.random(D) * (leader_pos - pos[i])
                                  + tf * p ** 2 * (leader_pos - pos[i]))
                else:
                    new_pos[i] = tf * p ** 2 * pos[i]

        pos = np.clip(new_pos, -4, 4)
        new_masks = ensure_nonempty(
            np.array([binarise(pos[i], masks[i], rng) for i in range(n_pop)]), rng)
        new_F = np.array([fitness(m) for m in new_masks])

        masks, F = _elitist_replace(masks, F, new_masks, new_F)
        archive.update(masks, F)
        history.append(archive.F.copy())

        if verbose and t % 20 == 0:
            print(f"    iter {t:3d} | front {len(archive.F):3d} "
                  f"| best err {archive.F[:, 0].min():.4f}")

    X, Fout = archive.sorted_front()
    return X, Fout, history


# ---------------------------------------------------------------- MO-PSO

def mo_pso(fitness, n_pop=30, n_iter=100, archive_cap=100, seed=0,
           w=0.7, c1=1.5, c2=1.5, verbose=False):
    """Multi-objective binary particle swarm, same archive and leader scheme."""
    rng = np.random.default_rng(seed)
    D = fitness.D

    vel = rng.uniform(-1, 1, (n_pop, D))
    masks, F = _init(fitness, n_pop, rng)
    pbest, pbestF = masks.copy(), F.copy()

    archive = Archive(cap=archive_cap)
    archive.update(masks, F)
    history = []

    for t in range(1, n_iter + 1):
        for i in range(n_pop):
            leader = archive.leader(rng)
            vel[i] = (w * vel[i]
                      + c1 * rng.random(D) * (pbest[i] - masks[i])
                      + c2 * rng.random(D) * (leader - masks[i]))
        vel = np.clip(vel, -4, 4)

        new_masks = ensure_nonempty(
            np.array([binarise(vel[i], masks[i], rng) for i in range(n_pop)]), rng)
        new_F = np.array([fitness(m) for m in new_masks])

        for i in range(n_pop):
            if not dominates(pbestF[i], new_F[i]):
                pbest[i], pbestF[i] = new_masks[i], new_F[i]

        masks, F = new_masks, new_F
        archive.update(masks, F)
        history.append(archive.F.copy())

        if verbose and t % 20 == 0:
            print(f"    iter {t:3d} | front {len(archive.F):3d}")

    X, Fout = archive.sorted_front()
    return X, Fout, history


# ---------------------------------------------------------------- MO-GA (NSGA-II)

def mo_ga(fitness, n_pop=30, n_iter=100, archive_cap=100, seed=0,
          p_cross=0.9, p_mut=None, verbose=False):
    """NSGA-II: non-dominated sorting plus crowding distance selection."""
    rng = np.random.default_rng(seed)
    D = fitness.D
    p_mut = p_mut if p_mut is not None else 1.0 / D

    masks, F = _init(fitness, n_pop, rng)
    archive = Archive(cap=archive_cap)
    archive.update(masks, F)
    history = []

    def tournament(ranks, crowd):
        i, j = rng.integers(n_pop, size=2)
        if ranks[i] != ranks[j]:
            return i if ranks[i] < ranks[j] else j
        return i if crowd[i] > crowd[j] else j

    for t in range(1, n_iter + 1):
        fronts = non_dominated_sort(F)
        ranks = np.zeros(n_pop, dtype=int)
        crowd = np.zeros(n_pop)
        for r, fr in enumerate(fronts):
            ranks[fr] = r
            crowd[fr] = crowding_distance(F[fr])

        children = []
        while len(children) < n_pop:
            a, b = tournament(ranks, crowd), tournament(ranks, crowd)
            c1, c2 = masks[a].copy(), masks[b].copy()
            if rng.random() < p_cross:
                pt = rng.integers(1, D)
                c1[pt:], c2[pt:] = masks[b][pt:], masks[a][pt:]
            for c in (c1, c2):
                flip = rng.random(D) < p_mut
                c[flip] = 1 - c[flip]
                children.append(c)

        children = ensure_nonempty(np.array(children[:n_pop]), rng)
        childF = np.array([fitness(m) for m in children])

        # elitist survival over parents + children
        allM = np.vstack([masks, children])
        allF = np.vstack([F, childF])
        keep = []
        for fr in non_dominated_sort(allF):
            if len(keep) + len(fr) <= n_pop:
                keep.extend(fr)
            else:
                d = crowding_distance(allF[fr])
                keep.extend(np.array(fr)[np.argsort(-d)][:n_pop - len(keep)])
                break

        masks, F = allM[keep], allF[keep]
        archive.update(masks, F)
        history.append(archive.F.copy())

        if verbose and t % 20 == 0:
            print(f"    iter {t:3d} | front {len(archive.F):3d}")

    X, Fout = archive.sorted_front()
    return X, Fout, history


# ---------------------------------------------------------------- MO-GWO

def mo_gwo(fitness, n_pop=30, n_iter=100, archive_cap=100, seed=0, verbose=False):
    """Multi-objective grey wolf: alpha, beta and delta drawn from the archive."""
    rng = np.random.default_rng(seed)
    D = fitness.D

    pos = rng.uniform(-2, 2, (n_pop, D))
    masks, F = _init(fitness, n_pop, rng)

    archive = Archive(cap=archive_cap)
    archive.update(masks, F)
    history = []

    for t in range(1, n_iter + 1):
        a = 2 - 2 * (t / n_iter)
        leaders = np.array([
            np.where(archive.leader(rng) == 1, 1.0, -1.0) for _ in range(3)
        ])

        new_pos = np.zeros_like(pos)
        for i in range(n_pop):
            acc = np.zeros(D)
            for L in leaders:
                A = 2 * a * rng.random(D) - a
                C = 2 * rng.random(D)
                acc += L - A * np.abs(C * L - pos[i])
            new_pos[i] = acc / 3.0

        pos = np.clip(new_pos, -4, 4)
        new_masks = ensure_nonempty(
            np.array([binarise(pos[i], masks[i], rng) for i in range(n_pop)]), rng)
        new_F = np.array([fitness(m) for m in new_masks])

        masks, F = _elitist_replace(masks, F, new_masks, new_F)
        archive.update(masks, F)
        history.append(archive.F.copy())

        if verbose and t % 20 == 0:
            print(f"    iter {t:3d} | front {len(archive.F):3d}")

    X, Fout = archive.sorted_front()
    return X, Fout, history


REGISTRY = {
    "mo_tso": mo_tso,
    "mo_pso": mo_pso,
    "mo_ga":  mo_ga,
    "mo_gwo": mo_gwo,
}
