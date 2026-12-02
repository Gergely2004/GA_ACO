import random
from common import Tracker, tour_diversity
from local_search import two_opt

DEFAULT_PARAMS = dict(
    MU=100,
    PR=0.9,
    PM_INV=0.2,
    ELITE=2,
    SELECTION="tournament",
    K=3,
)


def ox(p1, p2, rng):
    n = len(p1)
    a, b = sorted(rng.sample(range(n), 2))
    child = [None] * n
    child[a : b + 1] = p1[a : b + 1]
    in_child = set(child[a : b + 1])

    p2_order = [p2[(b + 1 + i) % n] for i in range(n) if p2[(b + 1 + i) % n] not in in_child]
    pos = (b + 1) % n
    for gene in p2_order:
        child[pos] = gene
        pos = (pos + 1) % n

    return child


def inversion(t, rng):
    res = list(t)
    n = len(res)
    if n < 2:
        return res
    a, b = sorted(rng.sample(range(n), 2))
    res[a : b + 1] = reversed(res[a : b + 1])
    return res


def _select(pop, fits, rng, selection, k):
    if selection == "roulette":
        inv_fits = [1.0 / max(f, 1e-12) for f in fits]
        return rng.choices(pop, weights=inv_fits, k=1)[0]
    idxs = rng.sample(range(len(pop)), min(k, len(pop)))
    best_idx = min(idxs, key=lambda i: fits[i])
    return pop[best_idx]


def run_ga(D, seed, max_evals=50_000, use_2opt=False, **params):
    cfg = {**DEFAULT_PARAMS, **params}
    mu = cfg["MU"]
    pr = cfg["PR"]
    pm_inv = cfg["PM_INV"]
    elite = min(cfg["ELITE"], mu)
    selection = cfg["SELECTION"]
    k = cfg["K"]

    n = len(D)
    rng = random.Random(seed)
    tracker = Tracker(D, max_evals)

    pop = []
    fits = []
    for _ in range(mu):
        if tracker.done:
            break
        t = list(range(n))
        rng.shuffle(t)
        if use_2opt:
            t, ls_ev = two_opt(t, D)
            tracker.add_ls_evals(ls_ev)
        f = tracker.evaluate(t)
        pop.append(t)
        fits.append(f)

    if pop:
        tracker.log(mean_len=sum(fits) / len(fits), diversity=tour_diversity(pop, rng))

    while not tracker.done and len(pop) >= 2:
        ranked = sorted(zip(fits, pop), key=lambda x: x[0])
        next_pop = [list(ind) for _, ind in ranked[:elite]]
        next_fits = [f for f, _ in ranked[:elite]]

        while len(next_pop) < mu and not tracker.done:
            p1 = _select(pop, fits, rng, selection, k)
            if rng.random() < pr:
                p2 = _select(pop, fits, rng, selection, k)
                child = ox(p1, p2, rng)
            else:
                child = list(p1)

            if rng.random() < pm_inv:
                child = inversion(child, rng)

            if use_2opt:
                child, ls_ev = two_opt(child, D)
                tracker.add_ls_evals(ls_ev)

            f = tracker.evaluate(child)
            next_pop.append(child)
            next_fits.append(f)

        pop = next_pop
        fits = next_fits
        tracker.log(mean_len=sum(fits) / len(fits), diversity=tour_diversity(pop, rng))

    return tracker.result(params=cfg)