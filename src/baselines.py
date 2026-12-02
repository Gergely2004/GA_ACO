import random
from common import Tracker, tour_diversity


def run_random(D, seed, max_evals=50_000, use_2opt=False, **params):
    n = len(D)
    rng = random.Random(seed)
    tracker = Tracker(D, max_evals)

    batch_size = 100
    while not tracker.done:
        batch_tours = []
        batch_lens = []
        for _ in range(batch_size):
            if tracker.done:
                break
            t = list(range(n))
            rng.shuffle(t)
            l = tracker.evaluate(t)
            batch_tours.append(t)
            batch_lens.append(l)

        if batch_tours:
            mean_len = sum(batch_lens) / len(batch_lens)
            div = tour_diversity(batch_tours, rng)
            tracker.log(mean_len=mean_len, diversity=div)

    return tracker.result(params={"algo": "random"})


def _build_nn_tour(D, start, rng, randomized=False):
    n = len(D)
    visited = [False] * n
    tour = [start]
    visited[start] = True
    curr = start

    for _ in range(n - 1):
        candidates = [j for j in range(n) if not visited[j]]
        candidates.sort(key=lambda j: D[curr][j])
        if not randomized or len(candidates) == 1:
            nxt = candidates[0]
        else:
            top_k = candidates[:3]
            weights = [1.0 / max(D[curr][j], 1e-12) for j in top_k]
            nxt = rng.choices(top_k, weights=weights, k=1)[0]
        tour.append(nxt)
        visited[nxt] = True
        curr = nxt

    return tour


def run_nn(D, seed, max_evals=50_000, use_2opt=False, **params):
    n = len(D)
    rng = random.Random(seed)
    tracker = Tracker(D, max_evals)

    batch_tours = []
    batch_lens = []
    idx = 0

    while not tracker.done:
        if idx < n:
            t = _build_nn_tour(D, start=idx, rng=rng, randomized=False)
        else:
            start = rng.randrange(n)
            t = _build_nn_tour(D, start=start, rng=rng, randomized=True)

        l = tracker.evaluate(t)
        batch_tours.append(t)
        batch_lens.append(l)
        idx += 1

        if len(batch_tours) >= max(n, 25) or tracker.done:
            mean_len = sum(batch_lens) / len(batch_lens)
            div = tour_diversity(batch_tours, rng)
            tracker.log(mean_len=mean_len, diversity=div)
            batch_tours = []
            batch_lens = []

    return tracker.result(params={"algo": "nn"})