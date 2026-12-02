import random
from distances import tour_length
from common import Tracker, tour_diversity
from local_search import two_opt

DEFAULT_PARAMS = dict(
    ALPHA=1.0,
    BETA=3.0,
    RHO=0.1,
    N_ANTS=None,
    GB_EVERY=5,
    STAGNATION=50,
)


def _nearest_neighbor_len(D, start=0):
    n = len(D)
    visited = [False] * n
    tour = [start]
    visited[start] = True
    curr = start
    for _ in range(n - 1):
        nxt = min((j for j in range(n) if not visited[j]), key=lambda j: D[curr][j])
        tour.append(nxt)
        visited[nxt] = True
        curr = nxt
    return tour_length(tour, D)


def _construct_tour(n, w, rng):
    start = rng.randrange(n)
    tour = [start]
    visited = [False] * n
    visited[start] = True
    curr = start

    for _ in range(n - 1):
        row = w[curr]
        candidates = [j for j in range(n) if not visited[j]]
        weights = [row[j] for j in candidates]
        if sum(weights) <= 0.0:
            nxt = rng.choice(candidates)
        else:
            nxt = rng.choices(candidates, weights=weights, k=1)[0]
        tour.append(nxt)
        visited[nxt] = True
        curr = nxt

    return tour


def run_mmas(D, seed, max_evals=50_000, use_2opt=False, **params):
    cfg = {**DEFAULT_PARAMS, **params}
    n = len(D)
    n_ants = cfg["N_ANTS"] if cfg["N_ANTS"] is not None else n
    alpha = cfg["ALPHA"]
    beta = cfg["BETA"]
    rho = cfg["RHO"]
    gb_every = cfg["GB_EVERY"]
    stagnation_limit = cfg["STAGNATION"]

    rng = random.Random(seed)
    tracker = Tracker(D, max_evals)

    # Heurisztikus információ: eta[i][j] = (1 / D[i][j]) ** beta
    eta_pow = [[0.0] * n for _ in range(n)]
    for i in range(n):
        for j in range(n):
            if i != j:
                d = D[i][j] if D[i][j] > 1e-12 else 1e-12
                eta_pow[i][j] = (1.0 / d) ** beta

    # Kezdeti feromon-korlátok NN körút alapján
    l_nn = _nearest_neighbor_len(D, start=0)
    if l_nn <= 0.0:
        l_nn = 1.0
    tau_max = 1.0 / (rho * l_nn)
    tau_min = tau_max / (2.0 * n)

    tau = [[tau_max if i != j else 0.0 for j in range(n)] for i in range(n)]

    best_len = float("inf")
    best_tour = None
    stagnation_count = 0
    iteration = 0

    while not tracker.done:
        iteration += 1

        # Iterációnként egyszer számolt súlymátrix: w[i][j] = tau^alpha * eta^beta
        w = [[0.0] * n for _ in range(n)]
        for i in range(n):
            for j in range(n):
                if i != j:
                    w[i][j] = (tau[i][j] ** alpha) * eta_pow[i][j]

        iter_tours = []
        iter_lengths = []
        iter_best_len = float("inf")
        iter_best_tour = None
        improved_global = False

        for _ in range(n_ants):
            if tracker.done:
                break

            tour = _construct_tour(n, w, rng)
            if use_2opt:
                tour, ls_evals = two_opt(tour, D)
                tracker.add_ls_evals(ls_evals)

            length = tracker.evaluate(tour)
            iter_tours.append(tour)
            iter_lengths.append(length)

            if length < iter_best_len:
                iter_best_len = length
                iter_best_tour = tour

            if length < best_len - 1e-12:
                best_len = length
                best_tour = list(tour)
                improved_global = True

        if not iter_tours:
            break

        # Párolgás
        evap = 1.0 - rho
        for i in range(n):
            for j in range(n):
                if i != j:
                    tau[i][j] *= evap

        # Csak egy hangya rak le feromont (iteráció legjobbja vagy globális legjobb)
        if iteration % gb_every == 0 and best_tour is not None:
            dep_tour = best_tour
            dep_len = best_len
        else:
            dep_tour = iter_best_tour
            dep_len = iter_best_len

        delta = 1.0 / dep_len if dep_len > 0.0 else 0.0
        for idx in range(n):
            u = dep_tour[idx]
            v = dep_tour[(idx + 1) % n]
            tau[u][v] += delta
            tau[v][u] += delta

        # Új globális legjobbnál korlátok frissítése
        if improved_global:
            tau_max = 1.0 / (rho * best_len)
            tau_min = tau_max / (2.0 * n)
            stagnation_count = 0
        else:
            stagnation_count += 1

        # Feromonszintek vágása [tau_min, tau_max] közé
        for i in range(n):
            for j in range(n):
                if i != j:
                    if tau[i][j] > tau_max:
                        tau[i][j] = tau_max
                    elif tau[i][j] < tau_min:
                        tau[i][j] = tau_min

        # Stagnálás-újraindítás
        if stagnation_count >= stagnation_limit:
            for i in range(n):
                for j in range(n):
                    if i != j:
                        tau[i][j] = tau_max
            stagnation_count = 0

        mean_len = sum(iter_lengths) / len(iter_lengths)
        div = tour_diversity(iter_tours, rng)
        tracker.log(mean_len=mean_len, diversity=div)

    used_params = dict(
        ALPHA=alpha,
        BETA=beta,
        RHO=rho,
        N_ANTS=n_ants,
        GB_EVERY=gb_every,
        STAGNATION=stagnation_limit,
    )
    return tracker.result(params=used_params)