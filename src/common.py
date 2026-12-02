from distances import tour_length


def is_valid_tour(t, n):
    if len(t) != n:
        return False
    return set(t) == set(range(n))


def tour_diversity(tours, rng, pairs=30):
    m = len(tours)
    if m < 2:
        return 0.0
    n = len(tours[0])
    if n == 0:
        return 0.0

    edge_sets = []
    for t in tours:
        edges = set()
        for i in range(n):
            u, v = t[i], t[(i + 1) % n]
            edges.add((u, v) if u < v else (v, u))
        edge_sets.append(edges)

    total_diff = 0.0
    for _ in range(pairs):
        i = rng.randrange(m)
        j = rng.randrange(m - 1)
        if j >= i:
            j += 1
        shared = len(edge_sets[i] & edge_sets[j])
        total_diff += 1.0 - (shared / n)

    return total_diff / pairs


class Tracker:
    def __init__(self, D, max_evals):
        self.D = D
        self.n = len(D)
        self.max_evals = max_evals
        self.evals = 0
        self.evals_to_best = 0
        self.ls_evals = 0
        self.best_len = float("inf")
        self.best_tour = None
        self.history = []

    @property
    def done(self):
        return self.evals >= self.max_evals

    def evaluate(self, tour):
        length = tour_length(tour, self.D)
        self.evals += 1
        if length < self.best_len - 1e-12:
            self.best_len = length
            self.best_tour = list(tour)
            self.evals_to_best = self.evals
        return length

    def add_ls_evals(self, k):
        self.ls_evals += int(k)

    def log(self, mean_len=None, diversity=None):
        self.history.append((self.evals, self.best_len, mean_len, diversity))

    def result(self, params=None):
        rotated = None
        if self.best_tour is not None:
            if 0 in self.best_tour:
                idx = self.best_tour.index(0)
                rotated = self.best_tour[idx:] + self.best_tour[:idx]
            else:
                rotated = list(self.best_tour)

        return {
            "best_len": self.best_len,
            "best_tour": rotated,
            "evals": self.evals,
            "evals_to_best": self.evals_to_best,
            "ls_evals": self.ls_evals,
            "history": list(self.history),
            "params": dict(params) if params is not None else {},
        }