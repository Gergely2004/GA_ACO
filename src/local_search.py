def two_opt(t, D):
    tour = list(t)
    n = len(tour)
    ls_evals = 0
    if n < 4:
        return tour, ls_evals

    improved = True
    while improved:
        improved = False
        for i in range(n - 2):
            a = tour[i]
            b = tour[i + 1]
            d_ab = D[a][b]
            j_end = n - 1 if i == 0 else n
            for j in range(i + 2, j_end):
                c = tour[j]
                d = tour[(j + 1) % n]
                ls_evals += 1
                delta = D[a][c] + D[b][d] - d_ab - D[c][d]
                if delta < -1e-9:
                    tour[i + 1 : j + 1] = reversed(tour[i + 1 : j + 1])
                    improved = True
                    break
            if improved:
                break

    return tour, ls_evals