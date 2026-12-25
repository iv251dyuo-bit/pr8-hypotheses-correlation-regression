import math
import random


def norm_cdf(x):
    return 0.5 * math.erfc(-x / math.sqrt(2.0))


def block1_chi2_normality():
    edges = [60, 75, 90, 105, 120, 135, 150, 165, 180]
    obs = [8, 22, 44, 52, 40, 20, 10, 4]
    n = sum(obs)
    mu, sigma = 112.5, 21.4
    expected = [n * (norm_cdf((edges[i + 1] - mu) / sigma) - norm_cdf((edges[i] - mu) / sigma)) for i in range(len(obs))]
    chi2_obs = sum(((o - e) ** 2) / e for o, e in zip(obs, expected))
    return chi2_obs, 5, expected


def block2_ab_redis():
    n1, m1, s1 = 50, 45.2, 8.1
    n2, m2, s2 = 50, 38.6, 7.4
    sp2 = ((n1 - 1) * s1**2 + (n2 - 1) * s2**2) / (n1 + n2 - 2)
    t_stat = (m1 - m2) / math.sqrt(sp2 * (1.0 / n1 + 1.0 / n2))
    d = (m1 - m2) / math.sqrt(sp2)
    return t_stat, d


def block3_ols_anova(n=100, seed=42):
    rng = random.Random(seed)
    x1 = [rng.uniform(20.0, 90.0) for _ in range(n)]
    x2 = [rng.uniform(5.0, 50.0) for _ in range(n)]
    y = [10.0 + 0.5 * a + 1.2 * b + rng.gauss(0.0, 4.0) for a, b in zip(x1, x2)]
    X = [[1.0, x1[i], x2[i]] for i in range(n)]
    XtX = [[sum(X[k][i] * X[k][j] for k in range(n)) for j in range(3)] for i in range(3)]
    Xty = [sum(X[k][i] * y[k] for k in range(n)) for i in range(3)]
    M = [row[:] + [val] for row, val in zip(XtX, Xty)]
    for i in range(3):
        piv = max(range(i, 3), key=lambda r: abs(M[r][i]))
        M[i], M[piv] = M[piv], M[i]
        for r in range(i + 1, 3):
            f = M[r][i] / M[i][i]
            for c in range(i, 4):
                M[r][c] -= f * M[i][c]
    beta = [0.0] * 3
    for i in range(2, -1, -1):
        beta[i] = (M[i][3] - sum(M[i][c] * beta[c] for c in range(i + 1, 3))) / M[i][i]
    y_hat = [beta[0] + beta[1] * x1[i] + beta[2] * x2[i] for i in range(n)]
    y_mean = sum(y) / n
    ssr = sum((yh - y_mean) ** 2 for yh in y_hat)
    sse = sum((yi - yh) ** 2 for yi, yh in zip(y, y_hat))
    sst = sum((yi - y_mean) ** 2 for yi in y)
    r2 = 1.0 - sse / sst
    r2_adj = 1.0 - (1.0 - r2) * (n - 1) / (n - 3)
    f_stat = (ssr / 2.0) / (sse / (n - 3))
    return beta, r2, r2_adj, f_stat


if __name__ == "__main__":
    print("Block 1 chi2:", block1_chi2_normality()[0])
    print("Block 2 A/B:", block2_ab_redis())
    print("Block 3 OLS/ANOVA:", block3_ols_anova())
