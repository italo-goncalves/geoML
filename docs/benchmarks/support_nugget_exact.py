"""Stage 9 of `docs/support.md`: the nugget the data hold.

The linear-scale ground of `support_nugget.py` (``linear``) is Gaussian
throughout, so its exact marginal likelihood can be written down: each
row the weighted average of a smooth Gaussian-covariance field and a
nugget field over its support points (balls blurred as the model blurs
them), plus a measurement error. Maximized over the mean, the smooth
field's variance and range, the nugget and the error, it says what an
exact estimator recovers from these 400 rows, against which the
variational model's nugget is read.

A second mode puts the same five numbers to Titsias's collapsed bound on
80 inducing points (k-means of the centres, as the model takes them), with
the nugget on each row alone as the model's likelihood takes it: the best
any Gaussian variational family reaches with those inducing points. A
third, ``diagonal``, is the exact likelihood with the nugget on each row
alone.

Usage:  python docs/benchmarks/support_nugget_exact.py [seed]
            [exact|diagonal|titsias]
"""
import os
import sys

import numpy as np
from scipy import optimize

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import support_gate as gate  # noqa: E402
import support_nugget as sn  # noqa: E402


def row_covariance(points, weights, extents, length):
    """``[n, n]``: the averaged Gaussian kernel of length `length` between
    rows, each point a ball of variance `extents`."""
    n, m, d = points.shape
    x = points.reshape(-1, d)
    e = extents.reshape(-1)
    scale = length ** 2 + e[:, None] + e[None, :]
    dist = np.sum((x[:, None] - x[None]) ** 2, -1)
    k = (length ** 2 / scale) ** (d / 2) * np.exp(-dist / (2 * scale))
    w = weights.reshape(-1)
    k = k * w[:, None] * w[None, :]
    return k.reshape(n, m, n, m).sum(axis=(1, 3))


def cross_covariance(inducing, points, weights, extents, length):
    """``[k, n]``: the averaged kernel between inducing points and rows."""
    n, m, d = points.shape
    x = points.reshape(-1, d)
    scale = length ** 2 + extents.reshape(-1)[None, :]
    dist = np.sum((inducing[:, None] - x[None]) ** 2, -1)
    k = (length ** 2 / scale) ** (d / 2) * np.exp(-dist / (2 * scale))
    k = k * weights.reshape(-1)[None, :]
    return k.reshape(len(inducing), n, m).sum(axis=2)


def main():
    seed = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    mode = sys.argv[2] if len(sys.argv) > 2 else "exact"
    centres, (offsets, weights, extents), y, _, _, _ = sn.data(
        seed, linear=True)
    points = centres[:, None, :] + offsets
    nugget_cov = row_covariance(points, weights, extents, gate.NUGGET_RANGE)
    smooth_cache = {}

    def smooth(length):
        key = round(float(length), 6)
        if key not in smooth_cache:
            smooth_cache[key] = row_covariance(points, weights, extents,
                                               length)
        return smooth_cache[key]

    from sklearn.cluster import KMeans
    inducing = KMeans(80, n_init=4, random_state=0).fit(
        centres).cluster_centers_
    share = np.diag(nugget_cov)

    def negative(theta, fixed_nugget=None):
        mean, log_var, log_length, log_nugget, log_noise = theta
        nugget = np.exp(log_nugget) if fixed_nugget is None else fixed_nugget
        if mode in ("exact", "diagonal"):
            between = nugget_cov if mode == "exact" else np.diag(share)
            cov = np.exp(log_var) * smooth(np.exp(log_length)) \
                + nugget * between + np.exp(log_noise) * np.eye(len(y))
            chol = np.linalg.cholesky(cov)
            r = np.linalg.solve(chol, y - mean)
            return 0.5 * r @ r + np.sum(np.log(np.diag(chol)))
        length, var = np.exp(log_length), np.exp(log_var)
        diff = inducing[:, None] - inducing[None]
        kuu = var * np.exp(-np.sum(diff ** 2, -1) / (2 * length ** 2)) \
            + 1e-8 * np.eye(len(inducing))
        kun = var * cross_covariance(inducing, points, weights, extents,
                                     length)
        knn = var * np.diag(smooth(length))
        a = np.linalg.solve(np.linalg.cholesky(kuu), kun)
        q = a.T @ a
        noise = np.exp(log_noise) + nugget * share
        chol = np.linalg.cholesky(q + np.diag(noise))
        r = np.linalg.solve(chol, y - mean)
        trace = np.sum((knn - np.diag(q)) / noise)
        return 0.5 * r @ r + np.sum(np.log(np.diag(chol))) + 0.5 * trace

    true = np.array([0.0, 0.0, np.log(gate.RANGE), np.log(gate.NUGGET),
                     np.log(gate.ERROR ** 2)])
    fit = optimize.minimize(negative, true, method="Nelder-Mead",
                            options=dict(maxiter=3000, xatol=1e-4,
                                         fatol=1e-6))
    mean, log_var, log_length, log_nugget, log_noise = fit.x
    print(f"{mode} seed {seed}: planted nugget {gate.NUGGET}, error "
          f"{gate.ERROR ** 2}; fit nugget {np.exp(log_nugget):.4f}, "
          f"error {np.exp(log_noise):.4f}, smooth variance "
          f"{np.exp(log_var):.3f}, range {np.exp(log_length):.1f}, mean "
          f"{mean:.3f}; -log L {fit.fun:.2f} (at the truth "
          f"{negative(true):.2f})")
    for nugget in (0.1, 0.2, 0.3, 0.4, 0.5):
        profile = optimize.minimize(
            lambda t: negative(np.r_[t[:3], 0.0, t[3]], nugget),
            np.r_[fit.x[:3], fit.x[4]], method="Nelder-Mead",
            options=dict(maxiter=2000, xatol=1e-4, fatol=1e-6))
        print(f"  nugget fixed {nugget}: -log L {profile.fun:.2f}, error "
              f"{np.exp(profile.x[3]):.4f}")


if __name__ == "__main__":
    main()
