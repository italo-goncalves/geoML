# geoML - machine learning models for geospatial data
# Copyright (C) 2026  Ítalo Gomes Gonçalves
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License
# along with this program.  If not, see <https://www.gnu.org/licenses/>.
"""The expected Gaussian kernel at an input read through a wide Linear.

A GP output f ~ N(m, v) read by Linear(width W) gives the columns x = a f,
covariance v a a^T (rank one); the quadrature and the expected kernel take
each column independent, covariance diag(v a^2). For the Gaussian kernel
at unit range both expectations are closed:
E k(x, z) = |I + S|^-1/2 exp(-1/2 (mu - z)^T (I + S)^-1 (mu - z)).
Reported: the largest absolute error over inducing points z around the
mean, per width and latent variance, weights a drawn as the Linear's prior
(standard normal), 200 draws each."""
import numpy as np

def expected(mu, S, z):
    A = np.eye(len(mu)) + S
    d = z - mu
    q = np.einsum("ij,jk,ik->i", d, np.linalg.inv(A), d)
    return np.exp(-0.5 * q) / np.sqrt(np.linalg.det(A))

rng = np.random.default_rng(0)
print("%6s %6s %12s %12s" % ("width", "var", "max error", "mean error"))
for width in (1, 2, 4, 8):
    for v in (0.01, 0.1, 0.5):
        worst, mean = 0.0, []
        for _ in range(200):
            a = rng.normal(size=width)
            mu = rng.normal(size=width)
            z = mu + rng.normal(size=(64, width)) * 1.0
            full = expected(mu, v * np.outer(a, a), z)
            diag = expected(mu, np.diag(v * a ** 2), z)
            err = np.abs(full - diag)
            worst = max(worst, err.max())
            mean.append(err.mean())
        print("%6d %6.2f %12.4f %12.4f" % (width, v, worst, np.mean(mean)), flush=True)
