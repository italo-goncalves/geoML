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
"""How far a reader's whitened prior is from standard, exactly.

With Phi the node's features at its inducing points, G the Cholesky of
Phi Phi^T + 1e-9 I and W = G^-1 Phi Phi^T G^-T, the prior draw at the
inducing points f(Z) = L G^-1 Phi w has covariance L W L^T where K is
promised, and the inducing values' draw K R G^-1 Phi w has K R W R^T K
where K R R^T K is. Points: m in 2-D, none closer than `gap` ranges
(Poisson-disc), Matern32 at range 1, as at the folded section (357, 0.15).
"""
import numpy as np, tensorflow as tf
import geoml
from scipy.spatial import cKDTree

def disc(m, gap, rng):
    pts = []
    side = np.sqrt(m) * gap * 1.6
    while len(pts) < m:
        p = rng.uniform(0, side, 2)
        if not pts or cKDTree(pts).query(p)[0] >= gap:
            pts.append(p)
    return np.array(pts)

rng = np.random.default_rng(0)
seed = tf.constant([1234, 0], tf.int64)
print("%5s %5s %10s %6s %10s %10s %10s" % ("m", "gap", "eig<1e-9", "minW", "|LWL-K|/|K|", "max diag", "|xcov|"))
for m, gap in ((100, 0.5), (357, 0.3), (357, 0.15), (600, 0.15)):
    z = disc(m, gap, rng)
    node = geoml.latent.BasicGP(geoml.latent.BasicInput(geoml.data.PointData.from_array(z)),
                                size=1, kernel=geoml.kernels.Matern32())
    node.parameters["ranges"].set_value(np.ones_like(node.parameters["ranges"].get_value()))
    basis = node._feature_basis(2, seed, node._feature_count())
    phi = node._features(tf.constant(z), basis)
    w_ = node._whitened_prior(phi).numpy()
    W = w_ @ w_.T
    gram = (phi @ tf.transpose(phi)).numpy()
    K = node.kernel.kernelize(tf.constant(
        np.sqrt(((z[:, None] - z[None]) ** 2).sum(-1)))).numpy()
    L = np.linalg.cholesky(K + 1e-9 * np.eye(m))
    C = L @ W @ L.T
    rel = np.linalg.norm(C - K) / np.linalg.norm(K)
    # covariance between distinct inducing points, drawn against promised
    off = ~np.eye(m, dtype=bool)
    xcov = np.max(np.abs(C - K)[off])
    print("%5d %5.2f %10d %6.2f %10.3f %10.3f %10.3f" % (
        m, gap, int(np.sum(np.linalg.eigvalsh(gram) < 1e-9)), np.min(np.diag(W)),
        rel, np.max(np.abs(np.diag(C) - np.diag(K))), xcov), flush=True)
