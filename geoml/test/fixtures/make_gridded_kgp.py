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
# MERCHANTABILITY or FITNESS FOR a PARTICULAR PURPOSE.  See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License
# along with this program.  If not, see <https://www.gnu.org/licenses/>.

"""Writes `gridded_kgp.npz`: inputs and outputs of the Kronecker GP research
prototype (`kgp`, NumPy, float64), the oracle `test_gridded_operators.py`
and `test_krylov.py` compare the TensorFlow port with.

Not a test, and not runnable in CI: it imports the prototype from the
research project, read-only, with the research environment's Python:

    <research python> geoml/test/fixtures/make_gridded_kgp.py <path to kgp's parent>

The archive records a SHA-256 of the prototype's sources, so a fixture can
be traced to the code that wrote it.
"""

import datetime
import hashlib
import os
import sys

import numpy as np

EXPERIMENTS = sys.argv[1]
sys.path.insert(0, EXPERIMENTS)

from kgp import grid as kgrid  # noqa: E402
from kgp import interp as kinterp  # noqa: E402
from kgp import kernels as kkernels  # noqa: E402
from kgp import linalg as klinalg  # noqa: E402
from kgp import likelihoods as klik  # noqa: E402
from kgp import node as knode  # noqa: E402

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                   "gridded_kgp.npz")


def sources_hash():
    folder = os.path.join(EXPERIMENTS, "kgp")
    digest = hashlib.sha256()
    for name in sorted(os.listdir(folder)):
        if name.endswith(".py"):
            with open(os.path.join(folder, name), "rb") as f:
                digest.update(name.encode() + f.read())
    return digest.hexdigest()


def spd_matrix(rng, n, condition):
    # a random orthogonal basis and log-spaced eigenvalues
    q, _ = np.linalg.qr(rng.standard_normal((n, n)))
    return (q * np.geomspace(1.0, condition, n)) @ q.T


def test_vector(n):
    # the vectors the prior is applied to, rebuilt by the tests rather
    # than stored: two columns of a deterministic, non-smooth sequence
    i = np.arange(n)[:, None]
    return np.sin(0.37 * i + 1.3 * np.arange(2)[None, :])         + np.cos(0.11 * i ** 2)


out = {"kgp_sha256": np.array(sources_hash()),
       "written": np.array(datetime.date.today().isoformat())}

# --- grids, interpolation and priors --------------------------------------
cases = {
    "2d": dict(lower=[0.0, 0.0], upper=[10.0, 6.0], spacing=[0.5, 0.4],
               n=40, ranges=[2.0, 3.0], kernels=["gaussian", "matern32"]),
    "3d": dict(lower=[0.0, 0.0, 0.0], upper=[2.0, 1.5, 1.0],
               spacing=[0.5, 0.5, 0.5], n=30, ranges=[1.5, 2.0, 1.2],
               kernels=["matern52", "exponential"]),
}
amplitude = 1.5
rng = np.random.default_rng(20261023)
for name, c in cases.items():
    grid = kgrid.Grid.from_extent(c["lower"], c["upper"], c["spacing"])
    x = rng.uniform(c["lower"], c["upper"], (c["n"], len(c["lower"])))
    x[0] = c["lower"]          # a location on the box's corner
    interp = kinterp.from_grid(grid, x)
    out[name + "/origin"] = grid.origin
    out[name + "/shape"] = np.array(grid.shape)
    out[name + "/x"] = x
    out[name + "/index"] = interp.idx
    out[name + "/weight"] = interp.val
    v = test_vector(grid.U)
    for kernel in c["kernels"]:
        prior = kkernels.GridPrior(grid, kernel, c["ranges"], amplitude)
        key = name + "/" + kernel
        out[key + "/matvec"] = prior.matvec(v)
        out[key + "/sqrt_matvec"] = prior.sqrt_matvec(
            test_vector(prior.latent_dim))
        out[key + "/quadratic_form"] = prior.row_quadform(interp)
        out[key + "/residual"] = prior.residual(interp)[0]

# --- Krylov methods and the preconditioner ---------------------------------
n = 60
a = spd_matrix(rng, n, 1e4)
b = rng.standard_normal((n, 3))
# CG on a condition number of 1e4 needs more than n = 60 iterations
x, info = klinalg.cg(lambda m: a @ m, b, tol=1e-10, maxiter=1000)
assert info.converged.all()
out["krylov/a"] = a
out["krylov/b"] = b
out["krylov/cg_x"] = x

start = rng.standard_normal((n, 4))
res = klinalg.lanczos_batch(lambda m: a @ m, start, 20)
out["krylov/start"] = start
out["krylov/lanczos_alpha"] = res.alpha
out["krylov/lanczos_beta"] = res.beta
out["krylov/lanczos_basis"] = res.Q

probes = klinalg.rademacher_probes(rng, n, 8)
slq = klinalg.slq_logdet(lambda m: a @ m, n, probes, 25)
out["krylov/probes"] = probes
out["krylov/slq_per_probe"] = slq.per_probe

points = rng.uniform(0.0, 4.0, (n, 2))
distance = np.sqrt(((points[:, None] - points[None]) ** 2).sum(-1))
k = np.exp(-3.0 * distance ** 2)
chol = klinalg.dense_pivoted_cholesky(k, 15)
pre = klinalg.make_precond(chol.F, 0.1)
out["preconditioner/k"] = k
out["preconditioner/factor"] = chol.F
out["preconditioner/pivots"] = chol.pivots
out["preconditioner/residual_trace"] = np.array(chol.resid_trace)
out["preconditioner/logdet"] = np.array(pre.logdet)
out["preconditioner/solve"] = klinalg.precond_solve(pre, b)
k_noisy = k + 0.1 * np.eye(n)
xi_r = rng.standard_normal((chol.rank, 6))
xi_n = rng.standard_normal((n, 6))
probes = klinalg.precond_sample(pre, xi_r, xi_n)
slq = klinalg.slq_logdet_precond(lambda m: k_noisy @ m, pre, probes, 10)
out["preconditioner/probes"] = probes
out["preconditioner/slq_per_probe"] = slq.per_probe

# --- the Gaussian marginal likelihood, the residual collapsed --------------
grid = kgrid.Grid.from_extent([0.0, 0.0], [10.0, 6.0], [0.5, 0.4])
x = rng.uniform([0.0, 0.0], [10.0, 6.0], (300, 2))
y = np.sin(x[:, 0] / 2.0) + 0.5 * np.cos(x[:, 1])     + 0.2 * rng.standard_normal(300)
data = knode.make_data(grid, x, y)
nd = knode.make_node(grid, data, klik.Gaussian(0.05), kernel="matern32",
                     ranges=[2.0, 3.0], amplitude=1.5, prior_mean=0.3)
objective = knode.gaussian_marginal(nd, data, knode.SolveConfig())
out["marginal/x"] = x
out["marginal/y"] = y
out["marginal/value"] = np.array(objective.value)
out["marginal/logdet"] = np.array(objective.logdet)
out["marginal/quadratic"] = np.array(objective.quad)

np.savez_compressed(OUT, **out)
print("wrote", OUT, "from kgp", out["kgp_sha256"])
