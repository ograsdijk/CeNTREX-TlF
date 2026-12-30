"""Smoke-test an installed wheel with python -I in a fresh virtual environment."""

import argparse
import importlib.metadata as meta
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import sympy as sp

import centrex_tlf as pkg
from centrex_tlf import centrex_tlf_rust as native
from centrex_tlf import lindblad as lb

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("version", help="Expected installed version")
args = parser.parse_args()
if not __debug__:
    raise RuntimeError("Smoke checks require assertions enabled")
for m in [pkg, native]:
    assert Path(m.__file__).resolve().is_relative_to(Path(sys.prefix).resolve()), m
assert meta.version("centrex-tlf") == args.version
a = sp.Symbol("a", real=True)
h = sp.zeros(6)
h[0, 1] = h[1, 0] = a
c = np.zeros((1, 6, 6), complex)
c[0, 3, 1] = 0.4
p = lb.prepare_lindblad_problem(SimpleNamespace(H_symbolic=h, C_array=c), {"a": 1.5})
y = np.diag([1.0, 0, 0, 0, 0, 0]).astype(complex)
for solver in ["dopri5", "tsit5"]:
    opt = dict(
        solver=solver,
        saveat=[0.0, 0.25, 1.0],
        dt=0.01,
        collect_stats=True,
        reltol=1e-9,
        abstol=1e-11,
    )
    r = lb.solve_lindblad(p, y, (0.0, 1.0), **opt)
    assert r.solver_stats["reduced_trajectories"] == int(p.resolved_cpu_kernel == "avx2_fma")
    np.testing.assert_allclose(
        r.packed_y,
        lb.solve_lindblad(p, y, (0.0, 1.0), density_reduction="off", **opt).packed_y,
        atol=1e-11,
    )
    assert r.packed_y[-1, 3] > 0
    np.testing.assert_allclose(r.packed_y[:, :6].sum(axis=1), 1.0, rtol=0.0, atol=1e-12)
    early = lb.solve_lindblad(
        p, y, (0.0, 1e-7), solver=solver, save_start=False, saveat=[1e-9, 1e-7]
    )
    np.testing.assert_array_equal(early.t, [1e-9, 1e-7])
    if p.resolved_cpu_kernel != "avx2_fma":
        continue
    z = lb.solve_lindblad_batch(
        p, np.stack([y] * 5), (0.0, 1.0), simd_lanes=4, output="full", output_when="saveat", **opt
    )
    np.testing.assert_allclose(z.values, np.stack([r.packed_y] * 5), rtol=1e-8, atol=1e-10)
    reduced = lb.solve_lindblad_batch(
        p,
        np.stack([y] * 5),
        (0.0, 1.0),
        simd_lanes=4,
        density_reduction="on",
        output="full",
        output_when="saveat",
        **opt,
    )
    assert reduced.solver_stats["reduced_trajectories"] == 5
    np.testing.assert_allclose(reduced.values, z.values, rtol=1e-11, atol=1e-12)
q = lb.grid_scan(
    p,
    None,
    (0.0, 1.0),
    rho0_batch=np.stack([y] * 2),
    scan={"a": [1.5, 1.1, 1.5]},
    solver="dense_eig",
    output="populations",
    parallel=False,
    collect_stats=True,
)
np.testing.assert_allclose(q.values[0].reshape(-1), r.packed_y[-1, :6], atol=1e-8)
# The slower Python path would give the same numbers, so check which one ran.
assert q.solver_stats["backend"] == "rust"
print(sys.version.split()[0], meta.version("centrex-tlf"), native.__file__, "passed")
