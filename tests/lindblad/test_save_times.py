"""An explicit sample near the start is still an interior point."""

from types import SimpleNamespace

import numpy as np
import pytest
import sympy as sp

from centrex_tlf import lindblad as lb

pytest.importorskip("centrex_tlf.centrex_tlf_rust")


@pytest.fixture(scope="module")
def prepared():
    a = sp.Symbol("a", real=True)
    c = np.zeros((1, 2, 2), complex)
    c[0, 0, 1] = 0.4
    system = SimpleNamespace(H_symbolic=sp.Matrix([[0, a], [a, 0]]), C_array=c)
    return lb.prepare_lindblad_problem(system, {"a": 1e6})


@pytest.mark.parametrize("solver", ["dopri5", "tsit5", "dop853"])
@pytest.mark.parametrize("start", [0.0, 0.25])
@pytest.mark.parametrize("first_ns", [0, 1, 20])
@pytest.mark.parametrize("kind", ["single", "batch", "grid"])
def test_save_start_false(prepared, solver, start, first_ns, kind):
    rho = np.diag([1.0, 0.0]).astype(complex)
    end = start + 100e-9
    times = [start + first_ns * 1e-9, end]
    opt = dict(
        solver=solver, output="populations", output_when="saveat", save_start=False, saveat=times
    )
    if kind == "single":
        r = lb.solve_lindblad(prepared, rho, (start, end), **opt)
    elif kind == "batch":
        r = lb.solve_lindblad_batch(prepared, rho[None], (start, end), **opt)
    else:
        r = lb.grid_scan(prepared, rho, (start, end), scan={"a": [1e6]}, **opt)
    np.testing.assert_array_equal(r.t, times if first_ns else [end])
