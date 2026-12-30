"""Compare two isolated CeNTREX-TlF package roots, alternating paired CPU runs."""

import json
import multiprocessing as mp
import os
import sys
import time
import traceback
from pathlib import Path

import numpy as np


# Use one interpreter per extension. The parent serializes all timed work.
def p2():
    import numpy as np

    from centrex_tlf import couplings, lindblad, states, transitions
    from centrex_tlf.couplings.polarization import Polarization
    from centrex_tlf.utils import population
    from centrex_tlf.utils.rabi import power_to_rabi_rectangular_beam

    transition = transitions.P2_F1_3o2_F1
    E_FIELD, B_FIELD = np.array([0.0, 0.0, 200.0]), np.array([0.0, 0.0, 1e-5])

    # 1. Reference ("main") states: fix the detuning origin and the power->Rabi normalization.
    ground_main = 1 * next(
        iter(
            states.generate_coupled_states_X(
                states.QuantumSelector(
                    electronic=states.ElectronicState.X,
                    J=2,
                    F1=5 / 2,
                    F=2,
                    mF=0,
                    P=transition.P_ground,
                )
            )
        )
    )
    excited_main = 1 * next(
        iter(
            states.generate_coupled_states_B(
                states.QuantumSelector(
                    electronic=states.ElectronicState.B,
                    J=transition.J_excited,
                    F1=transition.F1_excited,
                    F=transition.F_excited,
                    mF=1,
                    P=transition.P_excited,
                )
            )
        )
    )

    # 2. Polarization -> transition selector.
    pol = Polarization(np.array([1.0, 0.0, 0.0], dtype=np.complex128), name="X")
    selectors = couplings.generate_transition_selectors(
        transitions=[transition],
        polarizations=[[pol]],
        ground_mains=[ground_main],
        excited_mains=[excited_main],
    )

    # 3. Build the OBE system.
    system = lindblad.generate_OBE_system_transitions(
        [transition],
        selectors,
        qn_compact=True,
        E=E_FIELD,
        B=B_FIELD,
        retain_opposite_parity_levels=True,
        normalize_pol=True,
        Jmax_X=4,
        Jmax_B=4,
    )

    # 4. Bind runtime parameters. This loop is the least obvious part: every free symbol in
    #    H_symbolic must be bound or registered, or preparation fails.
    params = lindblad.LindbladParameters()
    rabi = params.real("rabi", 0.0)
    detuning = params.real("detuning", 0.0)
    for symbol in system.H_symbolic.free_symbols:
        if symbol in system.coupling_symbols:
            params.bind(symbol, rabi, finalize=False)  # Rabi rate of the main coupling
        elif str(symbol) == str(selectors[0].δ):
            params.bind(symbol, detuning, finalize=False)  # laser detuning
        else:
            params.real(str(symbol), 0.0)
    for group in system.polarization_symbols:  # amplitude of each field component
        for symbol in group if isinstance(group, list | tuple) else [group]:
            params.bind(symbol, 1.0, finalize=False)
    params._finalize()

    prepared = lindblad.prepare_lindblad_problem(
        system, params, backend="rust", hamiltonian_representation="decomposed"
    )

    # 5. Initial density matrix, by quantum-number label.
    selectors_rho0 = [
        states.QuantumSelector(J=2, F1=5 / 2, F=2, mF=0),
        states.QuantumSelector(J=2, F1=5 / 2, F=3, mF=0),
    ]
    groups = [np.asarray(s.get_indices(system.QN), dtype=int).ravel() for s in selectors_rho0]
    weights = np.concatenate(
        [np.full(g.size, w / g.size) for g, w in zip(groups, [2 / 3, 1 / 3], strict=False)]
    )
    rho0 = population.generate_uniform_population_state_indices(
        np.concatenate(groups), len(system.QN), weights=weights
    )

    # 6. Scan. Power -> Rabi uses this build's own main_coupling.
    rabi_value = power_to_rabi_rectangular_beam(
        60e-3, abs(system.couplings[0].main_coupling), 0.02, 0.02
    )
    return prepared, rho0, rabi_value


def adapt_cleanup(f, lindblad):
    """Rebuild frozen segments from the external engine's current pass geometry."""
    import copy
    from itertools import pairwise

    import sympy as sp

    centers = np.asarray(f.parameters.base_parameters["xlocs"]).real
    pitch = np.diff(centers).mean()
    offset = centers[0] - pitch / 2
    start, stop = f.span
    switches = np.arange(0.0, stop, 1e-6)
    changes = (offset + pitch * np.arange(len(centers) + 1)) / 184.0
    f.boundaries = tuple(sorted({t for t in [*switches, *changes] if start < t < stop}))
    f.overrides = []
    delta = next(s for s in f.system.H_symbolic.free_symbols if str(s).startswith("δ"))
    px, pz = f.system.polarization_symbols[0]
    for left, right in pairwise([start, *f.boundaries, stop]):
        params = copy.deepcopy(f.parameters)
        params.base_parameters["ylocs"] = tuple(
            map(complex, 0.003 * np.sin(np.arange(len(centers))))
        )
        mid = (left + right) / 2
        gate = float(np.sin(2 * np.pi * 0.5e6 * mid) >= 0)
        sign = float(lindblad.alternating_sign(184 * mid, offset, pitch))
        params.bind(px, 1 - gate, finalize=False)
        params.bind(pz, gate, finalize=False)
        params.bind(
            delta,
            sp.Symbol("detuning_rad_s", real=True) + sp.Symbol("doppler_rad_s", real=True) * sign,
            finalize=False,
        )
        params._finalize()
        f.overrides.append(params)


def worker(conn, version):
    sys.path[:0] = [str(version), str(Path(__file__).resolve().parents[1])]
    from centrex_tlf import centrex_tlf_rust as native
    from centrex_tlf import lindblad

    if not Path(native.__file__).resolve().is_relative_to(version):
        raise RuntimeError(f"Wrong native module {native.__file__} for {version}")

    def fixture(name):
        import run_method_selection as m

        if name.startswith("r3"):
            import cross_system_fixtures as c

            f = c.build_fixture(name)
            return m.Fixture(
                name, f.system, f.prepared.parameters, f.rho0, f.spec.t_span, {}, 0
            ), f.prepared
        f = m.build_fixture(name)
        if name == "state_cleanup_1":
            adapt_cleanup(f, lindblad)
        p = m.prepare(
            f,
            m.Candidate(
                "rust", "dopri5", preparation=dict(hamiltonian_representation="decomposed")
            ),
        )
        return f, p

    names = [
        "r0",
        "r2_static",
        "r2_eom",
        "r3_f1_7o2_f4",
        "r3_f1_9o2_f4",
        "rc",
        "cu1",
        "state_cleanup_1",
    ]

    from centrex_tlf import states
    from centrex_tlf import transitions as t

    print(version, native.__file__, file=sys.stderr, flush=True)

    def tasks():
        if "micro" in wanted:
            g = t.build_optical_field_grid(8, 300)
            q = states.generate_coupled_states_X(states.QuantumSelector(J=list(range(9))))
            sel = states.QuantumSelector(
                J=list(range(2, 7)), F=list(range(2, 8)), mF=list(range(-3, 4))
            )
            yield (
                "components",
                lambda: np.array([x.frequency_Hz for x in g.components(t.P2_F1_3o2_F1, 171.6)]),
                12,
            )
            yield "selector", lambda: sel.get_indices(q), 50
        if wanted.intersection([*names, "setup"]):
            import run_method_selection as m
        if "setup" in wanted:
            for name in ["r0", "r2_static", "r2_eom"]:

                def setup(name=name):
                    f = m.build_fixture(name)
                    return f.rho0

                yield "setup-" + name, setup, 1
        if "two" in wanted:
            import bench_batch_worker_reuse as b

            system = b.make_two_level_system()
            slots = [str(x) for x in system.coupling_symbols]
            p = b.prepare_lindblad_problem(
                system,
                dict(zip(slots, [0.6, 0.0], strict=False)),
                backend="rust",
                hamiltonian_representation="decomposed",
            )
            rows = np.array(
                [(o, d) for o in np.linspace(0.25, 1.25, 40) for d in np.linspace(-0.4, 0.4, 30)]
            )
            for th in (1, 4, 8):
                yield (
                    "two-" + str(th),
                    lambda th=th: lindblad.parameter_scan(
                        p,
                        np.diag([1.0, 0.0]),
                        b.T_SPAN,
                        parameter_slots=slots,
                        parameter_batch=rows,
                        threads=th,
                        **b.COMMON,
                    ).values,
                    2,
                )
        if "p2" in wanted:
            p, initial, rabi_value = p2()
            for n, duration, count in [(4096, 2e-9, 1), (512, 20e-9, 801), (32, 1e-6, 1)]:
                rows = np.column_stack((np.linspace(-1e6, 1e6, n), np.full(n, rabi_value)))
                opts = (
                    dict(output_when="saveat", saveat=np.linspace(0, duration, count))
                    if count > 1
                    else {}
                )
                yield (
                    "p2-" + str(n),
                    lambda duration=duration, rows=rows, opts=opts: lindblad.parameter_scan(
                        p,
                        initial,
                        (0.0, duration),
                        parameter_slots=["detuning", "rabi"],
                        parameter_batch=rows,
                        threads=4,
                        dt=2e-9,
                        **opts,
                    ).values,
                    1,
                )
        if "transit" in wanted:
            import bench_q1_r2_rhs_kernel_full_scans as scans

            for name, build in [("q1", scans.prepare_q1), ("r2", scans.prepare_r2)]:
                model = build(True, qn_compact=True)
                axis = np.asarray(model["detuning_mhz"])
                det = axis[np.linspace(0, len(axis) - 1, 4, dtype=int)]
                print(
                    name,
                    "transit",
                    model["t_end"],
                    len(model["saveat"]),
                    det,
                    file=sys.stderr,
                    flush=True,
                )
                yield (
                    name + "-transit",
                    lambda model=model, det=det: lindblad.grid_scan(
                        model["prepared"],
                        model["rho0"],
                        (0.0, model["t_end"]),
                        scan={model["scan_symbol"]: 2 * np.pi * 1e6 * det},
                        solver="dopri5",
                        output="photon_integral",
                        output_when="saveat",
                        integral_weights=model["weights"],
                        saveat=model["saveat"],
                        dt=2e-9,
                        reltol=1e-7,
                        abstol=1e-9,
                        parallel=True,
                        threads=4,
                        maxiters=5000000,
                    ).values,
                    1,
                )
        if "q1" in wanted:
            import bench_q1_r2_rhs_kernel_full_scans as q1

            model = q1.prepare_q1(True, qn_compact=True)
            yield (
                "q1",
                lambda: lindblad.parameter_scan(
                    model["prepared"],
                    model["rho0"],
                    (0.0, 1e-6),
                    parameter_slots=[model["scan_symbol"]],
                    parameter_batch=np.linspace(-1e6, 1e6, 32)[:, None],
                    threads=4,
                    dt=2e-9,
                    output="photon_integral",
                    integral_weights=model["weights"],
                ).values,
                1,
            )
        for name in names:
            if name not in wanted:
                continue
            f, p = fixture(name)
            plan = p[0] if isinstance(p, list) else p
            n = 8 if name == "rc" else 32
            data = f.initial_states if f.initial_states is not None else f.rho0[None]
            packed = plan.layout.pack_batch(data[np.arange(n) % len(data)])
            times = np.linspace(*f.span, 11)

            def run(solver, endpoint=True, threads=4, f=f, p=p, packed=packed, times=times):
                return m.batch_solve(
                    f,
                    p,
                    packed if endpoint else packed[:1],
                    times,
                    solver=solver,
                    mode=None,
                    threads=threads,
                    dt=2e-9,
                    abstol=1e-9,
                    reltol=1e-7,
                    endpoint=endpoint,
                )

            if name == "rc" and "scaling" in wanted:
                for th in [1, 8]:
                    yield "rc-dopri5-threads-" + str(th), lambda th=th: run("dopri5", threads=th), 1
            for solver in ["dopri5", "tsit5"]:
                yield name + "-" + solver + "-density", lambda solver=solver: run(solver, False), 1
                yield name + "-" + solver, lambda solver=solver: run(solver), 1

    try:
        wanted = set(conn.recv())
        for label, func, loops in tasks():
            v = func()
            conn.send((label, np.asarray(v)))
            while conn.recv():
                start = time.perf_counter()
                for _ in range(loops):
                    func()
                conn.send((time.perf_counter() - start) * 1000 / loops)
        conn.send(None)
    except Exception:
        traceback.print_exc()
        conn.send(("error", None))


if __name__ == "__main__":
    os.environ["PYTHONHASHSEED"] = "0"
    procs = []
    pipes = []
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument(
        "cases",
        nargs="+",
        choices=[
            "micro",
            "setup",
            "two",
            "p2",
            "q1",
            "transit",
            "scaling",
            "r0",
            "r2_static",
            "r2_eom",
            "r3_f1_7o2_f4",
            "r3_f1_9o2_f4",
            "rc",
            "cu1",
            "state_cleanup_1",
        ],
    )
    parser.add_argument("--repeats", type=int, default=10)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("repeats must be positive")
    for key in ["OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"]:
        os.environ[key] = "1"
    for variant in (args.baseline.resolve(), args.candidate.resolve()):
        a, b = mp.Pipe()
        proc = mp.Process(target=worker, args=(b, variant))
        proc.start()
        b.close()
        procs.append(proc)
        pipes.append(a)
    try:
        for a in pipes:
            a.send(args.cases)
        while True:
            pair = [a.recv() for a in pipes]
            if pair == [None, None]:
                break
            (key, x), (k, y) = pair
            if key != k or key == "error":
                raise RuntimeError((key, k))
            err = float(np.max(np.abs(x - y)))
            if not np.array_equal(x, y):
                raise ValueError((key, err))
            vals = [[], []]
            reps = 1 if key.endswith("-density") else args.repeats
            for rep in range(reps):
                for i in [0, 1] if rep % 2 == 0 else [1, 0]:
                    pipes[i].send(True)
                    vals[i].append(pipes[i].recv())
            print(
                json.dumps(
                    dict(
                        name=key,
                        error=err,
                        ms=vals,
                        median=np.median(vals, axis=1).tolist(),
                        ratio=np.median(np.divide(*vals)),
                    )
                ),
                flush=True,
            )
            for a in pipes:
                a.send(False)
    finally:
        for p in procs:
            p.join(1)
            if p.is_alive():
                p.terminate()
                p.join()
