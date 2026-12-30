"""Paired local regression checks for full complex Lindblad trajectories.

Run from the repository root with the project Python. A second native build
can be compared without changing the installed package or its import path.
"""

import argparse
import contextlib
import hashlib
import json
import multiprocessing as mp
import os
import platform
import sys
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CASES = [
    "r0",
    "p2",
    "q1",
    "r2_static",
    "r2_eom",
    "r2_transit",
    "r3_f1_7o2_f4",
    "r3_f1_9o2_f4",
    "cu1",
    "state_cleanup_1",
    "rc",
]


def worker(pipe, package, mixtures, photons, reduce_simd):
    try:
        sys.path[:0] = [
            str(package),
            str(ROOT / "benchmarks"),
            str(ROOT / "benchmarks/batch_performance_042"),
        ]
        import numpy as np
        import paired
        import run_method_selection as m

        from centrex_tlf import centrex_tlf_rust as native
        from centrex_tlf import lindblad

        path = Path(native.__file__).resolve()
        if package.resolve() not in path.parents:
            raise RuntimeError(f"Unexpected native extension {path}")
        pipe.send(hashlib.sha256(path.read_bytes()).hexdigest())

        def fixture(name):
            if name.startswith("r3"):
                import cross_system_fixtures as c

                a = c.build_fixture(name)
                return m.Fixture(
                    name, a.system, a.prepared.parameters, a.rho0, a.spec.t_span, {}, 0
                ), a.prepared
            f = m.build_fixture(name)
            if name == "state_cleanup_1":
                paired.adapt_cleanup(f, lindblad)
            return f, m.prepare(
                f,
                m.Candidate(
                    "rust", "dopri5", preparation=dict(hamiltonian_representation="decomposed")
                ),
            )

        def case(name):
            if name in ["q1", "p2", "r2_transit"]:
                if name == "p2":
                    import copy

                    p, rho, rabi = paired.p2()
                    par = copy.deepcopy(p.parameters)
                    par.base_parameters["rabi"] = complex(rabi)
                    par._finalize()
                    p = lindblad.prepare_lindblad_problem(
                        p.obe_system, par, hamiltonian_representation="decomposed"
                    )
                else:
                    import bench_q1_r2_rhs_kernel_full_scans as sc

                    a = (sc.prepare_q1 if name == "q1" else sc.prepare_r2)(True, qn_compact=True)
                    p, rho = a["prepared"], a["rho0"]
                f = m.Fixture(name, p.obe_system, p.parameters, rho, (0.0, 1e-6), {}, 0)
            else:
                f, p = fixture(name)
            first = p[0] if isinstance(p, list) else p
            x = f.initial_states
            if x is None:
                x = f.rho0[None]
            y = first.layout.pack_batch(x)
            return f, p, first, y

        current = None
        while True:
            job = pipe.recv()
            if job is None:
                return
            name, count, solver, lanes, threads, verify = job
            if current != (name, count):
                f, p, first, y = case(name)
                rng = np.random.default_rng(43)
                rows = list(y[:count])
                while len(rows) < count:
                    rows.append(rng.dirichlet(np.ones(len(y))) @ y if len(y) > 1 else y[0])
                packed = np.stack(rows)
                if mixtures or photons:
                    rates = np.sum(np.abs(first.obe_system.C_array) ** 2, axis=(0, 1))
                    if rates.shape != (first.layout.n,) or not np.any(rates):
                        raise ValueError("Requires a fixture with population decay")
                    weights = [(int(i), float(rates[i])) for i in np.flatnonzero(rates)]
                    if mixtures:
                        ground = np.flatnonzero(rates == 0)
                        packed *= 0.85
                        packed[:, ground] += 0.15 * rng.dirichlet(np.ones(len(ground)), size=count)
                    if photons and isinstance(p, list):
                        raise ValueError("Photon profile requires an unsegmented drive")
                times = np.linspace(*f.span, 11)
                current = (name, count)
            policy = "on" if reduce_simd and lanes > 1 else "auto"
            start = time.perf_counter()
            if photons:
                result = lindblad.solve_lindblad_batch(
                    p,
                    packed,
                    f.span,
                    solver=solver,
                    threads=threads,
                    parallel=True,
                    simd_lanes=lanes,
                    density_reduction=policy,
                    output="photon_integral",
                    integral_weights=weights,
                    output_when="saveat",
                    saveat=times,
                    dt=2e-9,
                    abstol=1e-9,
                    reltol=1e-7,
                ).values
            else:
                result = m.batch_solve(
                    f,
                    p,
                    packed,
                    times,
                    solver=solver,
                    mode=None,
                    threads=threads,
                    dt=2e-9,
                    abstol=1e-9,
                    reltol=1e-7,
                    solve_options=dict(simd_lanes=lanes, density_reduction=policy),
                )
            ms = 1000 * (time.perf_counter() - start)
            pipe.send((ms, result if verify else None))
    except Exception:
        pipe.send(traceback.format_exc())
        raise


def receive(pipe):
    data = pipe.recv()
    if isinstance(data, str) and len(data) != 64:
        raise RuntimeError(data)
    return data


def main():
    for key in ["OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"]:
        os.environ[key] = "1"
    os.environ["PYTHONHASHSEED"] = "0"
    import numpy as np

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mixtures", action="store_true", help="Add 15 percent randomized ground populations"
    )
    parser.add_argument(
        "--photons",
        action="store_true",
        help="Time integrated photon traces for unsegmented drives with decay",
    )
    parser.add_argument("--cases", nargs="+", choices=CASES, default=CASES)
    parser.add_argument("--solver", choices=["dopri5", "tsit5"], default="dopri5")
    parser.add_argument("--repeat", type=int, default=6)
    parser.add_argument("--rows", type=int, default=32)
    parser.add_argument("--threads", nargs="+", type=int, default=[8])
    parser.add_argument("--lanes", nargs="+", type=int, choices=[1, 2, 4, 8], default=[1, 2, 4, 8])
    parser.add_argument("--reference", type=Path, default=ROOT, help="Reference package root")
    parser.add_argument(
        "--reduced-simd",
        action="store_true",
        help="Require block reduction for candidate SIMD groups",
    )
    parser.add_argument("--candidate", type=Path, help="Separate directory containing centrex_tlf")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--max-regression",
        type=float,
        help="Fail above fractional paired median slowdown against installed build",
    )
    args = parser.parse_args()
    if min([*args.threads, args.rows, args.repeat]) < 1:
        parser.error("positive counts required")
    if args.max_regression is not None and not args.candidate:
        parser.error("a regression limit requires a candidate")
    pipes = []
    processes = []
    if args.reduced_simd and not args.candidate:
        parser.error("--reduced-simd requires --candidate")
    packages = [args.reference.resolve()] + ([args.candidate.resolve()] if args.candidate else [])
    ctx = mp.get_context("spawn")
    failures = []
    try:
        for package in packages:
            pipe, child = ctx.Pipe()
            process = ctx.Process(
                target=worker,
                args=(
                    child,
                    package,
                    args.mixtures,
                    args.photons,
                    args.reduced_simd and bool(processes),
                ),
            )
            process.start()
            child.close()
            pipes.append(pipe)
            processes.append(process)
        hashes = [receive(pipe) for pipe in pipes]
        report = dict(
            python=sys.version,
            platform=platform.platform(),
            native_sha256=hashes,
            rows=args.rows,
            solver=args.solver,
            mixtures=args.mixtures,
            photons=args.photons,
            repetitions=args.repeat,
            reduced_simd=args.reduced_simd,
            systems={},
        )
        configs = [
            (version, l, t)
            for version in range(len(pipes))
            for t in args.threads
            for l in args.lanes
        ]
        for name in args.cases:

            def run(config, verify, case_name=name):
                version, l, t = config
                pipes[version].send((case_name, args.rows, args.solver, l, t, verify))
                return receive(pipes[version])

            print(name, flush=True)
            _, ref = run((0, 1, max(args.threads)), True)
            entries = {}
            for version, l, t in configs:
                key = f"{version}/{l}/{t}"
                _, a = run((version, l, t), True)
                if version:
                    _, matching = run((0, l, t), True)
                else:
                    matching = a
                same = float(np.max(np.abs(a - matching)))
                delta = float(np.max(np.abs(a - ref)))
                trace = (
                    None
                    if args.photons
                    else float(np.max(abs(np.trace(a - ref, axis1=-2, axis2=-1))))
                )
                if (
                    not (
                        np.isfinite(a).all()
                        and np.isfinite(ref).all()
                        and np.isfinite(matching).all()
                    )
                    or same > 1e-10
                    or delta > 5e-6
                    or (trace is not None and trace > 1e-9)
                ):
                    failures.append((name, key, "accuracy", same, delta, trace))
                entries[key] = dict(
                    same_lane_error=same, independent_error=delta, trace_delta=trace, ms=[]
                )
            for repeat in range(args.repeat):
                order = np.roll(np.arange(len(configs)), repeat // 2)
                for j in order if repeat % 2 == 0 else order[::-1]:
                    config = configs[j]
                    ms, _ = run(config, False)
                    entries["/".join(map(str, config))]["ms"].append(ms)
            for version, l, t in configs:
                key = f"{version}/{l}/{t}"
                row = entries[key]
                ms = np.array(row["ms"])
                row["median_ms"] = float(np.median(ms))
                factor = ms / entries[f"0/{l}/{t}"]["ms"]
                row["paired_speedup"] = np.percentile(1 / factor, [25, 50, 75]).tolist()
                if args.max_regression is not None and np.median(factor) > 1 + args.max_regression:
                    failures.append((name, key, "slowdown", float(np.median(factor))))
            report["systems"][name] = entries
            report["failures"] = failures
            args.output.write_text(
                json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
            )
    finally:
        for pipe in pipes:
            with contextlib.suppress(BrokenPipeError, OSError):
                pipe.send(None)
        for process in processes:
            process.join()
    if failures:
        raise SystemExit(failures)


if __name__ == "__main__":
    main()
