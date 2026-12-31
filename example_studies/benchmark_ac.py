"""Benchmark PQ4040 AC accuracy and runtime, optionally against a trusted Git revision."""

from __future__ import annotations

import argparse
import io
import platform
import subprocess
import sys
from collections.abc import Generator
from contextlib import contextmanager
from functools import partial
from importlib import import_module
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from types import ModuleType
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np

from pymagfem import fem, model

from .transformer_2kw import make_pq4040_2kw_transformer

CASES = ("mixed", "conductive", "litz")
ACCURACY_LIMIT = 1e-7  # Absolute W or A for these fixed operating points.


def _component(case: str) -> model.FEMModel:
    component = make_pq4040_2kw_transformer()
    component.excitation.frequency = 100e3
    component.excitation.circuits = {"primary": 5.0}
    if case == "litz":
        component.windings = component.windings[:1]
        component.circuits = component.circuits[:1]
        component.conductors = component.conductors[:1]
    else:
        component.excitation.circuits["secondary"] = -41.67
    if case == "conductive":
        component.materials = [model.Material("core", relative_permeability=1000, conductivity=1)]
    return component


def _reference_watts(
    result: fem.FrequencyDomainResult,
    elements: np.ndarray,
    sigma: float,
    voltage: complex = 0j,
) -> float:
    """Integrate local heat independently of the solver's triangle quadrature."""
    nodes = result.mesh.triangles[elements]
    points = result.mesh.points[nodes]
    area = np.abs(np.linalg.det(points[:, 1:] - points[:, :1])) / 2
    nodal_a = result.a_phi[nodes]
    # Map an 8 x 8 Gauss rule on the unit square to the reference triangle.
    u, w = np.polynomial.legendre.leggauss(8)
    rule = list(zip((u + 1) / 2, w / 2))
    watts = 0.0
    for x, wx in rule:
        for y, wy in rule:
            basis = (x, (1 - x) * y, (1 - x) * (1 - y))
            r = points[:, :, 0] @ basis
            e = voltage / (2 * np.pi * r) - 2j * np.pi * result.frequency_hz * (nodal_a @ basis)
            watts += 2 * (1 - x) * wx * wy * np.pi * sigma * np.dot(area, r * np.abs(e) ** 2)
    return float(watts)


def _accuracy(
    case: str,
    result: fem.FrequencyDomainResult,
    losses: dict[str, float],
) -> dict[str, float]:
    """Return signed power errors in W and the worst physical current error in A."""
    mesh = result.mesh
    domains = fem.winding_conductor_domains(result.model, mesh)
    power = sum(s.real for s in result.winding_complex_powers().values())
    errors = {"balance_W": power - losses["total"]}
    current_errors = []
    for winding in result.model.windings:
        current = result.model.excitation.circuits[winding.circuit]
        for name, turn in zip(domains[winding.name], winding.turns):
            fraction = turn.current_fraction
            if fraction is None:
                fraction = 1.0 / winding.parallel_paths
            actual = fem.integrated_current(mesh, result.current_densities[name], name)
            current_errors.append(abs(actual - current * turn.current_sign * fraction))
    errors["max_current_A"] = float(np.max(current_errors))
    if case != "litz":
        regions = mesh.conductor_regions or {}
        foil = sum(
            _reference_watts(
                result,
                regions[name],
                result.conductor_conductivities[name].real,
                result.turn_voltages[name],
            )
            for name in domains["secondary"]
        )
        errors["foil_error_W"] = losses["secondary_copper"] - foil
    if case == "conductive":
        core = _reference_watts(result, np.flatnonzero(mesh.regions == "core"), 1.0)
        errors["core_error_W"] = losses["core_electrical"] - core
    return errors


@contextmanager
def _baseline(revision: str | None) -> Generator[ModuleType | None, None, None]:
    """Load only the baseline FEM package; both versions use the current study and model."""
    if revision is None:
        yield None
        return
    root = Path(__file__).resolve().parents[1]
    commit = subprocess.check_output(
        ["git", "rev-parse", "--verify", "--end-of-options", f"{revision}^{{commit}}"],
        cwd=root,
        text=True,
    ).strip()
    archive = subprocess.check_output(["git", "archive", "--format=zip", commit, "fem"], cwd=root)
    package = f"_benchmark_{commit}"
    with TemporaryDirectory() as folder:
        with ZipFile(io.BytesIO(archive)) as source:
            source.extractall(Path(folder) / package)
        sys.path.insert(0, folder)
        try:
            print(f"Baseline: {commit} (fem only)")
            yield import_module(f"{package}.fem")
        finally:
            sys.path.remove(folder)
            for name in list(sys.modules):
                if name == package or name.startswith(package + "."):
                    del sys.modules[name]


def _measure(
    api: ModuleType,
    simulation: fem.FrequencyDomainSimulation,
    fresh: bool,
    fingerprint: str,
    expected_watts: float,
) -> dict[str, float]:
    stages: dict[str, float] = {}
    # Collect the solver's existing stage timers without changing the public facade.
    timed_solver = partial(api.solve_frequency_domain, timing=stages)
    with patch.object(api.simulation, "solve_frequency_domain", timed_solver):
        start = perf_counter()
        if fresh:
            simulation.create_mesh()
        meshed = perf_counter()
        result = simulation.solve()
        solved = perf_counter()
        total = result.loss_summary()["total"]
        integrated = perf_counter()
        result.winding_terminal_voltages()
        finished = perf_counter()
    if result.mesh.fingerprint != fingerprint:
        raise RuntimeError("Mesh changed between runs; timings are not comparable")
    if not np.isclose(total, expected_watts, rtol=1e-9, atol=1e-12):
        raise RuntimeError(f"Loss changed between runs: {expected_watts} -> {total} W")
    if fresh:
        return {
            "meshing": meshed - start,
            "first solve": solved - meshed,
            "mesh + solve + losses": integrated - start,
        }
    return {
        "repeated solve": solved - meshed,
        "loss summary": integrated - solved,
        "solve + losses": integrated - start,
        "terminal voltages": finished - integrated,
        **stages,
    }


def _print_times(samples: list[list[dict[str, float]]]) -> None:
    rng = np.random.default_rng(42)
    for stage in samples[0][0]:
        times = np.array([[run[stage] for run in runs] for runs in samples]) * 1000
        medians = " -> ".join(f"{value:8.2f}" for value in np.median(times, axis=1))
        line = f"  {stage:38s} {medians} ms"
        if len(samples) == 2 and times.shape[1] >= 12:
            delta = 100 * (times[1] / times[0] - 1)
            boot = rng.choice(delta, size=(10000, len(delta)))
            lo, hi = np.percentile(np.median(boot, axis=1), [2.5, 97.5])
            line += f"  {np.median(delta):+6.1f}%  95% CI [{lo:+.1f}%, {hi:+.1f}%]"
        print(line)


def _benchmark(case: str, baseline: ModuleType | None, fresh_runs: int, repeats: int) -> bool:
    apis = [fem] if baseline is None else [baseline, fem]
    simulations = [api.FrequencyDomainSimulation(_component(case)) for api in apis]
    results = [sim.solve() for sim in simulations]
    mesh = results[0].mesh
    if results[-1].mesh.fingerprint != mesh.fingerprint:
        raise RuntimeError("Baseline and working tree generated different meshes")

    print(f"\n{case}: 100 kHz, {len(mesh.triangles)} triangles, mesh {mesh.fingerprint[:12]}")
    watts = []
    checks = []
    for api, result in zip(apis, results):
        losses = result.loss_summary()
        watts.append(losses["total"])
        errors = _accuracy(case, result, losses)
        passed = losses["total"] > 0 and all(abs(e) <= ACCURACY_LIMIT for e in errors.values())
        checks.append(passed)
        label = "working tree" if api is fem else "baseline"
        details = "  ".join(f"{key}={value:+.3e}" for key, value in errors.items())
        print(f"  {label} {'PASS' if passed else 'FAIL'}: loss={watts[-1]:.9f} W  {details}")
    if baseline is not None:
        change = np.linalg.norm(results[1].a_phi - results[0].a_phi)
        print(f"  relative change in nodal A_phi: {change / np.linalg.norm(results[0].a_phi):.3e}")

    for fresh, count in ((True, fresh_runs), (False, repeats)):
        samples: list[list[dict[str, float]]] = [[] for _ in apis]
        for j in range(count):
            order = range(len(apis))
            for i in reversed(order) if j % 2 else order:
                samples[i].append(
                    _measure(apis[i], simulations[i], fresh, mesh.fingerprint, watts[i])
                )
        _print_times(samples)
    # The historical revision may be the one whose numerical error is being fixed.
    return checks[-1]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--baseline", metavar="REV", help="compare a trusted FEM revision to the working tree"
    )
    parser.add_argument("--case", choices=CASES, help="run a single case (default: all)")
    parser.add_argument("--quick", action="store_true", help="smoke test, not a speed comparison")
    args = parser.parse_args()
    fresh_runs, repeats = (1, 2) if args.quick else (12, 40)
    print(
        f"Python {platform.python_version()}, NumPy {np.__version__}, "
        f"SciPy {version('scipy')}, Gmsh {version('gmsh')}"
    )
    print(f"Median timings: {fresh_runs} fresh, {repeats} repeated")
    with _baseline(args.baseline) as baseline:
        cases = (args.case,) if args.case else CASES
        passed = [_benchmark(case, baseline, fresh_runs, repeats) for case in cases]
    return 0 if all(passed) else 1


if __name__ == "__main__":
    sys.exit(main())
