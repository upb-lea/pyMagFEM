"""Standard, JSON-serializable reports for frequency-domain simulations."""
from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .frequency_solver import average_abs_current_density, integrated_current
from .preprocess import AxisymmetricMesh


def _json_value(value: Any) -> Any:
    """Convert numerical values, including complex phasors, to JSON values."""
    if isinstance(value, np.generic):
        return _json_value(value.item())
    if isinstance(value, complex):
        return {
            "real": float(value.real),
            "imaginary": float(value.imag),
            "magnitude": float(abs(value)),
            "phase_deg": float(np.angle(value, deg=True)),
        }
    if isinstance(value, Mapping):
        return {str(key): _json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_value(item) for item in value]
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def _report_current(value: float | complex) -> float | complex:
    current = complex(value)
    return current if current.imag != 0.0 else float(current.real)


def _loss_data(losses: Any) -> dict[str, Any]:
    if losses is None:
        return {}
    per_turn = getattr(losses, "per_turn", ())
    return {
        "per_conductor_w": [
            {
                "total": float(loss.total),
                "transport": float(getattr(loss, "transport", 0.0)),
                "proximity": float(getattr(loss, "proximity", 0.0)),
            }
            for loss in per_turn
        ],
        "total_w": float(losses.total),
        "transport_w": float(getattr(losses, "transport", 0.0)),
        "proximity_w": float(getattr(losses, "proximity", 0.0)),
    }


def _model_data(model: Any) -> dict[str, Any]:
    """Return a model-shaped mapping without private loader state."""
    data = asdict(model)
    data.pop("_legacy", None)
    return _json_value(data)


@dataclass(frozen=True)
class SimulationResultReport:
    """Standard report for one frequency-domain solve of a magnetic component."""

    data: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return _json_value(self.data)

    def write_json(self, path: str | Path) -> Path:
        destination = Path(path)
        destination.write_text(
            json.dumps(self.to_dict(), indent=2) + "\n",
            encoding="utf-8",
        )
        return destination

    def print(self) -> None:
        """Print the report in a stable human-readable format."""
        simulation = self.data["simulation"]
        mesh = self.data["mesh"]
        print(f"Frequency: {simulation['frequency_hz']:,.0f} Hz")
        for name, current in simulation["currents_a"].items():
            phasor = complex(current)
            if phasor.imag == 0.0:
                print(f"Current {name}: {phasor.real:.3f} A")
            else:
                imaginary_sign = "+" if phasor.imag >= 0.0 else "-"
                print(
                    f"Current {name}: {phasor.real:.3f} {imaginary_sign} "
                    f"j{abs(phasor.imag):.3f} A ({abs(phasor):.3f} A peak)"
                )
        print(f"Mesh: {mesh['nodes']} nodes, {mesh['triangles']} triangles")
        for name, result in self.data["conductors"].items():
            print(
                f"Average |J| {name}: {result['average_abs_current_density_a_per_m2']:,.3e} "
                f"A/m?"
            )
            print(
                f"Maximum |J| {name}: "
                f"{result['maximum_abs_current_density_a_per_m2']:,.3e} A/m?"
            )
            print(f"Current constraint error {name}: {result['current_error_a']:.3e} A")
        for name, result in self.data["losses"]["windings"].items():
            construction = result.get("construction") or "winding"
            print(f"{name} {construction} loss per conductor: "
                  f"{[item['total'] for item in result['per_conductor_w']]} W")
            print(f"{name} {construction} winding loss: {result['total_w']:.4f} W")
        for name, result in self.data["losses"]["cores"].items():
            print(f"{name} magnetic loss: {result['magnetic_w']:.4f} W")
            print(f"{name} electrical loss: {result['electrical_w']:.4f} W")
            print(f"{name} total loss: {result['total_w']:.4f} W")
        print(f"Total loss: {self.data['losses']['total_w']:.4f} W")
        for name, voltage in self.data["voltages"]["conductors"].items():
            print(
                f"{name} conductor voltage: {voltage['magnitude']:.4f} V "
                f"({voltage['phase_deg']:.2f}?)"
            )
        for name, voltage in self.data["voltages"]["terminals"].items():
            print(
                f"{name} terminal voltage: {voltage['magnitude']:.4f} V "
                f"({voltage['phase_deg']:.2f}?)"
            )
        for name, linkage in self.data["flux_linkages_wb"].items():
            print(
                f"{name} flux linkage: {linkage['magnitude'] * 1e6:.4f} ?Wb "
                f"({linkage['phase_deg']:.2f}?)"
            )
        for name, value in self.data["apparent_inductance_h"].items():
            print(
                f"{name} apparent inductance (flux linkage / own current): "
                f"{value['magnitude'] * 1e6:.4f} ?H ({value['phase_deg']:.2f}?)"
            )
        print(f"Maximum |B|: {self.data['fields']['maximum_abs_b_t']:.4f} T")


def _expected_conductor_current(
    current_map: Mapping[str, float | complex],
    index: int,
    winding_names: list[Any],
    circuit_names: list[Any],
) -> complex:
    """Resolve a conductor's terminal current by winding, then circuit name."""
    for names in (winding_names, circuit_names):
        if index < len(names) and str(names[index]) in current_map:
            return complex(current_map[str(names[index])])
    if "current" in current_map:
        return complex(current_map["current"])
    return complex(next(iter(current_map.values()), 0.0)) if len(current_map) == 1 else 0.0j


def build_result_report(
    model: Any,
    mesh: AxisymmetricMesh,
    *,
    frequency_hz: float,
    currents_a: float | complex | Mapping[str, float | complex],
    current_densities: Mapping[str, np.ndarray],
    flux_density: np.ndarray,
    winding_losses: Mapping[str, Any] | None = None,
    winding_constructions: Mapping[str, str] | None = None,
    core_losses: tuple[float, float, float]
    | Mapping[str, tuple[float, float, float]] = (0.0, 0.0, 0.0),
    conductor_voltages: Mapping[str, complex] | None = None,
    terminal_voltages: Mapping[str, complex] | None = None,
    flux_linkages_wb: Mapping[str, complex] | None = None,
    apparent_inductance_h: Mapping[str, complex] | None = None,
) -> SimulationResultReport:
    """Build a standard report from one solve's post-processing results.

    ``winding_losses`` maps winding names to objects with ``per_turn`` (one
    entry per physical conductor), ``total``, ``transport``, and ``proximity``.
    ``winding_constructions`` labels them, for example ``"solid"`` or
    ``"litz"``. ``core_losses`` maps disjoint core domains to magnetic,
    electrical, and total watts; a tuple is reported as ``"core"``. The report
    total adds windings and these domains, so domains must not overlap.
    ``conductor_voltages`` are per-physical-conductor phasors and
    ``terminal_voltages`` are per-winding terminal phasors. Voltages of
    different windings are never summed. ``apparent_inductance_h`` is each
    winding's flux linkage divided by its own current under the applied
    excitation; it equals the self-inductance only when the other windings
    carry no current.
    """
    current_map = (
        {"current": _report_current(currents_a)}
        if not isinstance(currents_a, Mapping)
        else {str(name): _report_current(value) for name, value in currents_a.items()}
    )
    conductor_names = list((mesh.conductor_regions or {}).keys())
    geometry = mesh.geometry
    winding_names = list(geometry.get("conductor_windings", []))
    circuit_names = list(geometry.get("conductor_circuits", []))
    current_signs = geometry.get("conductor_signs", [])
    current_fractions = geometry.get("conductor_current_fractions", [])
    conductors: dict[str, Any] = {}
    for index, name in enumerate(conductor_names):
        density = np.asarray(current_densities[name])
        winding = str(winding_names[index]) if index < len(winding_names) else name
        sign = float(current_signs[index]) if index < len(current_signs) else 1.0
        fraction = float(current_fractions[index]) if index < len(current_fractions) else 1.0
        expected = _expected_conductor_current(
            current_map, index, winding_names, circuit_names,
        ) * sign * fraction
        actual = integrated_current(mesh, density, name)
        conductors[name] = {
            "winding": winding,
            "average_abs_current_density_a_per_m2": (
                average_abs_current_density(mesh, density, name)
            ),
            "maximum_abs_current_density_a_per_m2": float(np.abs(density).max()),
            "integrated_current_a": actual,
            "current_error_a": float(abs(actual - expected)),
        }

    core_items = core_losses.items() if isinstance(core_losses, Mapping) else [("core", core_losses)]
    core_data = {
        str(name): {
            "magnetic_w": float(magnetic),
            "electrical_w": float(electrical),
            "total_w": float(total),
        }
        for name, (magnetic, electrical, total) in core_items
    }
    constructions = dict(winding_constructions or {})
    winding_data = {
        str(name): {"construction": constructions.get(name), **_loss_data(losses)}
        for name, losses in (winding_losses or {}).items()
    }
    total_loss_w = (
        sum(item["total_w"] for item in winding_data.values())
        + sum(item["total_w"] for item in core_data.values())
    )
    data = {
        "schema": "pyMagFEM.result",
        "version": 2,
        "model": _model_data(model),
        "simulation": {
            "frequency_hz": float(frequency_hz),
            "phasor_convention": getattr(model.excitation, "phasor_convention", "cosine"),
            "currents_a": current_map,
        },
        "mesh": {
            "nodes": len(mesh.points),
            "triangles": len(mesh.triangles),
            "regions": {
                str(name): int(count)
                for name, count in zip(*np.unique(mesh.regions, return_counts=True))
            },
        },
        "conductors": conductors,
        "losses": {"windings": winding_data, "cores": core_data, "total_w": total_loss_w},
        "voltages": {
            "conductors": _json_value(dict(conductor_voltages or {})),
            "terminals": _json_value(dict(terminal_voltages or {})),
        },
        "flux_linkages_wb": _json_value(dict(flux_linkages_wb or {})),
        "apparent_inductance_h": _json_value(dict(apparent_inductance_h or {})),
        "fields": {
            "maximum_abs_b_t": float(np.linalg.norm(flux_density, axis=1).max()),
        },
    }
    return SimulationResultReport(data)
