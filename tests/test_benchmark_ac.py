import pytest

from example_studies import benchmark_ac
from pymagfem import fem


def test_independent_heat_checks_detect_wrong_split_even_when_power_balances():
    component = benchmark_ac._component("conductive")
    result = fem.FrequencyDomainSimulation(component).solve()
    losses = result.loss_summary()
    errors = benchmark_ac._accuracy("conductive", result, losses)
    assert all(abs(value) <= benchmark_ac.ACCURACY_LIMIT for value in errors.values())

    losses["secondary_copper"] -= 1e-4
    losses["core_electrical"] += 1e-4
    errors = benchmark_ac._accuracy("conductive", result, losses)
    assert abs(errors["balance_W"]) <= benchmark_ac.ACCURACY_LIMIT
    assert errors["foil_error_W"] == pytest.approx(-1e-4, abs=benchmark_ac.ACCURACY_LIMIT)
    assert errors["core_error_W"] == pytest.approx(1e-4, abs=benchmark_ac.ACCURACY_LIMIT)


def test_timing_change_uses_pairs_not_ratio_of_medians(capsys):
    before = [{"solve": t} for t in (0.01, 0.02, 1.0) * 4]
    after = [{"solve": t} for t in (0.01, 0.20, 1.0) * 4]
    benchmark_ac._print_times([before, after])
    assert "+0.0%  95% CI" in capsys.readouterr().out
