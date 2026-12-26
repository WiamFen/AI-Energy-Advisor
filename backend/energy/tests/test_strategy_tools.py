import pandas as pd
import pytest

from backend.energy.agent_tools.energy_tools import (
    simulate_load_shifting,
    compare_energy_scenarios,
)


def get_consumption_data():
    df = pd.DataFrame({
        "timestamp": [
            "2026-12-01 18:00:00",
            "2026-12-01 19:00:00",
            "2026-12-01 02:00:00",
            "2026-12-01 03:00:00",
        ],
        "power_kw": [4.0, 6.0, 1.0, 1.0],
        "duration_hours": [1, 1, 1, 1],
    })

    return df.to_dict(orient="records")


def test_simulate_load_shifting():
    result = simulate_load_shifting(
        consumption_data=get_consumption_data(),
        peak_hours=[18, 19],
        off_peak_hours=[2, 3],
        shift_percent=30,
    )

    assert result["baseline"]["total_energy_kwh"] == pytest.approx(12.0)
    assert result["scenario"]["total_energy_kwh"] == pytest.approx(12.0)


def test_compare_energy_scenarios():
    result = compare_energy_scenarios(
        consumption_data=get_consumption_data(),
        reduction_percent=20,
        peak_hours=[18, 19],
        off_peak_hours=[2, 3],
        shift_percent=30,
    )

    assert result["reduction"]["energy_saved_kwh"] == pytest.approx(2.4)
    assert result["load_shifting"]["energy_saved_kwh"] == pytest.approx(0.0)


def test_empty_data_for_comparison():
    with pytest.raises(ValueError):
        compare_energy_scenarios(
            consumption_data=[],
            reduction_percent=20,
            peak_hours=[18, 19],
            off_peak_hours=[2, 3],
            shift_percent=30,
        )