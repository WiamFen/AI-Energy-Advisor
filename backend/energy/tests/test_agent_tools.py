
from pathlib import Path

import pandas as pd
import pytest

from backend.energy.agent_tools.energy_tools import (
    simulate_energy_reduction,
)


csv_path = (
    Path(__file__).resolve().parents[1]
    / "data"
    / "sample_consumption.csv"
)

df = pd.read_csv(csv_path)
consumption_data = df.to_dict(orient="records")


def test_simulate_energy_reduction():
    report = simulate_energy_reduction(
        consumption_data=consumption_data,
        reduction_percent=20,
        scenario_name="Test scenario",
    )

    assert report["scenario_name"] == "Test scenario"
    assert report["savings"]["energy_kwh"] == 1.8
    assert report["savings"]["percentage"] == 20.0


def test_empty_consumption_data():
    with pytest.raises(ValueError):
        simulate_energy_reduction(
            consumption_data=[],
            reduction_percent=20,
        )


def test_missing_required_column():
    invalid_data = [
        {"power_kw": 2, "duration_hours": 1}
    ]

    with pytest.raises(ValueError):
        simulate_energy_reduction(
            consumption_data=invalid_data,
            reduction_percent=20,
        )


def test_negative_power():
    invalid_data = [
        {
            "timestamp": "2026-12-01 18:00:00",
            "power_kw": -2,
            "duration_hours": 1,
        }
    ]

    with pytest.raises(ValueError):
        simulate_energy_reduction(
            consumption_data=invalid_data,
            reduction_percent=20,
        )
