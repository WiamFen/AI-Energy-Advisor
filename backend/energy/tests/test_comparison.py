
from pathlib import Path
import pandas as pd
import pytest

from backend.energy.services.scenario_generator import (
    generate_reduction_scenario,
)
from backend.energy.services.comparison_service import (
    compare_scenarios,
)


csv_path = (
    Path(__file__).resolve().parents[1]
    / "data"
    / "sample_consumption.csv"
)

df = pd.read_csv(csv_path)


def test_compare_baseline_and_scenario():
    scenario = generate_reduction_scenario(df, 20)

    result = compare_scenarios(df, scenario)

    assert result["baseline"]["total_energy_kwh"] == pytest.approx(9.0)
    assert result["scenario"]["total_energy_kwh"] == pytest.approx(7.2)

    assert result["savings"]["energy_kwh"] == pytest.approx(1.8)
    assert result["savings"]["percentage"] == pytest.approx(20.0)


def test_compare_identical_data():
    result = compare_scenarios(df, df.copy())

    assert result["savings"]["energy_kwh"] == pytest.approx(0.0)
    assert result["savings"]["percentage"] == pytest.approx(0.0)
