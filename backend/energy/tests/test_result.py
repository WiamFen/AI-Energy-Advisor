
from pathlib import Path
import pandas as pd
import pytest

from backend.energy.services.result_service import (
    analyze_reduction_scenario,
)


csv_path = (
    Path(__file__).resolve().parents[1]
    / "data"
    / "sample_consumption.csv"
)

df = pd.read_csv(csv_path)


def test_analyze_reduction_scenario():
    result = analyze_reduction_scenario(
        df,
        reduction_percent=20,
        scenario_name="Test 20 percent",
    )

    assert result["scenario_name"] == "Test 20 percent"

    assert result["reduction_target_percent"] == 20

    assert result["comparison"]["baseline"]["total_energy_kwh"] == pytest.approx(9.0)

    assert result["comparison"]["scenario"]["total_energy_kwh"] == pytest.approx(7.2)

    assert result["comparison"]["savings"]["energy_kwh"] == pytest.approx(1.8)
