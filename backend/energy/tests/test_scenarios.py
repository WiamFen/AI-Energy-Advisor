
from pathlib import Path
import pandas as pd
import pytest

from backend.energy.services.energy_calculator import (
    calculate_total_energy,
    calculate_peak_power,
)
from backend.energy.services.scenario_generator import (
    generate_reduction_scenario,
)

csv_path = (
    Path(__file__).resolve().parents[1]
    / "data"
    / "sample_consumption.csv"
)

df = pd.read_csv(csv_path)


def test_generate_reduction_scenario():
    scenario = generate_reduction_scenario(df, 20)

    assert calculate_total_energy(scenario) == pytest.approx(7.2)
    assert calculate_peak_power(scenario) == pytest.approx(2.4)


def test_original_data_is_not_modified():
    original = df.copy()

    generate_reduction_scenario(df, 20)

    pd.testing.assert_frame_equal(df, original)


def test_invalid_reduction_percentage():
    with pytest.raises(ValueError):
        generate_reduction_scenario(df, 120)
