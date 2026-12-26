
from pathlib import Path
import pandas as pd

from backend.energy.services.energy_calculator import (
    calculate_total_energy,
    calculate_peak_power,
    calculate_average_power,
)

csv_path = (
    Path(__file__).resolve().parents[1]
    / "data"
    / "sample_consumption.csv"
)

df = pd.read_csv(csv_path)


def test_calculate_total_energy():
    assert calculate_total_energy(df) == 9.0


def test_calculate_peak_power():
    assert calculate_peak_power(df) == 3.0


def test_calculate_average_power():
    assert calculate_average_power(df) == 1.8
