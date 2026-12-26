
import pandas as pd
import pytest

from backend.energy.services.energy_calculator import (
    calculate_total_energy,
)
from backend.energy.services.load_shifting_service import (
    generate_load_shifting_scenario,
)


def create_test_data():
    return pd.DataFrame({
        "timestamp": [
            "2026-12-01 18:00:00",
            "2026-12-01 19:00:00",
            "2026-12-01 02:00:00",
            "2026-12-01 03:00:00",
        ],
        "power_kw": [4.0, 6.0, 1.0, 1.0],
        "duration_hours": [1, 1, 1, 1],
    })


def test_load_shifting_preserves_total_energy():
    df = create_test_data()

    scenario = generate_load_shifting_scenario(
        df,
        peak_hours=[18, 19],
        off_peak_hours=[2, 3],
        shift_percent=30,
    )

    assert calculate_total_energy(scenario) == pytest.approx(
        calculate_total_energy(df)
    )


def test_load_shifting_reduces_peak_consumption():
    df = create_test_data()

    scenario = generate_load_shifting_scenario(
        df,
        peak_hours=[18, 19],
        off_peak_hours=[2, 3],
        shift_percent=30,
    )

    original_peak = df.loc[[0, 1], "power_kw"].max()
    scenario_peak = scenario.loc[[0, 1], "power_kw"].max()

    assert scenario_peak < original_peak


def test_load_shifting_does_not_modify_original_data():
    df = create_test_data()
    original = df.copy()

    generate_load_shifting_scenario(
        df,
        peak_hours=[18, 19],
        off_peak_hours=[2, 3],
        shift_percent=30,
    )

    pd.testing.assert_frame_equal(df, original)


def test_invalid_shift_percentage():
    df = create_test_data()

    with pytest.raises(ValueError):
        generate_load_shifting_scenario(
            df,
            peak_hours=[18, 19],
            off_peak_hours=[2, 3],
            shift_percent=120,
        )
