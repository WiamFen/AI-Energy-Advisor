
import pandas as pd
import pytest

from backend.energy.services.strategy_comparison_service import (
    compare_energy_strategies,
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


def test_compare_energy_strategies():
    df = create_test_data()

    result = compare_energy_strategies(
        baseline_df=df,
        reduction_percent=20,
        peak_hours=[18, 19],
        off_peak_hours=[2, 3],
        shift_percent=30,
    )

    assert result["baseline"]["total_energy_kwh"] == pytest.approx(12.0)

    # A 20% reduction saves 2.4 kWh.
    assert result["reduction"]["energy_saved_kwh"] == pytest.approx(2.4)

    # Load shifting preserves total energy.
    assert result["load_shifting"]["energy_saved_kwh"] == pytest.approx(0.0)

    # Load shifting reduces the peak from 6 kW to 4.2 kW.
    assert result["load_shifting"]["peak_power_change_kw"] == pytest.approx(1.8)


def test_comparison_does_not_modify_original_data():
    df = create_test_data()
    original = df.copy()

    compare_energy_strategies(
        baseline_df=df,
        reduction_percent=20,
        peak_hours=[18, 19],
        off_peak_hours=[2, 3],
        shift_percent=30,
    )

    pd.testing.assert_frame_equal(df, original)
