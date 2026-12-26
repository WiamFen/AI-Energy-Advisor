
from backend.energy.services.energy_calculator import (
    calculate_total_energy,
    calculate_peak_power,
    calculate_average_power,
)
from backend.energy.services.scenario_generator import (
    generate_reduction_scenario,
)
from backend.energy.services.load_shifting_service import (
    generate_load_shifting_scenario,
)


def _calculate_metrics(df):
    """Calculate the main energy indicators for a scenario."""
    return {
        "total_energy_kwh": calculate_total_energy(df),
        "peak_power_kw": calculate_peak_power(df),
        "average_power_kw": calculate_average_power(df),
    }


def compare_energy_strategies(
    baseline_df,
    reduction_percent,
    peak_hours,
    off_peak_hours,
    shift_percent,
):
    """
    Compare baseline consumption with reduction and load-shifting
    strategies.
    """

    reduction_df = generate_reduction_scenario(
        baseline_df,
        reduction_percent,
    )

    load_shifting_df = generate_load_shifting_scenario(
        baseline_df,
        peak_hours,
        off_peak_hours,
        shift_percent,
    )

    baseline_metrics = _calculate_metrics(baseline_df)
    reduction_metrics = _calculate_metrics(reduction_df)
    shifting_metrics = _calculate_metrics(load_shifting_df)

    return {
        "baseline": baseline_metrics,
        "reduction": {
            "metrics": reduction_metrics,
            "energy_saved_kwh": (
                baseline_metrics["total_energy_kwh"]
                - reduction_metrics["total_energy_kwh"]
            ),
            "peak_power_change_kw": (
                baseline_metrics["peak_power_kw"]
                - reduction_metrics["peak_power_kw"]
            ),
        },
        "load_shifting": {
            "metrics": shifting_metrics,
            "energy_saved_kwh": (
                baseline_metrics["total_energy_kwh"]
                - shifting_metrics["total_energy_kwh"]
            ),
            "peak_power_change_kw": (
                baseline_metrics["peak_power_kw"]
                - shifting_metrics["peak_power_kw"]
            ),
        },
    }
