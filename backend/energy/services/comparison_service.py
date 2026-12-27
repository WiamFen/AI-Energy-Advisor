
from backend.energy.services.energy_calculator import (
    calculate_total_energy,
    calculate_peak_power,
    calculate_average_power,
)


def compare_scenarios(baseline_df, scenario_df):
    """
    Compare baseline consumption with a simulated scenario.
    """

    baseline_energy = calculate_total_energy(baseline_df)
    scenario_energy = calculate_total_energy(scenario_df)

    baseline_peak = calculate_peak_power(baseline_df)
    scenario_peak = calculate_peak_power(scenario_df)

    baseline_average = calculate_average_power(baseline_df)
    scenario_average = calculate_average_power(scenario_df)

    energy_savings = baseline_energy - scenario_energy

    savings_percentage = (
        (energy_savings / baseline_energy) * 100
        if baseline_energy > 0
        else 0.0
    )

    return {
        "baseline": {
            "total_energy_kwh": baseline_energy,
            "peak_power_kw": baseline_peak,
            "average_power_kw": baseline_average,
        },
        "scenario": {
            "total_energy_kwh": scenario_energy,
            "peak_power_kw": scenario_peak,
            "average_power_kw": scenario_average,
        },
        "savings": {
            "energy_kwh": energy_savings,
            "percentage": savings_percentage,
        },
    }
