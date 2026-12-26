import pandas as pd
from backend.energy.services.load_shifting_service import generate_load_shifting_scenario
from backend.energy.services.strategy_comparison_service import compare_energy_strategies
from backend.energy.services.result_service import analyze_reduction_scenario
from backend.energy.services.report_service import generate_energy_report
from backend.energy.schemas.energy_schema import EnergyReport


def simulate_energy_reduction(
    consumption_data: list[dict],
    reduction_percent: float,
    scenario_name: str = "Energy reduction scenario",
) -> EnergyReport:
    """
    Simulate a reduction in energy consumption and return a report.

    Args:
        consumption_data: List of records containing timestamp,
                          power_kw and duration_hours.
        reduction_percent: Target reduction percentage (0 to 100).
        scenario_name: Name of the simulated scenario.

    Returns:
        A structured energy report.
    """

    if not consumption_data:
        raise ValueError("Consumption data cannot be empty.")

    # Convert the received records into a Pandas DataFrame.
    df = pd.DataFrame(consumption_data)

    # Check that all required columns are present.
    required_columns = {
        "timestamp",
        "power_kw",
        "duration_hours",
    }

    missing_columns = required_columns - set(df.columns)

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {sorted(missing_columns)}"
        )

    # Check and convert numeric values.
    df["power_kw"] = pd.to_numeric(df["power_kw"], errors="raise")
    df["duration_hours"] = pd.to_numeric(
        df["duration_hours"], errors="raise"
    )

    if df[list(required_columns)].isnull().any().any():
        raise ValueError("Consumption data contains missing values.")

    if (df["power_kw"] < 0).any():
        raise ValueError("Power values cannot be negative.")

    if (df["duration_hours"] <= 0).any():
        raise ValueError("Duration values must be positive.")

    # Generate and analyze the scenario.
    analysis = analyze_reduction_scenario(
        baseline_df=df,
        reduction_percent=reduction_percent,
        scenario_name=scenario_name,
    )

    # Format the result as a readable report.
    report = generate_energy_report(analysis)

    return report

def simulate_load_shifting(
    consumption_data: list[dict],
    peak_hours: list[int],
    off_peak_hours: list[int],
    shift_percent: float,
) -> dict:
    """
    Simulate moving energy consumption from peak hours
    to off-peak hours.
    """

    if not consumption_data:
        raise ValueError("Consumption data cannot be empty.")

    df = pd.DataFrame(consumption_data)

    scenario = generate_load_shifting_scenario(
        df=df,
        peak_hours=peak_hours,
        off_peak_hours=off_peak_hours,
        shift_percent=shift_percent,
    )

    return {
        "scenario_name": "Load shifting scenario",
        "shift_percent": shift_percent,
        "baseline": {
            "total_energy_kwh": float(
                (df["power_kw"] * df["duration_hours"]).sum()
            ),
        },
        "scenario": {
            "total_energy_kwh": float(
                (scenario["power_kw"] * scenario["duration_hours"]).sum()
            ),
        },
        "scenario_data": scenario.to_dict(orient="records"),
    }


def compare_energy_scenarios(
    consumption_data: list[dict],
    reduction_percent: float,
    peak_hours: list[int],
    off_peak_hours: list[int],
    shift_percent: float,
) -> dict:
    """
    Compare energy reduction and load-shifting strategies.
    """

    if not consumption_data:
        raise ValueError("Consumption data cannot be empty.")

    df = pd.DataFrame(consumption_data)

    return compare_energy_strategies(
        baseline_df=df,
        reduction_percent=reduction_percent,
        peak_hours=peak_hours,
        off_peak_hours=off_peak_hours,
        shift_percent=shift_percent,
    )