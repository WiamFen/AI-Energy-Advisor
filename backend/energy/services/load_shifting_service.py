
import pandas as pd


def generate_load_shifting_scenario(
    df,
    peak_hours,
    off_peak_hours,
    shift_percent,
):
    """
    Move a percentage of energy consumption from peak hours
    to off-peak hours.

    The total energy consumption remains unchanged.
    """

    if not 0 <= shift_percent <= 100:
        raise ValueError("Shift percentage must be between 0 and 100.")

    if not peak_hours or not off_peak_hours:
        raise ValueError("Peak and off-peak hours cannot be empty.")

    if set(peak_hours) & set(off_peak_hours):
        raise ValueError("Peak and off-peak hours must be different.")

    required_columns = {"timestamp", "power_kw", "duration_hours"}

    if not required_columns.issubset(df.columns):
        raise ValueError("Missing required columns.")

    scenario = df.copy()

    scenario["timestamp"] = pd.to_datetime(
        scenario["timestamp"], errors="raise"
    )
    scenario["power_kw"] = pd.to_numeric(
        scenario["power_kw"], errors="raise"
    )
    scenario["duration_hours"] = pd.to_numeric(
        scenario["duration_hours"], errors="raise"
    )

    if scenario[list(required_columns)].isnull().any().any():
        raise ValueError("Data contains missing values.")

    if (scenario["power_kw"] < 0).any():
        raise ValueError("Power values cannot be negative.")

    if (scenario["duration_hours"] <= 0).any():
        raise ValueError("Duration values must be positive.")

    hours = scenario["timestamp"].dt.hour

    peak_mask = hours.isin(peak_hours)
    off_peak_mask = hours.isin(off_peak_hours)

    if not peak_mask.any():
        raise ValueError("No peak-hour records found.")

    if not off_peak_mask.any():
        raise ValueError("No off-peak records found.")

    # Calculate the energy to move.
    peak_energy = (
        scenario.loc[peak_mask, "power_kw"]
        * scenario.loc[peak_mask, "duration_hours"]
    ).sum()

    energy_to_shift = peak_energy * shift_percent / 100

    # Reduce consumption during peak hours.
    scenario.loc[peak_mask, "power_kw"] *= (
        1 - shift_percent / 100
    )

    # Distribute the shifted energy across off-peak hours.
    off_peak_duration = scenario.loc[
        off_peak_mask, "duration_hours"
    ].sum()

    additional_power = energy_to_shift / off_peak_duration

    scenario.loc[off_peak_mask, "power_kw"] += additional_power

    return scenario
