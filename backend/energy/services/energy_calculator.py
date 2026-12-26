def calculate_total_energy(df):
    """Calculate total energy consumption in kWh."""
    return float((df["power_kw"] * df["duration_hours"]).sum())


def calculate_peak_power(df):
    """Calculate maximum power in kW."""
    return float(df["power_kw"].max())


def calculate_average_power(df):
    """Calculate time-weighted average power in kW."""
    total_duration = df["duration_hours"].sum()

    if total_duration <= 0:
        raise ValueError("Total duration must be positive.")

    total_energy = calculate_total_energy(df)

    return float(total_energy / total_duration)