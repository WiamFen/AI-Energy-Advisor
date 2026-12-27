
def generate_reduction_scenario(df, reduction_percent):
    """
    Generate a scenario by reducing power consumption
    by a given percentage.

    Args:
        df: DataFrame containing power_kw and duration_hours.
        reduction_percent: Reduction percentage (0 to 100).

    Returns:
        A new DataFrame representing the simulated scenario.
    """

    if not 0 <= reduction_percent <= 100:
        raise ValueError("Reduction percentage must be between 0 and 100.")

    scenario = df.copy()

    scenario["power_kw"] = (
        scenario["power_kw"] * (1 - reduction_percent / 100)
    )

    return scenario
