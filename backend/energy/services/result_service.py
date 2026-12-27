
from backend.energy.services.scenario_generator import (
    generate_reduction_scenario,
)

from backend.energy.services.comparison_service import (
    compare_scenarios,
)


def analyze_reduction_scenario(
    baseline_df,
    reduction_percent,
    scenario_name="Reduction scenario",
):
    """
    Generate a reduction scenario and return its analysis.

    Args:
        baseline_df: Original consumption DataFrame.
        reduction_percent: Requested reduction percentage.
        scenario_name: Name of the simulated scenario.

    Returns:
        A structured dictionary containing the scenario
        information and comparison results.
    """

    # 1. Generate the simulated consumption
    scenario_df = generate_reduction_scenario(
        baseline_df,
        reduction_percent,
    )

    # 2. Compare original and simulated consumption
    comparison = compare_scenarios(
        baseline_df,
        scenario_df,
    )

    # 3. Prepare the final result
    return {
        "scenario_name": scenario_name,
        "reduction_target_percent": reduction_percent,
        "comparison": comparison,
    }
