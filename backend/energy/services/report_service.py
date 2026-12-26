
def generate_energy_report(analysis_result):
    """
    Generate a readable energy report from scenario analysis.
    """

    comparison = analysis_result["comparison"]

    baseline = comparison["baseline"]
    scenario = comparison["scenario"]
    savings = comparison["savings"]

    report = {
        "title": "Energy Consumption Analysis Report",

        "scenario_name": analysis_result["scenario_name"],

        "summary": (
            f"The simulated scenario reduces energy consumption "
            f"by {savings['percentage']:.2f}%."
        ),

        "baseline": baseline,

        "scenario": scenario,

        "savings": {
            "energy_kwh": round(savings["energy_kwh"], 2),
            "percentage": round(savings["percentage"], 2),
        },
    }

    return report
