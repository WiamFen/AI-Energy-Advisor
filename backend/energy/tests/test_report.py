
from pathlib import Path
import pandas as pd

from backend.energy.services.result_service import (
    analyze_reduction_scenario,
)

from backend.energy.services.report_service import (
    generate_energy_report,
)


csv_path = (
    Path(__file__).resolve().parents[1]
    / "data"
    / "sample_consumption.csv"
)

df = pd.read_csv(csv_path)


def test_generate_energy_report():

    analysis = analyze_reduction_scenario(
        df,
        reduction_percent=20,
        scenario_name="Test scenario",
    )

    report = generate_energy_report(analysis)

    assert report["title"] == "Energy Consumption Analysis Report"

    assert report["scenario_name"] == "Test scenario"

    assert report["savings"]["energy_kwh"] == 1.8

    assert report["savings"]["percentage"] == 20.0
