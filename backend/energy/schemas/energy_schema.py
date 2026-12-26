
from typing import TypedDict


class EnergyMetrics(TypedDict):
    total_energy_kwh: float
    peak_power_kw: float
    average_power_kw: float


class EnergySavings(TypedDict):
    energy_kwh: float
    percentage: float


class EnergyComparison(TypedDict):
    baseline: EnergyMetrics
    scenario: EnergyMetrics
    savings: EnergySavings


class EnergyAnalysisResult(TypedDict):
    scenario_name: str
    reduction_target_percent: float
    comparison: EnergyComparison


class EnergyReport(TypedDict):
    title: str
    scenario_name: str
    summary: str
    baseline: EnergyMetrics
    scenario: EnergyMetrics
    savings: EnergySavings
