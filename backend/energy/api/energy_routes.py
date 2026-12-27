
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from backend.energy.agent_tools.energy_tools import (
    simulate_energy_reduction,
    simulate_load_shifting,
    compare_energy_scenarios,
)

router = APIRouter(prefix="/energy", tags=["Energy Analytics"])


class ConsumptionRecord(BaseModel):
    timestamp: str
    power_kw: float = Field(ge=0)
    duration_hours: float = Field(gt=0)


class ReductionRequest(BaseModel):
    consumption_data: list[ConsumptionRecord] = Field(min_length=1)
    reduction_percent: float = Field(ge=0, le=100)
    scenario_name: str = "Energy reduction scenario"


class LoadShiftingRequest(BaseModel):
    consumption_data: list[ConsumptionRecord] = Field(min_length=1)
    peak_hours: list[int] = Field(min_length=1)
    off_peak_hours: list[int] = Field(min_length=1)
    shift_percent: float = Field(ge=0, le=100)


class ComparisonRequest(BaseModel):
    consumption_data: list[ConsumptionRecord] = Field(min_length=1)
    reduction_percent: float = Field(ge=0, le=100)
    peak_hours: list[int] = Field(min_length=1)
    off_peak_hours: list[int] = Field(min_length=1)
    shift_percent: float = Field(ge=0, le=100)


def records_to_dicts(records):
    return [record.model_dump() for record in records]


@router.get("/health")
def energy_health():
    return {"status": "ok", "service": "energy-analytics"}


@router.post("/simulate/reduction")
def reduction_endpoint(request: ReductionRequest):
    try:
        return simulate_energy_reduction(
            consumption_data=records_to_dicts(request.consumption_data),
            reduction_percent=request.reduction_percent,
            scenario_name=request.scenario_name,
        )
    except (ValueError, TypeError) as exc:
        raise HTTPException(status_code=422, detail=str(exc))


@router.post("/simulate/load-shifting")
def load_shifting_endpoint(request: LoadShiftingRequest):
    try:
        return simulate_load_shifting(
            consumption_data=records_to_dicts(request.consumption_data),
            peak_hours=request.peak_hours,
            off_peak_hours=request.off_peak_hours,
            shift_percent=request.shift_percent,
        )
    except (ValueError, TypeError) as exc:
        raise HTTPException(status_code=422, detail=str(exc))


@router.post("/compare")
def comparison_endpoint(request: ComparisonRequest):
    try:
        return compare_energy_scenarios(
            consumption_data=records_to_dicts(request.consumption_data),
            reduction_percent=request.reduction_percent,
            peak_hours=request.peak_hours,
            off_peak_hours=request.off_peak_hours,
            shift_percent=request.shift_percent,
        )
    except (ValueError, TypeError) as exc:
        raise HTTPException(status_code=422, detail=str(exc))
