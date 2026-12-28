
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from backend.energy.agent_tools.energy_tools import (
    simulate_energy_reduction,
    simulate_load_shifting,
    compare_energy_scenarios,
)

from backend.energy.services.dataset_service import (
    load_consumption_dataset,
)

router = APIRouter(prefix="/energy", tags=["Energy Analytics"])


# =========================
# Request models
# =========================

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


class DatasetReductionRequest(BaseModel):
    reduction_percent: float = Field(ge=0, le=100)
    scenario_name: str = "E1 Dataset Reduction Scenario"


class DatasetLoadShiftingRequest(BaseModel):
    peak_hours: list[int] = Field(min_length=1)
    off_peak_hours: list[int] = Field(min_length=1)
    shift_percent: float = Field(ge=0, le=100)


class DatasetComparisonRequest(BaseModel):
    reduction_percent: float = Field(ge=0, le=100)
    peak_hours: list[int] = Field(min_length=1)
    off_peak_hours: list[int] = Field(min_length=1)
    shift_percent: float = Field(ge=0, le=100)


# =========================
# Helpers
# =========================

def records_to_dicts(records):
    return [record.model_dump() for record in records]


def handle_energy_error(exc):
    raise HTTPException(status_code=422, detail=str(exc))


# =========================
# Health endpoint
# =========================

@router.get("/health")
def energy_health():
    return {"status": "ok", "service": "energy-analytics"}


# =========================
# Original endpoints (JSON)
# =========================

@router.post("/simulate/reduction")
def reduction_endpoint(request: ReductionRequest):
    try:
        return simulate_energy_reduction(
            consumption_data=records_to_dicts(request.consumption_data),
            reduction_percent=request.reduction_percent,
            scenario_name=request.scenario_name,
        )
    except (ValueError, TypeError) as exc:
        handle_energy_error(exc)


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
        handle_energy_error(exc)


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
        handle_energy_error(exc)


# =========================
# New endpoints (E1 CSV)
# =========================

@router.post("/simulate/reduction/from-dataset")
def reduction_from_dataset(request: DatasetReductionRequest):
    try:
        data = load_consumption_dataset()

        return simulate_energy_reduction(
            consumption_data=data,
            reduction_percent=request.reduction_percent,
            scenario_name=request.scenario_name,
        )
    except (ValueError, TypeError, FileNotFoundError) as exc:
        handle_energy_error(exc)


@router.post("/simulate/load-shifting/from-dataset")
def load_shifting_from_dataset(
    request: DatasetLoadShiftingRequest,
):
    try:
        data = load_consumption_dataset()

        result = simulate_load_shifting(
            consumption_data=data,
            peak_hours=request.peak_hours,
            off_peak_hours=request.off_peak_hours,
            shift_percent=request.shift_percent,
        )

        # Avoid returning all dataset records in the API response.
        result.pop("scenario_data", None)

        return result
    except (ValueError, TypeError, FileNotFoundError) as exc:
        handle_energy_error(exc)


@router.post("/compare/from-dataset")
def comparison_from_dataset(
    request: DatasetComparisonRequest,
):
    try:
        data = load_consumption_dataset()

        return compare_energy_scenarios(
            consumption_data=data,
            reduction_percent=request.reduction_percent,
            peak_hours=request.peak_hours,
            off_peak_hours=request.off_peak_hours,
            shift_percent=request.shift_percent,
        )
    except (ValueError, TypeError, FileNotFoundError) as exc:
        handle_energy_error(exc)
