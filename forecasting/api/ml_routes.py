"""E1 - Routes FastAPI du modèle de prévision."""
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from ml.predict import predict
from ml.preprocessing import HORIZON, load_meta

router = APIRouter(prefix="/ml", tags=["ml"])


class PredictRequest(BaseModel):
    history_kw: list[float] = Field(..., min_length=1, description="Conso horaire (kW), au moins `window` valeurs")
    end_timestamp: str = Field(..., description="Horodatage de la dernière valeur, ex. 2010-11-20T23:00:00")


class PredictResponse(BaseModel):
    timestamps: list[str]
    forecast_kw: list[float]


@router.get("/health")
def health():
    return {"status": "ok", **load_meta(), "horizon": HORIZON}


@router.post("/predict", response_model=PredictResponse)
def predict_route(req: PredictRequest):
    try:
        return predict(req.history_kw, req.end_timestamp)
    except FileNotFoundError as e:
        raise HTTPException(status_code=503, detail=str(e))
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))
