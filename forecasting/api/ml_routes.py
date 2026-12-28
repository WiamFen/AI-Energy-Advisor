"""E1 - Routes FastAPI du modèle de prévision."""

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from ml.predict import predict
from ml.preprocessing import HORIZON, load_meta

router = APIRouter(prefix="/ml", tags=["ml"])


class PredictResponse(BaseModel):
    timestamps: list[str]
    forecast_kw: list[float]


@router.get("/health")
def health():
    return {
        "status": "ok",
        **load_meta(),
        "horizon": HORIZON
    }


@router.post("/predict", response_model=PredictResponse)
def predict_route():
    try:
        result = predict()
        return result

    except FileNotFoundError as e:
        raise HTTPException(
            status_code=503,
            detail=str(e)
        )

    except ValueError as e:
        raise HTTPException(
            status_code=422,
            detail=str(e)
        )

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Erreur lors de la prédiction : {str(e)}"
        )
