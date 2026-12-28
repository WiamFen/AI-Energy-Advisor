"""API unifiée : calculs et simulations d'énergie (/energy/*) + prévision ML (/ml/*).

Lancement (depuis la racine du projet) :
    python -m uvicorn main:app --host 0.0.0.0 --port 8001 --reload
Puis ouvrir la documentation : http://127.0.0.1:8001/docs
"""
import json
import sys
from functools import lru_cache
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse

ROOT = Path(__file__).resolve().parent
FORECASTING = ROOT / "forecasting"
FRONT = ROOT / "frontend"
EXPORTS = ROOT / "docs" / "api" / "ml_exports"
if str(FORECASTING) not in sys.path:
    sys.path.append(str(FORECASTING))  # forecasting/ml et forecasting/api s'importent en direct

from backend.energy.api.energy_routes import router as energy_router  # noqa: E402
from api.ml_routes import router as ml_router  # noqa: E402

app = FastAPI(
    title="AI Energy Advisor - API (énergie + prévision)",
    description=(
        "Calculs et simulations d'énergie (/energy/*) et prévision de consommation horaire "
        "(/ml/predict, modèle GRU : 168 h d'historique -> 24 h de prévision)."
    ),
    version="1.0.0",
)
app.include_router(energy_router)
app.include_router(ml_router)


@app.get("/", include_in_schema=False)
def root():
    return {
        "message": "API AI Energy Advisor",
        "docs": "/docs",
        "energy": "/energy/health",
        "ml": "/ml/health",
        "demo_prediction": "/ml/demo",
    }


# ---------------------------------------------------------------------------
# Petite page de test de la prévision : http://127.0.0.1:8001/ml/demo
# ---------------------------------------------------------------------------
AVATAR_SAMPLE = FORECASTING / "docs" / "api" / "samples" / "avatar_sample.json"


@lru_cache(maxsize=1)
def _hourly_series():
    import pandas as pd

    return pd.read_csv(EXPORTS / "processed_hourly.csv", index_col=0, parse_dates=True)["power"]


def _requete_depuis_historique(end: str) -> dict:
    """Construit {history_kw, end_timestamp} avec les 168 h précédant `end`."""
    import pandas as pd

    s = _hourly_series()
    try:
        end_ts = pd.Timestamp(end)
    except Exception:
        raise HTTPException(status_code=422, detail=f"Date invalide : {end}")
    if end_ts not in s.index:
        raise HTTPException(
            status_code=404,
            detail=f"Date absente de l'historique disponible ({s.index[0]:%Y-%m-%d %H:%M} -> {s.index[-1]:%Y-%m-%d %H:%M}).",
        )
    hist = s.loc[:end_ts].iloc[-168:]
    if len(hist) < 168:
        raise HTTPException(status_code=404, detail="Pas assez d'historique avant cette date (168 h nécessaires).")
    return {"history_kw": [round(float(v), 4) for v in hist.values], "end_timestamp": end_ts.isoformat()}


def _exemple_requete(case: str) -> dict:
    """Construit une requête prête à envoyer à POST /ml/predict.

    - case=last   : dernier jour du jeu de test (25/11/2010), avec les valeurs réelles
                    pour comparer la prévision ;
    - case=avatar : exemple `avatar_sample.json` (prévision du 20/11 18:00 au 21/11 17:00) ;
    - case=next   : les 24 h qui suivent les dernières données disponibles.
    """
    if case == "last":
        ref = json.loads((EXPORTS / "forecast_vs_actual_last7days.json").read_text(encoding="utf-8"))
        jour = ref["days"][-1]
        fin = jour["timestamps"][0]
        return {
            "case": "last",
            "titre": f"Dernier jour du test : {jour['date']} (prévision comparée au réel)",
            "request": _requete_depuis_historique(fin),
            "actual_kw": jour["actual_kw"],
        }
    if case == "avatar":
        sample = json.loads(AVATAR_SAMPLE.read_text(encoding="utf-8"))
        return {
            "case": "avatar",
            "titre": "Exemple avatar_sample.json : prévision du 20/11 18:00 au 21/11 17:00 (comparée au réel)",
            "request": _requete_depuis_historique(sample["end_timestamp"]),
            "actual_kw": sample["actual_kw"],
        }
    if case == "next":
        sample = json.loads((EXPORTS / "processed_sample_last7days.json").read_text(encoding="utf-8"))
        return {
            "case": "next",
            "titre": "Prochaine journée (après les dernières données disponibles)",
            "request": {
                "history_kw": [round(float(v), 4) for v in sample["power_kw"][-168:]],
                "end_timestamp": sample["timestamps"][-1],
            },
        }
    raise HTTPException(status_code=404, detail="Cas inconnu : utilisez case=last, avatar ou next.")


@app.get("/ml/demo", include_in_schema=False)
def ml_demo_page():
    return FileResponse(FRONT / "ml_demo.html", headers={"Cache-Control": "no-store"})


@app.get("/ml/demo/request", include_in_schema=False)
def ml_demo_request(case: str = "last"):
    return _exemple_requete(case)


@app.get("/ml/demo/history", include_in_schema=False)
def ml_demo_history(end_timestamp: str):
    """Historique (168 h) précédant une date, pour réutiliser un JSON de résultat (ex. avatar_sample.json)."""
    return {"request": _requete_depuis_historique(end_timestamp)}
