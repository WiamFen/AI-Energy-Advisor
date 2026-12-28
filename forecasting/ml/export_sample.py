"""Génère des fichiers JSON d'exemple à partir du vrai modèle, pour les tests de l'avatar et de l'API.

    python -m ml.export_sample                          # fin de l'historique : 2010-11-20 17:00
    python -m ml.export_sample --end "2010-11-15 17:00"

Fichiers écrits dans docs/api/samples/ :
    predict_request.json   corps à envoyer à POST /ml/predict
    predict_response.json  réponse de predict() pour cette requête
    avatar_sample.json     version allégée pour l'avatar : prévision, valeurs réelles, pointe du soir
"""
import argparse
import json

import pandas as pd

from ml.predict import _load, predict
from ml.preprocessing import HOURLY_PATH, ML_DIR

OUT_DIR = ML_DIR.parents[1] / "docs" / "api" / "samples"


def main(end="2010-11-20 17:00"):
    window = _load()[2]["window"]
    s = pd.read_csv(HOURLY_PATH, index_col=0, parse_dates=True)["power"]
    end_ts = pd.Timestamp(end)
    if end_ts not in s.index:
        raise SystemExit(f"{end_ts} absent du dataset horaire ({s.index.min()} -> {s.index.max()})")

    history = s.loc[:end_ts].iloc[-window:]
    if len(history) < window:
        raise SystemExit(f"Historique trop court : {len(history)} valeurs, {window} attendues.")

    request = {
        "history_kw": [round(float(v), 4) for v in history.values],
        "end_timestamp": end_ts.isoformat(),
    }
    response = predict(request["history_kw"], request["end_timestamp"])

    future = s.loc[end_ts + pd.Timedelta(hours=1): end_ts + pd.Timedelta(hours=24)]
    actual = [round(float(v), 4) for v in future.values] if len(future) == 24 else None

    forecast = pd.Series(response["forecast_kw"], index=pd.to_datetime(response["timestamps"]))
    evening = forecast[(forecast.index.hour >= 18) & (forecast.index.hour <= 22)]
    peak = {
        "timestamp": evening.idxmax().isoformat(),
        "forecast_kw": round(float(evening.max()), 4),
    }

    avatar = {
        "description": "Prévision réelle du modèle sur 24 h, valeurs réelles correspondantes et pointe du soir (18 h à 22 h).",
        "unit": "kW (puissance moyenne sur l'heure)",
        "end_timestamp": request["end_timestamp"],
        "timestamps": response["timestamps"],
        "forecast_kw": response["forecast_kw"],
        "actual_kw": actual,
        "evening_peak": peak,
    }

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "predict_request.json").write_text(json.dumps(request, indent=2))
    (OUT_DIR / "predict_response.json").write_text(json.dumps(response, indent=2))
    (OUT_DIR / "avatar_sample.json").write_text(json.dumps(avatar, indent=2, ensure_ascii=False))
    print("Fichiers écrits dans", OUT_DIR)
    print("Pointe du soir prévue :", peak)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--end", default="2010-11-20 17:00")
    main(ap.parse_args().end)