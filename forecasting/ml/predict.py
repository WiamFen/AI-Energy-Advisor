

import json
from functools import lru_cache

import joblib
import numpy as np
import pandas as pd

from ml.preprocessing import (
    HOURLY_PATH,
    META_PATH,
    MODEL_PATH,
    SCALER_PATH,
    build_input_window,
    inverse,
)


@lru_cache(maxsize=1)
def _load():
    """Charge le modèle entraîné, le scaler et les métadonnées."""

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Modèle introuvable : {MODEL_PATH}. Lance d'abord l'entraînement."
        )

    if not SCALER_PATH.exists():
        raise FileNotFoundError(
            f"Scaler introuvable : {SCALER_PATH}."
        )

    if not META_PATH.exists():
        raise FileNotFoundError(
            f"Métadonnées introuvables : {META_PATH}."
        )

    from tensorflow import keras

    model = keras.models.load_model(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)
    meta = json.loads(META_PATH.read_text())

    return model, scaler, meta


def predict():
    """Charge l'historique et prédit les prochaines heures."""

    # 1. Charger le modèle et ses paramètres
    model, scaler, meta = _load()

    window = meta["window"]
    horizon = meta["horizon"]

    # 2. Vérifier et charger le dataset horaire
    if not HOURLY_PATH.exists():
        raise FileNotFoundError(
            f"Dataset introuvable : {HOURLY_PATH}."
        )

    df = pd.read_csv(
        HOURLY_PATH,
        parse_dates=["datetime"]
    )

    # 3. Vérifier les colonnes nécessaires
    required_columns = {"datetime", "power"}

    if not required_columns.issubset(df.columns):
        raise ValueError(
            f"Colonnes manquantes dans hourly.csv : {required_columns}."
        )

    # 4. Trier chronologiquement
    df = df.sort_values("datetime").reset_index(drop=True)

    # 5. Sélectionner les dernières observations
    history = df.tail(window)

    if len(history) < window:
        raise ValueError(
            f"Il faut au moins {window} observations horaires "
            f"(reçu {len(history)})."
        )

    # 6. Extraire les consommations et le dernier timestamp
    history_kw = history["power"].to_numpy(dtype="float64")
    end_timestamp = history["datetime"].iloc[-1]

    # 7. Vérifier la continuité horaire
    timestamps = pd.DatetimeIndex(history["datetime"])

    if not timestamps.is_monotonic_increasing:
        raise ValueError("Les timestamps doivent être chronologiques.")

    if timestamps.has_duplicates:
        raise ValueError("Des timestamps dupliqués ont été détectés.")

    differences = timestamps.to_series().diff().dropna()

    if not (differences == pd.Timedelta(hours=1)).all():
        raise ValueError(
            "L'historique doit contenir des observations consécutives "
            "espacées exactement d'une heure."
        )

    if not np.isfinite(history_kw).all():
        raise ValueError("L'historique contient des valeurs invalides.")

    # 8. Construire la fenêtre d'entrée du GRU
    x, last_ts = build_input_window(
        history_kw,
        end_timestamp,
        scaler,
        window
    )

    # 9. Effectuer la prédiction
    prediction_scaled = model.predict(x, verbose=0)

    forecast = np.clip(
        inverse(scaler, prediction_scaled)[0],
        0,
        None
    )

    # 10. Générer les timestamps des prochaines heures
    times = pd.date_range(
        start=last_ts + pd.Timedelta(hours=1),
        periods=horizon,
        freq="h"
    )

    # 11. Retourner les résultats
    return {
        "timestamps": [
            timestamp.isoformat() for timestamp in times
        ],
        "forecast_kw": [
            round(float(value), 4) for value in forecast
        ],
    }
