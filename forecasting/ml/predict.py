"""E1 - Interface publique du modèle, utilisée par l'API et par E3 (simulation).

    predict(history_kw, end_timestamp) -> {"timestamps": [...], "forecast_kw": [...]}

history_kw     : consommation HORAIRE en kW, les `WINDOW` (48) dernières heures (ou plus)
end_timestamp  : horodatage de la DERNIÈRE valeur de history_kw (ex. "2010-11-20 23:00")
"""
import json
from functools import lru_cache

import joblib
import numpy as np
import pandas as pd

from ml.preprocessing import (
    HORIZON, META_PATH, MODEL_PATH, SCALER_PATH, WINDOW, build_input_window, inverse,
)


@lru_cache(maxsize=1)
def _load():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Modèle introuvable : {MODEL_PATH}. Lance d'abord l'entraînement.")
    scaler = joblib.load(SCALER_PATH)
    meta = json.loads(META_PATH.read_text())
    try:
        # Inférence NumPy directe : rapide et sans dépendre de TensorFlow
        # (dont la DLL peut être bloquée par une politique de sécurité Windows).
        from ml.gru_numpy import load_model_numpy

        model = load_model_numpy(MODEL_PATH)
    except Exception:
        # Architecture non gérée par gru_numpy : on passe par Keras/TensorFlow.
        from tensorflow import keras

        model = keras.models.load_model(MODEL_PATH)
    return model, scaler, meta


def predict(history_kw, end_timestamp):
    model, scaler, meta = _load()
    x, last_ts = build_input_window(history_kw, end_timestamp, scaler, meta["window"])
    forecast = np.clip(inverse(scaler, model.predict(x, verbose=0))[0], 0, None)  # kW >= 0
    times = pd.date_range(last_ts + pd.Timedelta(hours=1), periods=meta["horizon"], freq="h")
    return {
        "timestamps": [t.isoformat() for t in times],
        "forecast_kw": [round(float(v), 4) for v in forecast],
    }
