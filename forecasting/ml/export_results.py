"""E1 - python -m ml.export_results
Écrit les résultats de la partie ML pour E2/E3/E4 dans docs/api/ml_exports/ (CSV + JSON)."""
import json
import shutil

import joblib
import numpy as np
import pandas as pd

from ml.evaluate import evaluate_all, mae, rmse, smape
from ml.preprocessing import (HORIZON, HOURLY_PATH, ML_DIR, MODEL_PATH, SCALER_PATH,
                              load_meta, prepare_datasets)

OUT = ML_DIR.parents[1] / "docs" / "api" / "ml_exports"


def mape(y, p, min_actual=0.2):
    """MAPE (%) calculée seulement là où la conso réelle >= 0.2 kW (sinon la division par ~0 la fait exploser)."""
    m = y >= min_actual
    return float(np.mean(np.abs(y[m] - p[m]) / y[m]) * 100)


def dump(name, obj):
    (OUT / name).write_text(json.dumps(obj, indent=2, ensure_ascii=False))


def main():
    from tensorflow import keras

    meta = load_meta()
    label = meta["cell"].upper()
    hourly = pd.read_csv(HOURLY_PATH, index_col=0, parse_dates=True)["power"]
    data, _ = prepare_datasets(hourly, window=meta["window"])
    scaler = joblib.load(SCALER_PATH)
    model = keras.models.load_model(MODEL_PATH)
    _, preds, y_kw = evaluate_all(model, data["test"], scaler, model_name=label)
    OUT.mkdir(parents=True, exist_ok=True)

    # 1) Données prétraitées (horaires, nettoyées) : CSV complet + petit extrait JSON
    shutil.copy(HOURLY_PATH, OUT / "processed_hourly.csv")
    last = hourly.iloc[-168:]
    dump("processed_sample_last7days.json", {
        "unit": "kW", "frequency": "1 heure",
        "timestamps": [t.isoformat() for t in last.index],
        "power_kw": [round(float(v), 4) for v in last.values],
    })

    # 2) Métriques d'évaluation (sur le TEST)
    results = {name: {"MAE": round(mae(y_kw, p), 4), "RMSE": round(rmse(y_kw, p), 4),
                      "sMAPE_pct": round(smape(y_kw, p), 2), "MAPE_pct": round(mape(y_kw, p), 2)}
               for name, p in preds.items()}
    dump("metrics.json", {
        "split": "test (période la plus récente, jamais vue à l'entraînement)", "unit": "kW",
        "model": {"type": label, "window_hours": meta["window"], "units": meta["units"],
                  "horizon_hours": HORIZON},
        "note_mape": "MAPE calculée seulement où la conso réelle >= 0.2 kW (sinon instable)",
        "results": results,
    })

    # 3) Réel vs prédit : une prévision de 24 h par jour du test, en partant de minuit
    t_idx = data["test"]["t"]
    days = [i for i, t in enumerate(t_idx) if data["index"][t].hour == 0]
    rows, daily, peaks = [], [], []
    for i in days:
        ts = data["index"][t_idx[i]: t_idx[i] + HORIZON]
        a, p = y_kw[i], preds[label][i]
        rows += [{"timestamp": ts[k].isoformat(), "actual_kw": round(float(a[k]), 4),
                  "predicted_kw": round(float(p[k]), 4)} for k in range(HORIZON)]
        daily.append({"date": ts[0].date().isoformat(),
                      "timestamps": [t.isoformat() for t in ts],
                      "actual_kw": [round(float(v), 4) for v in a],
                      "predicted_kw": [round(float(v), 4) for v in p]})
        # 4) Pics de consommation du jour (réel vs prévu)
        ia, ip = int(a.argmax()), int(p.argmax())
        peaks.append({"date": ts[0].date().isoformat(),
                      "actual_peak": {"time": ts[ia].strftime("%H:%M"), "kw": round(float(a[ia]), 3)},
                      "predicted_peak": {"time": ts[ip].strftime("%H:%M"), "kw": round(float(p[ip]), 3)},
                      "peak_hour_error_h": abs(ia - ip)})
    pd.DataFrame(rows).to_csv(OUT / "test_actual_vs_predicted.csv", index=False)
    dump("forecast_vs_actual_last7days.json", {"unit": "kW", "model": label, "days": daily[-7:]})

    within1 = float(np.mean([d["peak_hour_error_h"] <= 1 for d in peaks]) * 100)
    dump("peaks.json", {
        "description": "Pic de consommation de chaque jour du test : réel vs prévu",
        "summary": {"days": len(peaks), "pct_days_peak_hour_within_1h": round(within1, 1)},
        "days": peaks,
    })

    print("Écrit dans", OUT)
    for f in sorted(OUT.iterdir()):
        print(f"  {f.name:40s} {f.stat().st_size/1024:8.1f} Ko")
    print(f"Pic prévu à ±1 h du pic réel : {within1:.1f} % des jours")


if __name__ == "__main__":
    main()