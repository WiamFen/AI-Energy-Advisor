"""E1 (bonus) - Détection d'anomalies par résidus : réel vs prévu."""
import numpy as np
import pandas as pd


def fit_residual_stats(actual_val, predicted_val):
    res = np.asarray(actual_val) - np.asarray(predicted_val)
    return float(res.mean()), float(res.std())


def detect_anomalies(actual, predicted, mu, sigma, k=3.0, index=None):
    res = np.asarray(actual) - np.asarray(predicted)
    z = (res - mu) / (sigma + 1e-9)
    return pd.DataFrame(
        {"actual": actual, "predicted": predicted, "residual": res, "z": z,
         "is_anomaly": np.abs(z) > k}, index=index)


def main(k=3.0):
    import joblib
    from tensorflow import keras
    from ml.evaluate import evaluate_all
    from ml.preprocessing import HOURLY_PATH, MODEL_PATH, SCALER_PATH, load_meta, prepare_datasets

    meta = load_meta()
    label = meta["cell"].upper()
    hourly = pd.read_csv(HOURLY_PATH, index_col=0, parse_dates=True)["power"]
    data, _ = prepare_datasets(hourly, window=meta["window"])
    scaler = joblib.load(SCALER_PATH)
    model = keras.models.load_model(MODEL_PATH)

    _, pv, yv = evaluate_all(model, data["val"], scaler, model_name=label)
    mu, sigma = fit_residual_stats(yv[:, 0], pv[label][:, 0])
    _, pt, yt = evaluate_all(model, data["test"], scaler, model_name=label)
    times = data["index"][data["test"]["t"]]
    res = detect_anomalies(yt[:, 0], pt[label][:, 0], mu, sigma, k=k, index=times)
    print(f"{int(res['is_anomaly'].sum())} anomalies sur {len(res)} heures de test (k={k})")
    print(res[res["is_anomaly"]].sort_values("z", key=abs, ascending=False).head(10).round(3))


if __name__ == "__main__":
    main()
