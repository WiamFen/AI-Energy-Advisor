"""E1 - Où le modèle se trompe : par heure, semaine/week-end, pointe du soir, mois.
    python -m ml.error_analysis
"""
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from tensorflow import keras

from ml.evaluate import evaluate_all
from ml.preprocessing import HOURLY_PATH, ML_DIR, MODEL_PATH, SCALER_PATH, load_meta, prepare_datasets


def main():
    meta = load_meta()
    label = meta["cell"].upper()
    hourly = pd.read_csv(HOURLY_PATH, index_col=0, parse_dates=True)["power"]
    data, _ = prepare_datasets(hourly, window=meta["window"])
    scaler = joblib.load(SCALER_PATH)
    model = keras.models.load_model(MODEL_PATH)
    _, preds, y = evaluate_all(model, data["test"], scaler, model_name=label)

    idx, t = data["index"], data["test"]["t"]
    H = y.shape[1]
    times = pd.DatetimeIndex([idx[ti + h] for ti in t for h in range(H)])
    df = pd.DataFrame({
        "real": y.ravel(),
        "gru": preds[label].ravel(),
        "hier": preds["saisonnière (hier même heure)"].ravel(),
    }, index=times)
    df["err_gru"] = (df["gru"] - df["real"]).abs()
    df["err_hier"] = (df["hier"] - df["real"]).abs()
    df["biais_gru"] = df["gru"] - df["real"]
    df["hour"] = df.index.hour
    df["week-end"] = df.index.dayofweek >= 5

    out = ML_DIR / "reports"
    out.mkdir(exist_ok=True)

    print("\n=== MAE par type de jour (kW) ===")
    print(df.groupby("week-end")[["err_gru", "err_hier"]].mean().rename(index={False: "semaine", True: "week-end"}).round(3))

    peak = df[df["hour"].between(18, 22)]
    print("\n=== Pointe du soir 18h-22h ===")
    print("MAE GRU  :", round(peak["err_gru"].mean(), 3), "| MAE hier :", round(peak["err_hier"].mean(), 3))
    print("Biais GRU (prévu - réel) :", round(peak["biais_gru"].mean(), 3), "kW  (négatif = le GRU sous-estime la pointe)")
    print("Conso réelle moyenne 18-22h :", round(peak["real"].mean(), 3), "kW | prévue :", round(peak["gru"].mean(), 3), "kW")

    by_hour = df.groupby("hour")[["err_gru", "err_hier"]].mean()
    print("\n=== 5 pires heures (MAE GRU) ===")
    print(by_hour["err_gru"].sort_values(ascending=False).head(5).round(3))

    print("\n=== MAE par mois ===")
    print(df.groupby(df.index.to_period("M"))[["err_gru", "err_hier"]].mean().round(3))

    by_hour.plot(figsize=(9, 3.5), title="MAE par heure du jour (test)")
    plt.ylabel("MAE (kW)"); plt.tight_layout()
    plt.savefig(out / "mae_by_hour_of_day.png", dpi=120); plt.close()

    mean_by_hour = df.groupby("hour")[["real", "gru"]].mean()
    mean_by_hour.plot(figsize=(9, 3.5), title="Réel vs GRU, moyenne par heure (test)")
    plt.ylabel("kW"); plt.tight_layout()
    plt.savefig(out / "real_vs_pred_by_hour.png", dpi=120); plt.close()
    print("\nGraphiques dans", out)


if __name__ == "__main__":
    main()
