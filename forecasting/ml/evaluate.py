"""E1 - Métriques + baselines. Tout est calculé en kW (pas en valeurs normalisées)."""
import numpy as np
import pandas as pd

from ml.preprocessing import inverse


def mae(y, p):
    return float(np.mean(np.abs(y - p)))


def rmse(y, p):
    return float(np.sqrt(np.mean((y - p) ** 2)))


def smape(y, p, eps=1e-8):
    return float(100 * np.mean(2 * np.abs(y - p) / (np.abs(y) + np.abs(p) + eps)))


def baseline_naive(history_kw, horizon):
    """Demain = la dernière valeur connue, répétée."""
    return np.repeat(history_kw[:, -1:], horizon, axis=1)


def baseline_seasonal(history_kw, horizon):
    """Demain = hier à la même heure."""
    cols = [history_kw[:, -24 + (h % 24)] for h in range(horizon)]
    return np.stack(cols, axis=1)


def baseline_weekly(history_kw, horizon):
    """Demain = la même heure, il y a 7 jours (demande une fenêtre >= 168 h)."""
    cols = [history_kw[:, -168 + h] for h in range(horizon)]
    return np.stack(cols, axis=1)


def evaluate_all(model, split, scaler, model_name="GRU"):
    """Compare modèle vs baselines sur un split ('val' ou 'test'). Retourne (tableau, prédictions, réel en kW)."""
    X, y = split["X"], split["y"]
    y_kw = inverse(scaler, y)
    hist_kw = inverse(scaler, X[:, :, 0])
    horizon = y.shape[1]

    preds = {
        "naive (dernière valeur)": baseline_naive(hist_kw, horizon),
        "saisonnière (hier même heure)": baseline_seasonal(hist_kw, horizon),
    }
    if X.shape[1] >= 168:
        preds["hebdo (même heure sem. dernière)"] = baseline_weekly(hist_kw, horizon)
    preds[model_name] = inverse(scaler, model.predict(X, verbose=0))

    rows = {name: {"MAE": mae(y_kw, p), "RMSE": rmse(y_kw, p), "sMAPE %": smape(y_kw, p)}
            for name, p in preds.items()}
    return pd.DataFrame(rows).T.round(3), preds, y_kw


def mae_by_horizon(y_kw, pred_kw):
    """Erreur selon la distance de prévision (+1 h ... +24 h)."""
    return np.mean(np.abs(y_kw - pred_kw), axis=0)


def main():
    """python -m ml.evaluate : modèle vs baselines sur le TEST + graphiques dans ml/reports/."""
    import joblib
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from tensorflow import keras

    from ml.preprocessing import (HORIZON, HOURLY_PATH, ML_DIR, MODEL_PATH, SCALER_PATH,
                                  load_meta, prepare_datasets)

    meta = load_meta()
    label = meta["cell"].upper()
    hourly = pd.read_csv(HOURLY_PATH, index_col=0, parse_dates=True)["power"]
    data, scaler = prepare_datasets(hourly, window=meta["window"])
    saved = joblib.load(SCALER_PATH)
    assert np.allclose(saved.mean_, scaler.mean_), "Le scaler sauvegardé ne correspond pas aux données."
    model = keras.models.load_model(MODEL_PATH)

    table, preds, y_kw = evaluate_all(model, data["test"], saved, model_name=label)
    print(f"\n=== TEST (kW) - modèle : {label}, fenêtre {meta['window']} h, {meta['units']} unités ===")
    print(table)

    out = ML_DIR / "reports"
    out.mkdir(exist_ok=True)
    table.to_csv(out / "test_metrics.csv")

    plt.figure(figsize=(9, 3.5))
    for name, p in preds.items():
        plt.plot(range(1, HORIZON + 1), mae_by_horizon(y_kw, p), label=name)
    plt.xlabel("heures dans le futur"); plt.ylabel("MAE (kW)"); plt.legend()
    plt.tight_layout(); plt.savefig(out / "mae_by_horizon.png", dpi=120); plt.close()

    t_idx = data["test"]["t"]
    starts = [i for i, t in enumerate(t_idx) if data["index"][t].hour == 0][:3]
    fig, axes = plt.subplots(len(starts), 1, figsize=(11, 3 * len(starts)), sharey=True)
    for ax, i in zip(np.atleast_1d(axes), starts):
        idx = data["index"][t_idx[i]: t_idx[i] + HORIZON]
        ax.plot(idx, y_kw[i], label="réel", color="black")
        ax.plot(idx, preds[label][i], label=label)
        ax.plot(idx, preds["saisonnière (hier même heure)"][i], "--", label="hier")
        ax.set_ylabel("kW")
    np.atleast_1d(axes)[0].legend()
    plt.tight_layout(); plt.savefig(out / "forecast_examples.png", dpi=120); plt.close()
    print("\nFichiers écrits dans", out)


if __name__ == "__main__":
    main()