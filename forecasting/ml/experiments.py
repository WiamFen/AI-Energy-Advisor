"""E1 - Compare plusieurs configurations et garde la meilleure (choisie sur la VALIDATION).

    python -m ml.experiments                 # toutes les configs (long)
    python -m ml.experiments --only gru168   # une seule config
    python -m ml.experiments --epochs 15     # moins d'epochs = plus rapide

Le TEST n'est regardé qu'UNE fois, pour le modèle gagnant (sinon on "triche" en choisissant sur le test).
"""
import argparse

import pandas as pd

from ml.evaluate import evaluate_all
from ml.preprocessing import MODEL_PATH, ML_DIR, prepare_datasets
from ml.train import read_hourly, save_artifacts, train

CONFIGS = {
    "gru48":      {"window": 48,  "cell": "gru",  "units": 64},    # version de départ
    "gru168":     {"window": 168, "cell": "gru",  "units": 64},    # 1 semaine d'historique
    "lstm168":    {"window": 168, "cell": "lstm", "units": 64},
    "gru168_128": {"window": 168, "cell": "gru",  "units": 128},
}


def main(epochs=30, only=None):
    hourly = read_hourly()
    names = [only] if only else list(CONFIGS)
    results, best = [], None

    for name in names:
        cfg = CONFIGS[name]
        print(f"\n##### {name} : {cfg}")
        data, scaler = prepare_datasets(hourly, window=cfg["window"])
        path = MODEL_PATH.parent / f"exp_{name}.keras"
        model, hist = train(data, epochs=epochs, model_path=path, **cfg)
        table, _, _ = evaluate_all(model, data["val"], scaler, model_name=name)
        results.append({"config": name, **cfg, "epochs_run": len(hist.history["loss"]),
                        "val_MAE": table.loc[name, "MAE"], "val_RMSE": table.loc[name, "RMSE"],
                        "val_MAE_saisonniere": table.loc["saisonnière (hier même heure)", "MAE"]})
        if best is None or results[-1]["val_MAE"] < best["val_MAE"]:
            best = {**results[-1], "model": model, "scaler": scaler, "data": data}
        path.unlink(missing_ok=True)

    res = pd.DataFrame(results).sort_values("val_MAE")
    print("\n=== Résultats sur la VALIDATION (kW) - plus bas = mieux ===")
    print(res.to_string(index=False))
    out = ML_DIR / "reports"
    out.mkdir(exist_ok=True)
    res.to_csv(out / "experiments_val.csv", index=False)

    print(f"\nMeilleure config : {best['config']}  -> sauvegarde dans {MODEL_PATH.name}")
    best["model"].save(MODEL_PATH)
    save_artifacts(best["scaler"], best["window"], best["cell"], best["units"])

    table, _, _ = evaluate_all(best["model"], best["data"]["test"], best["scaler"],
                               model_name=best["cell"].upper())
    print("\n=== TEST final du modèle gagnant (kW) ===")
    print(table)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--only", choices=list(CONFIGS))
    a = ap.parse_args()
    main(a.epochs, a.only)  