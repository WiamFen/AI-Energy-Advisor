"""E1 - Entraînement du modèle de prévision (GRU ou LSTM).

    python -m ml.train                                   # GRU, fenêtre 48 h
    python -m ml.train --window 168 --cell lstm --units 128
"""
import argparse
import json

import joblib
import pandas as pd

from ml.preprocessing import (
    FEATURES, HORIZON, HOURLY_PATH, META_PATH, MODEL_PATH, RAW_PATH,
    SCALER_PATH, WINDOW, load_raw, prepare_datasets, to_hourly,
)


def build_model(window=WINDOW, n_features=len(FEATURES), horizon=HORIZON,
                units=64, dropout=0.2, cell="gru"):
    from tensorflow import keras
    from tensorflow.keras import layers

    Rnn = layers.GRU if cell == "gru" else layers.LSTM
    model = keras.Sequential([
        layers.Input(shape=(window, n_features)),
        Rnn(units),
        layers.Dropout(dropout),
        layers.Dense(horizon),          # prévoit les 24 prochaines heures d'un coup
    ])
    model.compile(optimizer=keras.optimizers.Adam(1e-3), loss="mae")
    return model


def train(data, epochs=30, batch_size=64, model_path=MODEL_PATH, window=WINDOW, **model_kwargs):
    from tensorflow import keras

    model_path.parent.mkdir(parents=True, exist_ok=True)
    keras.utils.set_random_seed(42)
    model = build_model(window=window, **model_kwargs)
    callbacks = [
        keras.callbacks.EarlyStopping(patience=5, restore_best_weights=True),
        keras.callbacks.ReduceLROnPlateau(factor=0.5, patience=3),   # baisse le learning rate si ça stagne
        keras.callbacks.ModelCheckpoint(str(model_path), save_best_only=True),
    ]
    history = model.fit(
        data["train"]["X"], data["train"]["y"],
        validation_data=(data["val"]["X"], data["val"]["y"]),
        epochs=epochs, batch_size=batch_size, callbacks=callbacks, verbose=2,
    )
    return model, history


def save_artifacts(scaler, window=WINDOW, cell="gru", units=64):
    joblib.dump(scaler, SCALER_PATH)
    META_PATH.write_text(json.dumps({
        "window": window, "horizon": HORIZON, "features": FEATURES,
        "cell": cell, "units": units,
    }))


def read_hourly():
    if HOURLY_PATH.exists():
        return pd.read_csv(HOURLY_PATH, index_col=0, parse_dates=True)["power"]
    s = to_hourly(load_raw(RAW_PATH))
    HOURLY_PATH.parent.mkdir(parents=True, exist_ok=True)
    s.to_csv(HOURLY_PATH)
    return s


def main(epochs=30, window=WINDOW, cell="gru", units=64):
    s = read_hourly()
    data, scaler = prepare_datasets(s, window=window)
    print({k: data[k]["X"].shape for k in ("train", "val", "test")})
    model, _ = train(data, epochs=epochs, window=window, cell=cell, units=units)
    save_artifacts(scaler, window, cell, units)
    print("Modèle sauvegardé :", MODEL_PATH)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--window", type=int, default=WINDOW)
    ap.add_argument("--cell", choices=["gru", "lstm"], default="gru")
    ap.add_argument("--units", type=int, default=64)
    a = ap.parse_args()
    main(a.epochs, a.window, a.cell, a.units)