"""E1 - Préparation des données : chargement, nettoyage, passage en horaire, fenêtres."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

# ---------- Chemins ----------
ML_DIR = Path(__file__).resolve().parent
RAW_PATH = ML_DIR / "data" / "raw" / "household_power_consumption.txt"
HOURLY_PATH = ML_DIR / "data" / "processed" / "hourly.csv"
MODEL_PATH = ML_DIR / "models" / "best_model.keras"
SCALER_PATH = ML_DIR / "models" / "scaler.joblib"
META_PATH = ML_DIR / "models" / "meta.json"

# ---------- Paramètres du problème ----------
TARGET = "Global_active_power"   # kW
WINDOW = 48                      # historique donné au modèle (heures)
HORIZON = 24                     # prévision demandée (heures)
FEATURES = ["power", "hour_sin", "hour_cos", "dow_sin", "dow_cos"]

def load_meta() -> dict:
    """Paramètres du modèle entraîné (window, horizon, cell, units)."""
    if META_PATH.exists():
        return json.loads(META_PATH.read_text())
    return {"window": WINDOW, "horizon": HORIZON, "cell": "gru", "units": 64}

def load_raw(path=RAW_PATH) -> pd.DataFrame:
    """Charge le .txt UCI et construit l'index datetime (format JOUR/MOIS/ANNÉE)."""
    df = pd.read_csv(path, sep=";", na_values=["?"], low_memory=False)
    df["datetime"] = pd.to_datetime(
        df["Date"] + " " + df["Time"], format="%d/%m/%Y %H:%M:%S"
    )
    return df.drop(columns=["Date", "Time"]).set_index("datetime").sort_index()


def to_hourly(df: pd.DataFrame, max_gap_hours: int = 48) -> pd.Series:
    """Minute -> heure (moyenne), puis comblement des trous.

    - trous courts (<= max_gap_hours) : interpolation temporelle
    - trous longs : moyenne du même (jour de semaine, heure)
    """
    s = df[TARGET].astype(float).resample("h").mean()
    s = s.interpolate(method="time", limit=max_gap_hours, limit_area="inside")
    if s.isna().any():
        profile = s.groupby([s.index.dayofweek, s.index.hour]).transform("mean")
        s = s.fillna(profile)
    s.name = "power"
    return s


def add_time_features(s: pd.Series) -> pd.DataFrame:
    """Ajoute l'heure et le jour de semaine sous forme cyclique (sin/cos)."""
    idx = s.index
    return pd.DataFrame(
        {
            "power": s.values,
            "hour_sin": np.sin(2 * np.pi * idx.hour / 24),
            "hour_cos": np.cos(2 * np.pi * idx.hour / 24),
            "dow_sin": np.sin(2 * np.pi * idx.dayofweek / 7),
            "dow_cos": np.cos(2 * np.pi * idx.dayofweek / 7),
        },
        index=idx,
    )


def make_windows(values, window, horizon, seg_start, seg_end):
    """Fenêtres glissantes. Les CIBLES sont toujours dans [seg_start, seg_end).

    X[i] = values[t-window : t]          (le passé)
    y[i] = values[t : t+horizon, 0]      (la puissance des `horizon` heures suivantes)
    """
    X, y, ts = [], [], []
    for t in range(max(seg_start, window), seg_end - horizon + 1):
        X.append(values[t - window : t])
        y.append(values[t : t + horizon, 0])
        ts.append(t)
    return np.array(X, dtype="float32"), np.array(y, dtype="float32"), np.array(ts)


def prepare_datasets(s, window=WINDOW, horizon=HORIZON, train_frac=0.70, val_frac=0.15):
    """Split CHRONOLOGIQUE + scaler ajusté sur le train uniquement."""
    n = len(s)
    i_tr = int(n * train_frac)
    i_va = int(n * (train_frac + val_frac))

    feats = add_time_features(s)
    scaler = StandardScaler().fit(feats[["power"]].iloc[:i_tr].values)   # train seulement !
    scaled = feats.copy()
    scaled["power"] = scaler.transform(feats[["power"]].values)
    values = scaled[FEATURES].values.astype("float32")

    bounds = {"train": (0, i_tr), "val": (i_tr, i_va), "test": (i_va, n)}
    data = {"index": s.index, "bounds": bounds}
    for name, (a, b) in bounds.items():
        X, y, t = make_windows(values, window, horizon, a, b)
        data[name] = {"X": X, "y": y, "t": t}
    return data, scaler


def inverse(scaler, arr):
    """Remet des valeurs normalisées en kW (garde la forme)."""
    arr = np.asarray(arr)
    return scaler.inverse_transform(arr.reshape(-1, 1)).reshape(arr.shape)


def build_input_window(history_kw, end_timestamp, scaler, window=WINDOW):
    """Construit l'entrée du modèle (1, window, n_features) à partir de kW bruts."""
    hist = np.asarray(history_kw, dtype="float64")[-window:]
    if len(hist) < window:
        raise ValueError(f"Il faut au moins {window} valeurs horaires (reçu {len(hist)}).")
    idx = pd.date_range(end=pd.Timestamp(end_timestamp), periods=window, freq="h")
    feats = add_time_features(pd.Series(hist, index=idx))
    feats["power"] = scaler.transform(feats[["power"]].values)
    return feats[FEATURES].values.astype("float32")[None, ...], idx[-1]
