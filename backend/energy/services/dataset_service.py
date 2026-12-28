from pathlib import Path
import pandas as pd


DATASET_PATH = (
    Path(__file__).resolve().parents[1]
    / "data"
    / "processed_consumption.csv"
)


def load_consumption_dataset():
    if not DATASET_PATH.exists():
        raise FileNotFoundError(
            f"Energy dataset not found: {DATASET_PATH}"
        )

    df = pd.read_csv(DATASET_PATH)

    required_columns = {
        "timestamp",
        "power_kw",
        "duration_hours",
    }

    if not required_columns.issubset(df.columns):
        raise ValueError("Invalid energy dataset format.")

    if df.empty:
        raise ValueError("Energy dataset is empty.")

    return df.to_dict(orient="records")