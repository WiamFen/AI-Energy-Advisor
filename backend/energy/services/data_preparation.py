import pandas as pd


def prepare_energy_data(input_path, output_path):
    df = pd.read_csv(input_path)

    df = df.rename(columns={
        "datetime": "timestamp",
        "power": "power_kw"
    })

    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df["duration_hours"] = 1.0

    df = df[[
        "timestamp",
        "power_kw",
        "duration_hours"
    ]]

    df.to_csv(output_path, index=False)

    return df