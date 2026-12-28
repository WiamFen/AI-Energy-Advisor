from backend.energy.services.data_preparation import prepare_energy_data

prepare_energy_data(
    "docs/api/ml_exports/processed_hourly.csv",
    "backend/energy/data/processed_consumption.csv"
)

print("dataset nettoyé successfully adapted for scenarios.")