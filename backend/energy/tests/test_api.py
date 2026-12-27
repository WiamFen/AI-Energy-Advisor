
from fastapi.testclient import TestClient

from backend.energy.main import app

client = TestClient(app)

SAMPLE_DATA = [
    {
        "timestamp": f"2026-12-01 {hour}:00:00",
        "power_kw": power,
        "duration_hours": 1
    }
    for hour, power in [
        ("18", 1.0),
        ("19", 2.0),
        ("20", 3.0),
        ("21", 2.0),
        ("22", 1.0),
    ]
]


def test_energy_health():
    response = client.get("/energy/health")

    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_reduction_endpoint():
    response = client.post(
        "/energy/simulate/reduction",
        json={
            "consumption_data": SAMPLE_DATA,
            "reduction_percent": 10,
            "scenario_name": "Test reduction",
        },
    )

    assert response.status_code == 200

    result = response.json()
    assert result["baseline"]["total_energy_kwh"] == 9
    assert result["scenario"]["total_energy_kwh"] == 8.1
    assert result["savings"]["energy_kwh"] == 0.9


def test_load_shifting_endpoint():
    response = client.post(
        "/energy/simulate/load-shifting",
        json={
            "consumption_data": SAMPLE_DATA,
            "peak_hours": [19, 20, 21],
            "off_peak_hours": [18, 22],
            "shift_percent": 20,
        },
    )

    assert response.status_code == 200

    result = response.json()
    assert result["baseline"]["total_energy_kwh"] == 9
    assert result["scenario"]["total_energy_kwh"] == 9


def test_comparison_endpoint():
    response = client.post(
        "/energy/compare",
        json={
            "consumption_data": SAMPLE_DATA,
            "reduction_percent": 10,
            "peak_hours": [19, 20, 21],
            "off_peak_hours": [18, 22],
            "shift_percent": 20,
        },
    )

    assert response.status_code == 200

    result = response.json()
    assert result["baseline"]["total_energy_kwh"] == 9
    assert result["reduction"]["metrics"]["total_energy_kwh"] == 8.1
    assert result["load_shifting"]["metrics"]["total_energy_kwh"] == 9


def test_reduction_rejects_invalid_percentage():
    response = client.post(
        "/energy/simulate/reduction",
        json={
            "consumption_data": SAMPLE_DATA,
            "reduction_percent": 150,
        },
    )

    assert response.status_code == 422
