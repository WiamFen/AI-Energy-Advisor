
## E1 - Prévision de consommation (ml/predict.py)

**Python** : `from ml.predict import predict`

    predict(history_kw: list[float], end_timestamp: str) -> dict

- `history_kw` : conso HORAIRE en kW, au moins `window` dernières valeurs (48 ou 168 selon le modèle gagnant)
- `end_timestamp` : horodatage de la dernière valeur (ex. `"2010-11-20 23:00"`)
- retour : `{"timestamps": [24 ISO], "forecast_kw": [24 floats >= 0]}`

**HTTP**
- `GET /ml/health` -> `{"status":"ok","window":..., "horizon":24, "cell":..., "units":...}`
- `POST /ml/predict` body `{"history_kw":[...], "end_timestamp":"2010-11-20T23:00:00"}`
- 422 si historique trop court, 503 si le modèle n'est pas entraîné

Unités : kW (puissance moyenne sur l'heure). Pour l'énergie : kWh = somme des kW sur les heures (pas de 1 h).
