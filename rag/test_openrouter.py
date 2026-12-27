
"""Test de connexion à OpenRouter."""

import os
import requests
from dotenv import load_dotenv

load_dotenv()

API_KEY = os.getenv("OPENROUTER_API_KEY")
MODELE = os.getenv("OPENROUTER_MODEL", "openrouter/free")

URL = "https://openrouter.ai/api/v1/chat/completions"


def tester_openrouter():

    if not API_KEY:
        raise ValueError("OPENROUTER_API_KEY introuvable dans .env")

    reponse = requests.post(
        URL,
        headers={
            "Authorization": f"Bearer {API_KEY}",
            "Content-Type": "application/json"
        },
        json={
            "model": MODELE,
            "stream": False,
            "messages": [
                {
                    "role": "system",
                    "content": (
                        "Tu es un conseiller énergétique. "
                        "Réponds en français sous forme de JSON "
                        "avec les champs answer et language."
                    )
                },
                {
                    "role": "user",
                    "content": "Comment réduire la consommation des appareils en veille ?"
                }
            ],
            "response_format": {"type": "json_object"}
        },
        timeout=180
    )

    reponse.raise_for_status()

    resultat = reponse.json()

    print("===== TEST OPENROUTER =====")
    print("Modèle utilisé :", resultat.get("model"))
    print("Réponse :", resultat["choices"][0]["message"]["content"])


if __name__ == "__main__":
    try:
        tester_openrouter()
    except requests.exceptions.HTTPError as erreur:
        print("Erreur HTTP :", erreur)
        print("Détails :", erreur.response.text)
    except Exception as erreur:
        print("Erreur :", erreur)
