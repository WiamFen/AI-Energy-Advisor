
"""Gestion multi-fournisseurs LLM :
Ollama, OpenRouter, OpenAI et DeepSeek."""

import json
import os
from pathlib import Path

import requests
from dotenv import load_dotenv

load_dotenv(Path(__file__).with_name(".env"))

FOURNISSEUR = os.getenv("LLM_PROVIDER", "ollama").lower()

CONFIG = {
    "ollama": {
        "url": os.getenv(
            "OLLAMA_URL",
            "http://localhost:11434/api/chat"
        ),
        "modele": os.getenv("OLLAMA_MODEL", "llama3.2:3b"),
        "cle": None
    },
    "openrouter": {
        "url": "https://openrouter.ai/api/v1/chat/completions",
        "modele": os.getenv("OPENROUTER_MODEL", "openrouter/free"),
        "cle": os.getenv("OPENROUTER_API_KEY")
    },
    "openai": {
        "url": "https://api.openai.com/v1/chat/completions",
        "modele": os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
        "cle": os.getenv("OPENAI_API_KEY")
    },
    "deepseek": {
        "url": "https://api.deepseek.com/chat/completions",
        "modele": os.getenv("DEEPSEEK_MODEL", "deepseek-flash"),
        "cle": os.getenv("DEEPSEEK_API_KEY")
    }
}


def generer(systeme, utilisateur, fournisseur=None):
    """Génère une réponse JSON avec le fournisseur sélectionné."""

    fournisseur = (fournisseur or FOURNISSEUR).lower()

    if fournisseur not in CONFIG:
        raise ValueError(
            f"Fournisseur inconnu : {fournisseur}. "
            f"Choix disponibles : {list(CONFIG.keys())}"
        )

    if not systeme or not utilisateur:
        raise ValueError("Les messages ne peuvent pas être vides.")

    config = CONFIG[fournisseur]

    headers = {
        "Content-Type": "application/json"
    }

    if fournisseur != "ollama":

        if not config["cle"]:
            raise RuntimeError(
                f"La clé API de {fournisseur} est absente du fichier .env."
            )

        headers["Authorization"] = f"Bearer {config['cle']}"

        if fournisseur == "openrouter":
            headers["HTTP-Referer"] = "https://localhost"
            headers["X-Title"] = "AI Energy Advisor"

    messages = [
        {"role": "system", "content": systeme},
        {"role": "user", "content": utilisateur}
    ]

    if fournisseur == "ollama":

        payload = {
            "model": config["modele"],
            "stream": False,
            "format": "json",
            "options": {
                "temperature": 0.1,
                "num_ctx": 8192
            },
            "messages": messages
        }

    else:

        payload = {
            "model": config["modele"],
            "stream": False,
            "temperature": 0.1,
            "max_tokens": 1500,
            "response_format": {"type": "json_object"},
            "messages": messages
        }

    try:

        reponse = requests.post(
            config["url"],
            headers=headers,
            json=payload,
            timeout=180
        )

        reponse.raise_for_status()
        donnees = reponse.json()

        # Extraction de la réponse
        if fournisseur == "ollama":

            contenu = donnees["message"]["content"]

        else:

            if fournisseur == "openrouter":
                print("\n===== DEBUG OPENROUTER =====")
                print("Modèle retourné :", donnees.get("model"))

            choix = donnees.get("choices", [])

            if not choix:
                raise ValueError(
                    "Le fournisseur n'a retourné aucun choix."
                )

            premier_choix = choix[0]
            message = premier_choix.get("message", {})

            if fournisseur == "openrouter":
                print(
                    "Finish reason :",
                    premier_choix.get("finish_reason")
                )
                print("Clés du message :", list(message.keys()))

            contenu = message.get("content")

            if not contenu and fournisseur == "openrouter":
                print("Réponse brute :")
                print(json.dumps(
                    donnees,
                    ensure_ascii=False,
                    indent=2
                ))

        if not isinstance(contenu, str) or not contenu.strip():
            raise ValueError("Le modèle a retourné une réponse vide.")

        resultat = json.loads(contenu)

        if not isinstance(resultat, dict):
            raise ValueError("La réponse doit être un objet JSON.")

        return resultat

    except requests.exceptions.Timeout as erreur:
        raise RuntimeError(
            f"Délai dépassé avec {fournisseur}."
        ) from erreur

    except requests.exceptions.ConnectionError as erreur:
        raise RuntimeError(
            f"Connexion impossible avec {fournisseur}."
        ) from erreur

    except requests.exceptions.HTTPError as erreur:
        detail = (
            erreur.response.text[:500]
            if erreur.response is not None
            else str(erreur)
        )
        raise RuntimeError(
            f"Erreur HTTP {fournisseur} : {detail}"
        ) from erreur

    except (json.JSONDecodeError, KeyError, IndexError) as erreur:
        raise RuntimeError(
            f"Réponse invalide reçue de {fournisseur}."
        ) from erreur
