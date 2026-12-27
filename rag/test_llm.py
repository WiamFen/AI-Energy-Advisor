
"""Compare les fournisseurs LLM."""

import time
from llm import generer


systeme = """
Tu es un conseiller spécialisé en efficacité énergétique.

Tu dois répondre uniquement à partir du CONTEXTE fourni.
Ne complète pas avec tes connaissances générales.
Si le contexte ne contient pas la réponse, indique-le clairement.

Réponds uniquement en JSON avec :
{
    "answer": "Réponse en français",
    "language": "fr"
}
"""

contexte = """
Document : Guide des économies d'énergie
Page : 4

Conseil :
Utiliser une multiprise avec interrupteur permet
d'éteindre simultanément plusieurs équipements en veille.

Document : Guide de réduction de la facture électrique
Page : 12

Conseil :
Éteindre les appareils électroniques lorsqu'ils ne sont
pas utilisés permet de limiter leur consommation électrique.
"""

utilisateur = f"""
CONTEXTE DOCUMENTAIRE :
{contexte}

QUESTION :
Comment réduire la consommation électrique des appareils en veille ?
"""


for fournisseur in ["ollama", "openrouter"]:

    print(f"\n===== TEST {fournisseur.upper()} =====")

    debut = time.perf_counter()

    try:
        resultat = generer(
            systeme,
            utilisateur,
            fournisseur=fournisseur
        )

        duree = time.perf_counter() - debut

        print("Réponse :", resultat)
        print(f"Temps : {duree:.2f} secondes")

    except Exception as erreur:
        duree = time.perf_counter() - debut
        print("Erreur :", erreur)
        print(f"Temps avant erreur : {duree:.2f} secondes")
