
"""Teste le RAG sur plusieurs questions et sauvegarde les réponses."""

import json
from pathlib import Path

from rag_pipeline import ask


QUESTIONS = [
    "Comment réduire la consommation des appareils en veille ?",
    "Quels appareils consomment le plus d'électricité ?",
    "Comment réduire la consommation du chauffage ?",
    "Comment utiliser efficacement la climatisation ?",
    "Comment économiser l'électricité du chauffe-eau ?",
    "Comment réduire la consommation de l'éclairage ?",
    "Comment limiter la consommation pendant les heures de pointe ?",
    "Quels gestes permettent de réaliser des économies d'énergie ?",
    "Pourquoi faut-il éteindre les appareils inutilisés ?"
]


def main():

    reponses = []

    for i, question in enumerate(QUESTIONS, start=1):

        print(f"\n===== QUESTION {i}/{len(QUESTIONS)} =====")
        print(question)

        try:
            resultat = ask(question)
            reponses.append(resultat)

            print("Réponse :", resultat["answer"])
            print("Sources :", resultat["sources"])

        except Exception as erreur:
            print("ERREUR :", erreur)

            reponses.append({
                "question": question,
                "answer": "Une erreur est survenue lors du traitement.",
                "language": "fr",
                "sources": [],
                "error": str(erreur)
            })

    fichier_sortie = Path(__file__).parent / "reponses_avatar.json"

    with open(fichier_sortie, "w", encoding="utf-8") as fichier:
        json.dump(
            reponses,
            fichier,
            ensure_ascii=False,
            indent=2
        )

    print("\n===== TEST TERMINÉ =====")
    print("Questions :", len(QUESTIONS))
    print("Réponses générées :", len(reponses))
    print("Fichier :", fichier_sortie)


if __name__ == "__main__":
    main()
