
"""Tests fonctionnels du conseiller énergétique."""

from rag_pipeline import ask

questions = [
    "Comment réduire une pointe de consommation en soirée ?",

    "Comment économiser l'électricité avec un climatiseur ?",

    "Comment réduire la consommation d'un chauffe-eau ?",

    "Quels sont les gestes pour réduire la consommation des appareils en veille ?",

    "Quelle est la consommation exacte de mon réfrigérateur ?"
]

for question in questions:

    print("\n" + "=" * 70)
    print("QUESTION :", question)
    print("=" * 70)

    try:
        resultat = ask(question)

        print("RÉPONSE :", resultat["answer"])
        print("SOURCES :", resultat["sources"])

    except Exception as erreur:
        print("ERREUR :", erreur)
