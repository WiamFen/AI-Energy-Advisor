
"""Évaluation de la recherche documentaire."""

import retrieval

questions = [
    "Comment économiser l'électricité avec un climatiseur ?",
    "Comment réduire la consommation d'un chauffe-eau ?",
    "Comment réduire la consommation des appareils en veille ?",
    "Pourquoi faut-il éviter les pics de consommation ?",
    "Quels sont les horaires exacts des heures creuses au Maroc ?",
    "Comment améliorer l'isolation thermique d'une maison ?",
    "Pourquoi réduire sa consommation lorsque le réseau électrique est fortement sollicité ?",
    "Quels gestes permettent de limiter la consommation électrique pendant les périodes de forte demande ?"
]

for question in questions:

    print("\n" + "=" * 75)
    print("QUESTION :", question)
    print("=" * 75)

    passages = retrieval.rechercher(question, k=3)

    for i, passage in enumerate(passages, start=1):

        print(f"\nPassage {i}")
        print("Document :", passage["source"])
        print("Page :", passage["page"])
        print("Score RRF :", round(passage["score"], 5))
        print("Extrait :", passage["text"][:350])
