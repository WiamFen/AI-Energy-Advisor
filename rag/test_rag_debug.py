
"""Diagnostic complet du pipeline RAG avec reranker."""

import json
import sys

import retrieval
import llm

from reranker import reranker_passages
from prompts import SYSTEME, construire_prompt


def tester(question, k=5, language="fr"):

    # 1. Recherche hybride : récupérer 20 candidats.
    candidats = retrieval.rechercher(
        question,
        k=20
    )

    print("\n" + "=" * 75)
    print("ÉTAPE 1 : RÉSULTATS DE LA RECHERCHE HYBRIDE")
    print("=" * 75)

    print("Nombre de candidats :", len(candidats))

    # 2. Reranking : réordonner les candidats.
    passages = reranker_passages(
        question,
        candidats,
        k=k
    )

    print("\n" + "=" * 75)
    print("ÉTAPE 2 : PASSAGES ENVOYÉS AU LLM APRÈS RERANKING")
    print("=" * 75)

    for i, passage in enumerate(passages, start=1):

        print(f"\n--- PASSAGE [{i}] ---")
        print("Document :", passage["source"])
        print("Page :", passage["page"])
        print("Score RRF :", round(passage["score"], 5))
        print(
            "Score Reranker :",
            round(passage["reranker_score"], 5)
        )
        print("Texte complet :")
        print(passage["text"])

    # 3. Construction du prompt.
    prompt = construire_prompt(
        question,
        passages,
        language
    )

    print("\n" + "=" * 75)
    print("ÉTAPE 3 : PROMPT ENVOYÉ AU LLM")
    print("=" * 75)

    print(prompt)

    # 4. Appel du LLM.
    sortie = llm.generer(
        SYSTEME,
        prompt
    )

    print("\n" + "=" * 75)
    print("ÉTAPE 4 : RÉPONSE BRUTE DU LLM")
    print("=" * 75)

    print(json.dumps(
        sortie,
        ensure_ascii=False,
        indent=2
    ))

    # 5. Vérification du format JSON.
    if not isinstance(sortie, dict):
        print("\nERREUR : la sortie du LLM n'est pas un objet JSON.")
        return

    # 6. Vérification des références aux passages.
    numeros = sortie.get("passages_utilises", [])

    print("\n" + "=" * 75)
    print("ÉTAPE 5 : VÉRIFICATION DES PASSAGES UTILISÉS")
    print("=" * 75)

    if not isinstance(numeros, list):
        print("ERREUR : passages_utilises doit être une liste.")
        return

    references_valides = set()

    for numero in numeros:

        if (
            isinstance(numero, int)
            and not isinstance(numero, bool)
            and 1 <= numero <= len(passages)
        ):

            references_valides.add(numero)

            passage = passages[numero - 1]

            print(f"\nPassage [{numero}] :")
            print("Document :", passage["source"])
            print("Page :", passage["page"])
            print("Texte :", passage["text"])

        else:
            print("\nRéférence invalide :", numero)

    if not references_valides:
        print("Aucun passage valide sélectionné par le LLM.")

    print("\n" + "=" * 75)
    print("FIN DU DIAGNOSTIC")
    print("=" * 75)


if __name__ == "__main__":

    question = (
        " ".join(sys.argv[1:])
        or "Comment réduire la consommation des appareils en veille ?"
    )

    tester(question)
