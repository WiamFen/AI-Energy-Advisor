
"""Compare Ollama et OpenRouter avec le même contexte RAG."""

import json

import llm
import retrieval

from reranker import reranker_passages
from prompts import SYSTEME, construire_prompt


QUESTION = (
    "Quels gestes permettent de limiter la consommation électrique "
    "pendant les périodes de forte demande ?"
)

FOURNISSEURS = ["ollama", "openrouter"]


def main():

    print("\n===== RECHERCHE HYBRIDE =====")

    candidats = retrieval.rechercher(
        QUESTION,
        k=20
    )

    print("Candidats récupérés :", len(candidats))

    print("\n===== RERANKING =====")

    passages = reranker_passages(
        QUESTION,
        candidats,
        k=5
    )

    for i, passage in enumerate(passages, start=1):
        print(
            f"[{i}] {passage['source']} "
            f"| Page {passage['page']} "
            f"| Score : {passage['reranker_score']:.4f}"
        )

    prompt = construire_prompt(
        QUESTION,
        passages,
        langue="fr"
    )

    print("\n===== COMPARAISON DES MODÈLES =====")

    for fournisseur in FOURNISSEURS:

        print(f"\n--- FOURNISSEUR : {fournisseur.upper()} ---")
        print("Modèle :", llm.CONFIG[fournisseur]["modele"])

        try:
            resultat = llm.generer(
                SYSTEME,
                prompt,
                fournisseur=fournisseur
            )

            print(json.dumps(
                resultat,
                ensure_ascii=False,
                indent=2
            ))

        except Exception as erreur:
            print("ERREUR :", erreur)


if __name__ == "__main__":
    main()
