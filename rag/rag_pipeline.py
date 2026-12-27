
"""Point d'entrée du système RAG avec recherche hybride et reranking."""

import json
import re
import sys

import llm
import retrieval
from reranker import reranker_passages
from prompts import SYSTEME, construire_prompt

NB_CANDIDATS = 20


def ask(question, language="fr", k=5):
    """Répond à une question à partir du corpus documentaire."""

    if not isinstance(question, str) or not question.strip():
        raise ValueError("La question doit être une chaîne non vide.")

    if not isinstance(k, int) or isinstance(k, bool) or k <= 0:
        raise ValueError("k doit être un entier supérieur à zéro.")

    # 1. Recherche hybride : récupérer les candidats.
    candidats = retrieval.rechercher(
        question,
        k=NB_CANDIDATS
    )

    # 2. Reranking : sélectionner les passages les plus pertinents.
    passages = reranker_passages(
        question,
        candidats,
        k=k
    )

    # 3. Construction du prompt avec les passages réordonnés.
    prompt = construire_prompt(
        question,
        passages,
        language
    )

    # 4. Génération de la réponse.
    sortie = llm.generer(
        SYSTEME,
        prompt
    )

    if not isinstance(sortie, dict):
        raise ValueError("Le LLM doit retourner un objet JSON.")

    # 5. Vérification des références aux passages.
    numeros = sortie.get("passages_utilises", [])

    if not isinstance(numeros, list):
        numeros = []

    utilises = []
    numeros_valides = set()

    for numero in numeros:
        if (
            isinstance(numero, int)
            and not isinstance(numero, bool)
            and 1 <= numero <= len(passages)
            and numero not in numeros_valides
        ):
            utilises.append(passages[numero - 1])
            numeros_valides.add(numero)

    # 6. Construction des sources documentaires.
    sources = []

    for passage in utilises:
        source = {
            "document": passage["source"],
            "page": passage["page"]
        }

        if source not in sources:
            sources.append(source)

    # 7. Nettoyage de la réponse.
    answer = sortie.get("answer", "")

    if not isinstance(answer, str):
        answer = ""

    answer = re.sub(r"\s*\[\d+\]", "", answer).strip()

    if not answer:
        answer = (
            "Je ne peux pas fournir de réponse exploitable "
            "à partir des documents disponibles."
        )

    # 8. Résultat destiné à l'avatar.
    return {
        "question": question.strip(),
        "answer": answer,
        "language": language,
        "sources": sources
    }



if __name__ == "__main__":

    question = (
        " ".join(sys.argv[1:])
        or "Comment réduire la consommation des appareils en veille ?"
    )

    resultat = ask(question)

    # 1. Afficher le résultat dans le terminal
    print(json.dumps(
        resultat,
        ensure_ascii=False,
        indent=2
    ))

    # 2. Sauvegarder le résultat dans un fichier JSON
    fichier_sortie = "reponse_avatar.json"

    with open(fichier_sortie, "w", encoding="utf-8") as fichier:
        json.dump(
            resultat,
            fichier,
            ensure_ascii=False,
            indent=2
        )

    print(f"\nRéponse sauvegardée dans : {fichier_sortie}")

