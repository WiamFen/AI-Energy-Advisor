
"""Construit l'index et effectue une recherche hybride."""

import json
import re
from pathlib import Path

import numpy as np
from rank_bm25 import BM25Okapi

import embeddings
from document_loader import charger_documents
from text_splitter import decouper

STORE = Path(__file__).parent / "vector_store"


def construire_index():
    pages, problemes = charger_documents()

    for probleme in problemes:
        print("ATTENTION :", probleme)

    passages = decouper(pages)

    if not passages:
        raise RuntimeError("Aucun texte trouvé dans documents/raw")

    textes = [passage["text"] for passage in passages]
    vecteurs = embeddings.encoder_passages(textes)
    vecteurs = np.asarray(vecteurs, dtype=np.float32)

    STORE.mkdir(parents=True, exist_ok=True)

    np.save(STORE / "vecteurs.npy", vecteurs)

    with open(STORE / "passages.json", "w", encoding="utf-8") as fichier:
        json.dump(passages, fichier, ensure_ascii=False, indent=2)

    print("\n===== INDEX CRÉÉ =====")
    print("Nombre de pages :", len(pages))
    print("Nombre de passages :", len(passages))
    print("Dimensions des vecteurs :", vecteurs.shape)


def tokeniser(texte):
    """Transforme un texte en liste de mots."""
    return re.findall(r"\b\w+\b", texte.lower())


def rechercher(question, k=5):
    fichier_vecteurs = STORE / "vecteurs.npy"
    fichier_passages = STORE / "passages.json"

    if not fichier_vecteurs.exists() or not fichier_passages.exists():
        raise RuntimeError(
            "Index absent : lancez d'abord python retrieval.py"
        )

    if k <= 0:
        raise ValueError("k doit être supérieur à zéro.")

    vecteurs = np.load(fichier_vecteurs)

    with open(fichier_passages, "r", encoding="utf-8") as fichier:
        passages = json.load(fichier)

    if len(vecteurs) != len(passages):
        raise RuntimeError(
            "Le nombre de vecteurs ne correspond pas au nombre de passages."
        )

    # 1. Recherche vectorielle (si sentence-transformers est disponible)
    try:
        vecteur_question = embeddings.encoder_question(question)
        scores_vectoriels = vecteurs @ vecteur_question
    except Exception as erreur:
        print("Embeddings indisponibles, recherche BM25 seule :", erreur)
        scores_vectoriels = None

    # 2. Recherche lexicale BM25
    corpus = [tokeniser(p["text"]) for p in passages]
    bm25 = BM25Okapi(corpus)

    scores_bm25 = bm25.get_scores(tokeniser(question))

    # 3. Récupérer les meilleurs candidats des deux méthodes
    nombre_candidats = min(20, len(passages))

    classement_bm25 = np.argsort(scores_bm25)[::-1][
        :nombre_candidats
    ]

    # 4. Fusion des classements avec Reciprocal Rank Fusion
    scores_fusion = {}

    if scores_vectoriels is not None:
        classement_vectoriel = np.argsort(scores_vectoriels)[::-1][
            :nombre_candidats
        ]

        for rang, indice in enumerate(classement_vectoriel, start=1):
            scores_fusion[int(indice)] = (
                scores_fusion.get(int(indice), 0)
                + 1 / (60 + rang)
            )

    for rang, indice in enumerate(classement_bm25, start=1):
        scores_fusion[int(indice)] = (
            scores_fusion.get(int(indice), 0)
            + 1 / (60 + rang)
        )

    meilleurs_indices = sorted(
        scores_fusion,
        key=scores_fusion.get,
        reverse=True
    )[:k]

    # 5. Construire les résultats
    resultats = []

    for indice in meilleurs_indices:
        resultat = passages[indice].copy()

        resultat["score"] = float(scores_fusion[indice])
        resultat["score_vectoriel"] = (
            float(scores_vectoriels[indice])
            if scores_vectoriels is not None
            else None
        )
        resultat["score_bm25"] = float(scores_bm25[indice])

        resultats.append(resultat)

    return resultats


if __name__ == "__main__":
    construire_index()
