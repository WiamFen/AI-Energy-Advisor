
"""Réévalue les passages récupérés par la recherche hybride."""

from functools import lru_cache

MODELE = "BAAI/bge-reranker-v2-m3"


@lru_cache(maxsize=1)
def charger_modele():
    """Charge le reranker une seule fois (sentence-transformers optionnel)."""
    from sentence_transformers import CrossEncoder

    print(f"Chargement du reranker : {MODELE}")
    return CrossEncoder(MODELE)


def reranker_passages(question, passages, k=5):
    """
    Réordonne les passages selon leur pertinence par rapport
    à la question, puis retourne les k meilleurs.
    """

    if not question or not question.strip():
        raise ValueError("La question ne peut pas être vide.")

    if k <= 0:
        raise ValueError("k doit être supérieur à zéro.")

    if not passages:
        return []

    modele = charger_modele()

    # Le modèle compare directement chaque question avec chaque passage.
    paires = [
        [question.strip(), passage["text"]]
        for passage in passages
    ]

    scores = modele.predict(
        paires,
        show_progress_bar=False
    )

    resultats = []

    for passage, score in zip(passages, scores):
        resultat = passage.copy()
        resultat["reranker_score"] = float(score)
        resultats.append(resultat)

    # Trier du score le plus élevé au plus faible.
    resultats.sort(
        key=lambda p: p["reranker_score"],
        reverse=True
    )

    return resultats[:k]
