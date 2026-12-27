
"""Génération des embeddings multilingues (français et anglais)."""

from functools import lru_cache

import numpy as np

MODELE = "intfloat/multilingual-e5-base"


@lru_cache(maxsize=1)
def _modele():
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(MODELE)


def encoder_passages(textes):
    """Encode les passages documentaires avec le préfixe passage."""
    if not textes:
        return np.empty((0, 768), dtype=np.float32)

    vecteurs = _modele().encode(
        [f"passage: {texte}" for texte in textes],
        normalize_embeddings=True,
        show_progress_bar=True,
        convert_to_numpy=True
    )

    return vecteurs


def encoder_question(question):
    """Encode une question utilisateur avec le préfixe query."""
    if not question or not question.strip():
        raise ValueError("La question ne peut pas être vide.")

    vecteur = _modele().encode(
        [f"query: {question.strip()}"],
        normalize_embeddings=True,
        convert_to_numpy=True
    )

    return vecteur[0]
