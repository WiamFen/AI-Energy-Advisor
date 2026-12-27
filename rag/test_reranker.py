
import retrieval
from reranker import reranker_passages


questions = [
    "Comment réduire la consommation des appareils en veille ?",
    "Quels gestes permettent de limiter la consommation électrique pendant les périodes de forte demande ?"
]

for question in questions:

    print("\n" + "=" * 75)
    print("QUESTION :", question)
    print("=" * 75)

    # Étape 1 : récupérer 20 candidats avec la recherche hybride.
    candidats = retrieval.rechercher(question, k=20)

    print("\nNombre de candidats :", len(candidats))

    # Étape 2 : réordonner les candidats avec le reranker.
    meilleurs = reranker_passages(
        question,
        candidats,
        k=5
    )

    print("\n===== TOP 5 APRÈS RERANKING =====")

    for i, passage in enumerate(meilleurs, start=1):

        print(f"\n--- PASSAGE {i} ---")
        print("Document :", passage["source"])
        print("Page :", passage["page"])
        print("Score RRF :", round(passage["score"], 5))
        print(
            "Score Reranker :",
            round(passage["reranker_score"], 5)
        )
        print("Texte :", passage["text"][:500])
