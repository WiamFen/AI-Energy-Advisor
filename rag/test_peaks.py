"""Inspection détaillée des passages sur les pics de consommation."""

import retrieval

questions = [
    "Pourquoi réduire sa consommation lorsque le réseau électrique est fortement sollicité ?",
    "Quels gestes permettent de limiter la consommation électrique pendant les périodes de forte demande ?",
    "Comment réduire la consommation des appareils en veille ?"
]

for question in questions:

    print("\n" + "=" * 80)
    print("QUESTION :", question)
    print("=" * 80)

    passages = retrieval.rechercher(question, k=3)

    for i, passage in enumerate(passages, start=1):

        print(f"\n--- PASSAGE {i} ---")
        print("Document :", passage["source"])
        print("Page :", passage["page"])
        print("Chunk :", passage["chunk_index"])
        print("Score RRF :", round(passage["score"], 5))
        print("\nTEXTE COMPLET :")
        print(passage["text"])