
"""Inspection des passages récupérés par le moteur RAG."""

import retrieval

question = "Comment réduire une pointe de consommation en soirée ?"

passages = retrieval.rechercher(question, k=5)

print("\n===== PASSAGES RÉCUPÉRÉS =====")

for i, passage in enumerate(passages, start=1):

    print(f"\n--- PASSAGE {i} ---")
    print("Document :", passage["source"])
    print("Page :", passage["page"])
    print("Score RRF :", round(passage["score"], 5))
    print("Score vectoriel :", round(passage["score_vectoriel"], 5))
    print("Score BM25 :", round(passage["score_bm25"], 5))
    print("\nContenu :")
    print(passage["text"])
    print("-" * 80)
