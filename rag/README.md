# Module RAG — réponses documentaires de l'avatar

## Fichiers utiles

- `rag_pipeline.py` : point d'entrée `ask(question, language="fr", k=5)`.
- `llm.py` : fournisseurs LLM (Ollama par défaut, OpenRouter, OpenAI, DeepSeek) via `.env`.
- `reponses_avatar.json` : FAQ de référence (questions proches → réponse directe).
- `documents/raw/guide-economies-energie.md` : guide Markdown utilisé par le RAG léger.
- `prompts.py` : consignes strictes (réponse fondée sur les passages, format JSON).
- `retrieval.py`, `embeddings.py`, `reranker.py`, `document_loader.py`, `text_splitter.py` :
  pipeline complet optionnel (embeddings + BM25 + reranker).

## Fonctionnement par défaut (sans dépendance lourde)

1. Recherche BM25 + couverture lexicale dans la FAQ (`reponses_avatar.json`) et dans les
   documents Markdown/TXT de `documents/raw/`.
2. Si une question de la FAQ correspond fortement → réponse directe instantanée.
3. Sinon → génération avec le LLM (Ollama) à partir des 3 meilleurs passages.
4. Si le LLM est indisponible → réponse extractive du meilleur passage.
5. Si aucun passage n'est pertinent → réponse générale du LLM, sinon message d'aide.

## Pipeline complet (optionnel)

```powershell
pip install sentence-transformers pypdf
cd rag
python retrieval.py      # crée vector_store/vecteurs.npy et vector_store/passages.json
```

Le pipeline complet est utilisé automatiquement quand `vector_store/` existe.
Les dépendances `rank_bm25` et `python-dotenv` sont déjà dans `requirements.txt` à la racine.
