"""Point d'entrée du système RAG avec recherche hybride et reranking.

Deux modes :
1. Mode complet : embeddings + BM25 + reranker + LLM, si l'index
   `vector_store/` et les dépendances lourdes (sentence-transformers)
   sont disponibles.
2. Mode local léger : BM25 sur la FAQ (`reponses_avatar.json`) et sur les
   documents Markdown de `documents/raw/`, puis génération par le LLM
   (Ollama / OpenRouter / OpenAI / DeepSeek). Aucune dépendance lourde
   n'est nécessaire, le backend fonctionne dès l'installation de base.
"""

import json
import re
import sys
import unicodedata
from pathlib import Path

try:
    import llm
    from prompts import SYSTEME, construire_prompt
except ImportError:  # importé comme package `rag.rag_pipeline`
    from . import llm
    from .prompts import SYSTEME, construire_prompt

RAG_DIR = Path(__file__).resolve().parent
FAQ_PATH = RAG_DIR / "reponses_avatar.json"
DOCS_RAW = RAG_DIR / "documents" / "raw"
STORE = RAG_DIR / "vector_store"

NB_CANDIDATS = 20
COUVERTURE_MIN = 0.25
COUVERTURE_FAQ = 0.6

_STOPWORDS = {
    "a", "au", "aux", "avec", "ce", "ces", "cet", "cette", "comme", "comment",
    "dans", "de", "des", "du", "elle", "en", "est", "et", "eux", "il", "ils",
    "je", "la", "le", "les", "leur", "leurs", "lui", "ma", "mais", "me", "mes",
    "moi", "mon", "ne", "nos", "notre", "nous", "on", "ou", "par", "pas",
    "pour", "pourquoi", "qu", "que", "quel", "quelle", "quels", "quelles",
    "qui", "sa", "se", "ses", "son", "sur", "ta", "te", "tes", "toi", "ton",
    "tu", "un", "une", "vos", "votre", "vous", "y", "est", "sont", "etre",
    "avoir", "fait", "faire", "peut", "peux", "pouvoir", "faut", "plus",
    "moins", "tres", "bien", "tout", "tous", "toute", "toutes", "quelque",
    "chose", "d", "l", "s", "n", "j", "m", "t", "c", "qu", "jusqu", "lorsqu",
}

_CACHE_PASSAGES = None

GENERAL_SYSTEME = """
Tu es Denise, une conseillère énergétique virtuelle pour les ménages.
Réponds en 2 à 4 phrases simples, naturelles et faciles à lire à voix haute,
dans la langue demandée. Donne des conseils prudents et généraux sans inventer
de chiffres précis ni de source. Termine par une recommandation concrète.
Réponds uniquement avec un JSON valide de la forme :
{"answer": "ta réponse", "passages_utilises": []}
"""


def _sans_accents(texte):
    texte = unicodedata.normalize("NFKD", texte or "")
    return "".join(c for c in texte if not unicodedata.combining(c))


def _racine(mot):
    """Racine très simple pour rapprocher les formes françaises."""
    if len(mot) > 4:
        for suffixe in ("ements", "ement", "ations", "ation", "iques", "ique",
                        "eurs", "eur", "euses", "euse", "es", "s", "x"):
            if mot.endswith(suffixe) and len(mot) - len(suffixe) >= 3:
                mot = mot[: -len(suffixe)]
                break
    if len(mot) > 4:
        for suffixe in ("er", "ez", "ir", "es", "e"):
            if mot.endswith(suffixe) and len(mot) - len(suffixe) >= 3:
                mot = mot[: -len(suffixe)]
                break
    return mot


def _tokeniser(texte):
    texte = _sans_accents(str(texte)).lower()
    mots = re.findall(r"[a-z0-9]+", texte)
    return [_racine(m) for m in mots if m not in _STOPWORDS and len(m) > 1]


def _charger_faq():
    passages = []
    if not FAQ_PATH.exists():
        return passages
    try:
        entrees = json.loads(FAQ_PATH.read_text(encoding="utf-8"))
    except Exception:
        return passages
    if not isinstance(entrees, list):
        return passages
    for i, entree in enumerate(entrees, start=1):
        question = str(entree.get("question", "")).strip()
        answer = str(entree.get("answer", "")).strip()
        if not question or not answer:
            continue
        passages.append({
            "text": answer,
            "question": question,
            "source": "FAQ énergie",
            "page": i,
            "total_pages": len(entrees),
            "kind": "faq",
            "sources": entree.get("sources", []),
        })
    return passages


def _decouper_markdown(chemin):
    contenu = chemin.read_text(encoding="utf-8").strip()
    if not contenu:
        return []
    sections = re.split(r"(?m)^##\s+", contenu)
    blocs = []
    for section in sections:
        lignes = section.strip().splitlines()
        if not lignes:
            continue
        if len(sections) > 1 and lignes[0].strip() and not lignes[0].lstrip().startswith("#"):
            titre = lignes[0].strip().strip("#").strip()
            corps = "\n".join(lignes[1:]).strip()
        else:
            titre = ""
            corps = section.strip().lstrip("#").strip()
        if not corps and not titre:
            continue
        texte = f"{titre}. {corps}" if titre and titre.lower() not in corps.lower() else corps
        texte = re.sub(r"\s+", " ", texte).strip()
        if len(texte) >= 40:
            blocs.append(texte)
    if not blocs and len(contenu) >= 40:
        blocs.append(re.sub(r"\s+", " ", contenu))
    return [
        {
            "text": bloc,
            "source": chemin.name,
            "page": i,
            "total_pages": len(blocs),
            "kind": "doc",
            "sources": [{"document": chemin.name, "page": i}],
        }
        for i, bloc in enumerate(blocs, start=1)
    ]


def _charger_documents_locaux():
    passages = []
    if not DOCS_RAW.exists():
        return passages
    for chemin in sorted(DOCS_RAW.rglob("*")):
        if chemin.is_file() and chemin.suffix.lower() in (".md", ".txt"):
            passages.extend(_decouper_markdown(chemin))
    return passages


def _charger_passages_locaux():
    global _CACHE_PASSAGES
    if _CACHE_PASSAGES is None:
        passages = _charger_faq() + _charger_documents_locaux()
        for passage in passages:
            texte = passage.get("question", "") + " " + passage["text"]
            passage["_tokens"] = _tokeniser(texte)
        _CACHE_PASSAGES = passages
    return _CACHE_PASSAGES


def _rechercher_local(question, k=5):
    """Recherche BM25 + couverture lexicale sur FAQ et documents locaux."""
    from rank_bm25 import BM25Okapi

    passages = _charger_passages_locaux()
    tokens_question = _tokeniser(question)
    if not passages or not tokens_question:
        return []

    corpus = [p["_tokens"] for p in passages]
    bm25 = BM25Okapi(corpus)
    scores = bm25.get_scores(tokens_question)
    mots_question = set(tokens_question)

    resultats = []
    for passage, score in zip(passages, scores):
        tokens = set(passage["_tokens"])
        couverture = len(mots_question & tokens) / len(mots_question)
        if couverture < COUVERTURE_MIN:
            continue
        resultat = {cle: val for cle, val in passage.items() if cle != "_tokens"}
        resultat["score_bm25"] = float(score)
        resultat["couverture"] = float(couverture)
        resultat["score"] = float(score) * (0.5 + couverture)
        resultats.append(resultat)

    resultats.sort(key=lambda p: (p["score"], p["couverture"]), reverse=True)
    return resultats[:k]


def _sources_uniques(passages):
    sources = []
    for passage in passages:
        for source in passage.get("sources") or []:
            if source not in sources:
                sources.append(source)
        if not passage.get("sources"):
            source = {"document": passage.get("source", "Document"), "page": passage.get("page", 1)}
            if source not in sources:
                sources.append(source)
    return sources


def _nettoyer_reponse(sortie, passages):
    if not isinstance(sortie, dict):
        raise ValueError("Le LLM doit retourner un objet JSON.")

    numeros = sortie.get("passages_utilises", [])
    if not isinstance(numeros, list):
        numeros = []

    utilises = []
    vus = set()
    for numero in numeros:
        if (isinstance(numero, int) and not isinstance(numero, bool)
                and 1 <= numero <= len(passages) and numero not in vus):
            utilises.append(passages[numero - 1])
            vus.add(numero)

    answer = sortie.get("answer", "")
    if not isinstance(answer, str):
        answer = ""
    answer = re.sub(r"\s*\[\d+\]", "", answer).strip()
    if not answer:
        raise ValueError("Réponse vide du LLM.")

    return answer, _sources_uniques(utilises)


def _reponse_extractive(passage):
    """Réponse de secours si le LLM est indisponible : extrait du passage."""
    texte = re.sub(r"\s+", " ", passage["text"]).strip()
    phrases = re.split(r"(?<=[.!?])\s+", texte)
    extrait = ""
    for phrase in phrases:
        if len(extrait) + len(phrase) > 420:
            break
        extrait = (extrait + " " + phrase).strip()
    if not extrait:
        extrait = texte[:420].rsplit(" ", 1)[0] + "…"
    return extrait


def _ask_index_complet(question, language, k):
    """Pipeline complet embeddings + BM25 + reranker (si disponible)."""
    if not (STORE / "vecteurs.npy").exists() or not (STORE / "passages.json").exists():
        return None

    try:
        import retrieval
        from reranker import reranker_passages
    except ImportError:  # importé comme package
        from . import retrieval
        from .reranker import reranker_passages

    candidats = retrieval.rechercher(question, k=NB_CANDIDATS)
    passages = reranker_passages(question, candidats, k=k)
    prompt = construire_prompt(question, passages, language)
    sortie = llm.generer(SYSTEME, prompt)
    answer, sources = _nettoyer_reponse(sortie, passages)
    return {
        "question": question.strip(),
        "answer": answer,
        "language": language,
        "sources": sources,
    }


def _ask_local(question, language, k):
    passages = _rechercher_local(question, k=k)

    # 1. Question proche d'une entrée de la FAQ : réponse directe fiable.
    faq = [p for p in passages if p["kind"] == "faq" and p["couverture"] >= COUVERTURE_FAQ]
    if faq:
        meilleur = max(faq, key=lambda p: p["couverture"])
        return {
            "question": question.strip(),
            "answer": meilleur["text"],
            "language": language,
            "sources": _sources_uniques([meilleur]),
        }

    # 2. Génération par le LLM à partir des passages retrouvés.
    if passages:
        try:
            # On limite le contexte pour accélérer la génération sur CPU.
            passages_llm = [dict(p, text=p["text"][:700]) for p in passages[:3]]
            prompt = construire_prompt(question, passages_llm, language)
            sortie = llm.generer(SYSTEME, prompt)
            answer, sources = _nettoyer_reponse(sortie, passages_llm)
            if not sources:
                sources = _sources_uniques(passages[:1])
            return {
                "question": question.strip(),
                "answer": answer,
                "language": language,
                "sources": sources,
            }
        except Exception as erreur:
            print("LLM indisponible, réponse extractive :", repr(erreur))
            meilleur = passages[0]
            return {
                "question": question.strip(),
                "answer": _reponse_extractive(meilleur),
                "language": language,
                "sources": _sources_uniques([meilleur]),
            }

    # 3. Aucun passage pertinent : réponse générale du LLM si disponible.
    try:
        sortie = llm.generer(GENERAL_SYSTEME, question.strip())
        reponse = sortie.get("answer") if isinstance(sortie, dict) else ""
        if isinstance(reponse, str) and reponse.strip():
            return {
                "question": question.strip(),
                "answer": reponse.strip(),
                "language": language,
                "sources": [],
            }
    except Exception as erreur:
        print("LLM indisponible (réponse générale) :", repr(erreur))

    return {
        "question": question.strip(),
        "answer": (
            "Je n'ai pas trouvé d'information suffisante dans ma base documentaire "
            "pour répondre à cette question. Vous pouvez me demander une simulation "
            "de réduction ou de décalage de votre consommation, par exemple : "
            "« Simule une réduction de 10 % et un décalage de 20 % »."
        ),
        "language": language,
        "sources": [],
    }


def ask(question, language="fr", k=5):
    """Répond à une question à partir du corpus documentaire."""
    if not isinstance(question, str) or not question.strip():
        raise ValueError("La question doit être une chaîne non vide.")

    if not isinstance(k, int) or isinstance(k, bool) or k <= 0:
        raise ValueError("k doit être un entier supérieur à zéro.")

    try:
        resultat = _ask_index_complet(question, language, k)
        if resultat is not None:
            return resultat
    except Exception as erreur:
        print("RAG complet indisponible, repli sur le RAG local :", repr(erreur))

    return _ask_local(question, language, k)


if __name__ == "__main__":
    question = " ".join(sys.argv[1:]) or "Comment réduire la consommation des appareils en veille ?"
    resultat = ask(question)
    print(json.dumps(resultat, ensure_ascii=False, indent=2))
    fichier_sortie = Path(__file__).with_name("reponse_avatar.json")
    with open(fichier_sortie, "w", encoding="utf-8") as fichier:
        json.dump(resultat, fichier, ensure_ascii=False, indent=2)
    print(f"\nRéponse sauvegardée dans : {fichier_sortie}")
