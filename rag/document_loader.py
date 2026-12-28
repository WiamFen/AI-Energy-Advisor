
"""Charge les PDF et les fichiers Markdown page par page."""

import json
import re
from pathlib import Path

BASE = Path(__file__).parent / "documents"
RAW = BASE / "raw"
PROCESSED = BASE / "processed"


def nettoyer(texte):
    """Nettoie le texte extrait des documents."""
    texte = re.sub(
        r"-\n(?=[a-zàâéèêîôûç])",
        "",
        texte
    )
    return re.sub(r"\s+", " ", texte).strip()


def charger_documents(dossier=RAW):
    pages = []
    problemes = []

    if not dossier.exists():
        raise FileNotFoundError(
            f"Le dossier des documents est introuvable : {dossier}"
        )

    for chemin in sorted(dossier.rglob("*")):

        if not chemin.is_file():
            continue

        ext = chemin.suffix.lower()

        try:
            if ext == ".pdf":
                from pypdf import PdfReader
                lecteur = PdfReader(chemin)
                textes = [
                    page.extract_text() or ""
                    for page in lecteur.pages
                ]

            elif ext == ".md":
                textes = [
                    chemin.read_text(encoding="utf-8")
                ]

            else:
                continue

        except Exception as erreur:
            problemes.append(
                f"{chemin.name} : erreur de lecture ({erreur})"
            )
            continue

        nombre_pages = len(textes)
        utiles = 0

        for numero, texte in enumerate(textes, start=1):

            texte = nettoyer(texte)

            if len(texte) < 50:
                continue

            pages.append({
                "text": texte,
                "source": chemin.name,
                "source_path": chemin.relative_to(dossier).as_posix(),
                "page": numero,
                "total_pages": nombre_pages
            })

            utiles += 1

        if utiles == 0:
            problemes.append(
                f"{chemin.name} : aucune page exploitable"
            )

        elif utiles < nombre_pages / 2:
            problemes.append(
                f"{chemin.name} : seulement "
                f"{utiles}/{nombre_pages} pages exploitables "
                "(document potentiellement scanné)"
            )

    return pages, problemes


if __name__ == "__main__":

    pages, problemes = charger_documents()

    PROCESSED.mkdir(parents=True, exist_ok=True)

    fichier_sortie = PROCESSED / "pages.jsonl"

    with open(fichier_sortie, "w", encoding="utf-8") as fichier:
        for page in pages:
            fichier.write(
                json.dumps(page, ensure_ascii=False) + "\n"
            )

    documents = {p["source"] for p in pages}

    print("===== RÉSULTAT DU CHARGEMENT =====")
    print(f"Documents chargés : {len(documents)}")
    print(f"Pages exploitables : {len(pages)}")
    print(f"Fichier généré : {fichier_sortie}")

    for probleme in problemes:
        print("ATTENTION :", probleme)
