
"""Découpe les documents en passages cohérents par paragraphes."""

import re


def decouper(
    pages,
    taille=1200,
    chevauchement=150,
    min_page_chars=200,
    min_chunk_chars=100
):
    """
    Découpe les pages documentaires en passages cohérents.

    - Préserve autant que possible les paragraphes.
    - Regroupe les petits paragraphes.
    - Découpe les paragraphes trop longs.
    - Ajoute un chevauchement entre les morceaux longs.
    - Conserve les métadonnées des documents.
    """

    if taille <= 0:
        raise ValueError("La taille doit être positive.")

    if chevauchement < 0 or chevauchement >= taille:
        raise ValueError("Chevauchement invalide.")

    passages = []

    for page in pages:

        texte = page["text"].strip()

        if len(texte) < min_page_chars:
            continue

        # 1. Séparer le texte en paragraphes.
        paragraphes = [
            re.sub(r"[ \t]+", " ", p).strip()
            for p in re.split(r"\n\s*\n", texte)
            if p.strip()
        ]

        # 2. Si le PDF ne contient pas de séparations
        # entre paragraphes, utiliser les phrases.
        if len(paragraphes) <= 1:

            paragraphes = re.split(
                r"(?<=[.!?])\s+(?=[A-ZÀÂÉÈÊËÎÏÔÙÛÜÇ0-9])",
                texte
            )

            paragraphes = [
                p.strip()
                for p in paragraphes
                if p.strip()
            ]

        groupes = []
        groupe = ""

        # 3. Regrouper les paragraphes sans dépasser la taille.
        for paragraphe in paragraphes:

            if not paragraphe:
                continue

            # 4. Découper les paragraphes trop longs.
            if len(paragraphe) > taille:

                if groupe:
                    groupes.append(groupe)
                    groupe = ""

                debut = 0

                while debut < len(paragraphe):

                    fin = min(debut + taille, len(paragraphe))

                    contenu = paragraphe[debut:fin].strip()

                    if contenu:
                        groupes.append(contenu)

                    if fin == len(paragraphe):
                        break

                    debut = fin - chevauchement

                continue

            # 5. Ajouter le paragraphe au groupe courant.
            candidat = f"{groupe} {paragraphe}".strip()

            if len(candidat) <= taille:

                groupe = candidat

            else:

                if groupe:
                    groupes.append(groupe)

                groupe = paragraphe

        # Ajouter le dernier groupe.
        if groupe:
            groupes.append(groupe)

        # 6. Construire les passages avec leurs métadonnées.
        for index, contenu in enumerate(groupes):

            if len(contenu) < min_chunk_chars:
                continue

            passages.append({
                **page,
                "text": contenu,
                "chunk_index": index
            })

    return passages
