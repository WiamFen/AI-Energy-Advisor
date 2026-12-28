"""Synthèse vocale française côté serveur (edge-tts, voix neuronales Microsoft).

Permet à l'avatar de parler avec une vraie voix française naturelle dans
n'importe quel navigateur (y compris ceux qui n'ont aucune voix installée),
et de fournir les horodatages des mots pour synchroniser la bouche 3D.
"""

import asyncio
import base64
import hashlib
import re
from collections import OrderedDict

try:
    import edge_tts
except ImportError:  # pragma: no cover - dépend de l'environnement
    edge_tts = None

VOIX_FR = {
    "Denise": "fr-FR-DeniseNeural",
    "Henri": "fr-FR-HenriNeural",
    "Yvette": "fr-FR-YvetteNeural",
    "Yves": "fr-FR-YvesNeural",
}
VOIX_DEFAUT = "fr-FR-DeniseNeural"
VOIX_CONNUES = set(VOIX_FR.values())

_CACHE: "OrderedDict[str, dict]" = OrderedDict()
_CACHE_MAX = 64


def _nombre_fr(m):
    entier, decimal = m.group(1), m.group(2).rstrip("0")
    return f"{entier},{decimal}" if decimal else entier


def normaliser_texte_tts(texte: str) -> str:
    """Nettoie le texte pour une lecture française fluide et compréhensible."""
    t = str(texte or "")
    t = re.sub(r"```.*?```", " ", t, flags=re.S)
    t = t.replace("**", "").replace("__", "").replace("`", "")
    t = re.sub(r"\s+", " ", t).strip()
    # Unités et symboles -> mots (kWh avant kW).
    t = re.sub(r"(\d+(?:[.,]\d+)?)\s*%", r"\1 pour cent", t)
    t = re.sub(r"(\d+(?:[.,]\d+)?)\s*kWh\b", r"\1 kilowattheures", t, flags=re.I)
    t = re.sub(r"(\d+(?:[.,]\d+)?)\s*kW\b", r"\1 kilowatts", t, flags=re.I)
    t = re.sub(r"(\d+(?:[.,]\d+)?)\s*°\s*C\b", r"\1 degrés", t)
    t = re.sub(r"(\d+(?:[.,]\d+)?)\s*€", r"\1 euros", t)
    # Nombres décimaux français : « 3,00 » -> « 3 », « 2,40 » -> « 2,4 ».
    t = re.sub(r"(\d+),(\d+)\b", _nombre_fr, t)
    # « 7h », « 18 h » -> « 7 heures », « 18 heures ».
    t = re.sub(r"\b(\d{1,2})\s*h\b", r"\1 heures", t)
    # Apostrophes typographiques et tirets cadratins : lecture plus naturelle.
    t = t.replace("’", "'").replace("—", ", ").replace("–", ", ")
    t = re.sub(r"\s+([,.;:!?])", r"\1", t)
    t = re.sub(r"\s+", " ", t).strip()
    return t


def resoudre_voix(voix):
    if voix in VOIX_CONNUES:
        return voix
    if voix in VOIX_FR:
        return VOIX_FR[voix]
    return VOIX_DEFAUT


async def synthetiser(texte: str, voix=None) -> dict:
    """Retourne {audio_b64, mime, boundaries, duration, voice, ...}."""
    if edge_tts is None:
        raise RuntimeError("Le paquet edge-tts n'est pas installé (pip install edge-tts).")

    texte_propre = normaliser_texte_tts(texte)
    if not texte_propre:
        raise ValueError("Texte vide")

    voix = resoudre_voix(voix)
    cle = hashlib.sha256(f"{voix}|{texte_propre}".encode("utf-8")).hexdigest()
    if cle in _CACHE:
        _CACHE.move_to_end(cle)
        return _CACHE[cle]

    communicate = edge_tts.Communicate(
        texte_propre, voix, boundary="WordBoundary", rate="+2%")
    audio = bytearray()
    boundaries = []

    async def collecter():
        async for morceau in communicate.stream():
            if morceau["type"] == "audio":
                audio.extend(morceau["data"])
            elif morceau["type"] == "WordBoundary":
                debut = morceau["offset"] / 1e7
                duree = morceau["duration"] / 1e7
                boundaries.append({
                    "start": round(debut, 3),
                    "end": round(debut + duree, 3),
                    "text": morceau["text"],
                })

    await asyncio.wait_for(collecter(), timeout=30)
    if len(audio) < 500:
        raise RuntimeError("Audio TTS vide")

    resultat = {
        "provider": "edge-tts",
        "voice": voix,
        "mime": "audio/mpeg",
        "audio_b64": base64.b64encode(bytes(audio)).decode("ascii"),
        "boundaries": boundaries,
        "duration": boundaries[-1]["end"] if boundaries else 0.0,
        "text": texte_propre,
    }
    _CACHE[cle] = resultat
    while len(_CACHE) > _CACHE_MAX:
        _CACHE.popitem(last=False)
    return resultat
