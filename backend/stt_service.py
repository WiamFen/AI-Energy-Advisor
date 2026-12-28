"""Reconnaissance vocale française côté serveur (faster-whisper, 100 % local).

Remplace le service de reconnaissance du navigateur (SpeechRecognition), qui
exige une connexion Internet et tombe en erreur ``network`` dans certains
navigateurs. Ici, le micro enregistre un petit WAV envoyé à ``POST /stt`` :
la transcription est faite sur le PC par le modèle Whisper « small »
(téléchargé une seule fois dans ``models/whisper/``).

    transcrire(bytes_wav) -> {"text": "...", "duration": 3.2, "model": "small"}
"""

from __future__ import annotations

import io
import os
import re
import threading
import time
import wave
from functools import lru_cache
from math import gcd
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]

MODELE = os.environ.get("DENISE_STT_MODEL", "small")
DOSSIER_MODEL = Path(os.environ.get("DENISE_STT_DIR", ROOT / "models" / "whisper"))
LANGUE = "fr"
FREQUENCE_CIBLE = 16000
DUREE_MAX_S = 25.0
TAILLE_MAX_OCTETS = 12 * 1024 * 1024

# Vocabulaire métier : aide Whisper à écrire correctement les mots clés.
PROMPT = (
    "Questions en français à Denise sur la consommation d'électricité : "
    "réduire ma consommation, décaler ma consommation des heures de pointe vers "
    "les heures creuses, comparer des scénarios, quelle est ma consommation totale ?"
)
MOTS_CLES = (
    "Denise, consommation, électricité, réduire, réduction, décaler, décalage, "
    "heures de pointe, heures creuses, pointe, kilowatt, kilowattheure, pour cent, "
    "scénario, comparer, économie"
)

# Petites corrections des confusions fréquentes du modèle sur les phrases clés.
_CORRECTIONS = [
    # « réduire / réduction » mal entendu (dure, air d'uire, ère,duction…)
    (re.compile(r"\b(?:te\s+tuer|peux[- ]tu|tu\s+peux)[,\s]+(?:dure|duire|d['’]?uire|dire)\b", re.I),
     "peux-tu réduire"),
    (re.compile(r"\b(?:air|heur|r|ère)[,']?\s*(?:d['’]?uire|dire|dure|duire)\b", re.I), "réduire"),
    (re.compile(r"\b(?:air|heur|r|ère)[,']?\s*(?=réduire\b)", re.I), ""),
    (re.compile(r"\b(?:dure|duire|d['’]?uire)\b(?=\s+(?:(?:ma|la|notre|mes)\s+)?consommation)", re.I),
     "réduire"),
    (re.compile(r"\b(?:air|heur|r|ère)[,']?\s*duction\b", re.I), "réduction"),
    (re.compile(r"\b(?:air|heur|r|ère)[,']?\s*d['’]?uction\b", re.I), "réduction"),
    # « décaler / décalage » mal entendu (d, calme / dé, calage / undécalage…)
    (re.compile(r"\bund[ée],?\s*calage\b", re.I), "un décalage"),
    (re.compile(r"\b(?:1\s*)?d[ée]?\s*[,.'’]?\s*calage\b", re.I), "décalage"),
    (re.compile(r"\b(?:1\s*)?d[ée]?\s*[,.'’]?\s*caler\b", re.I), "décaler"),
    (re.compile(r"\b(?:1\s*)?d[ée]?\s*[,.'’]?\s*calme\s+[àa]\b", re.I), "décale ma"),
    (re.compile(r"\b(?:1\s*)?d[ée]?\s*[,.'’]?\s*calme\s+ma\b", re.I), "décale ma"),
    (re.compile(r"\b(?:1\s*)?d[ée]?\s*[,.'’]?\s*calme\b", re.I), "décale"),
    (re.compile(r"\b(?:1\s*)?d[ée],?\s*calma\b", re.I), "décale ma"),
    (re.compile(r"\b(les|des|mes)\s+(?:ordres?|or|heures?)\s*creuses?\b", re.I),
     lambda m: f"{m.group(1).lower()} heures creuses"),
    (re.compile(r"\b(les|des|mes)\s+(?:ordres?|heures?)\s+de\s+pointe\b", re.I),
     lambda m: f"{m.group(1).lower()} heures de pointe"),
    (re.compile(r"\b(?:des?|de|d['’])\s*[ée]lectrici(?:e|t[ée])s?\b", re.I), "d'électricité"),
    (re.compile(r"\b[ée]lectrici(?:e|t[ée])s?\b", re.I), "électricité"),
    (re.compile(r"\bkilowatts?\s+heures?\b", re.I), "kilowattheures"),
    (re.compile(r"\b[ée]conomises?\b", re.I), "économiser"),
    # Résidus de fin de phrase (« s'il te plaît, t'es. »).
    (re.compile(r",?\s+t['’]?(?:es|é|\?)?(?=[.!?]*\s*$)", re.I), ""),
]


class AudioInvalide(ValueError):
    """Le fichier audio envoyé est vide, trop court ou illisible."""


class ModeleIndisponible(RuntimeError):
    """Le modèle de transcription n'est pas installé et n'a pas pu être chargé."""


_verrou = threading.Lock()
_charge = False


@lru_cache(maxsize=1)
def _modele():
    """Charge le modèle Whisper une seule fois (téléchargement au premier lancement)."""
    global _charge
    try:
        from faster_whisper import WhisperModel
    except ImportError as exc:  # pragma: no cover - dépend de l'environnement
        raise ModeleIndisponible(
            "Transcription vocale indisponible : installez faster-whisper "
            "(pip install faster-whisper)."
        ) from exc
    DOSSIER_MODEL.mkdir(parents=True, exist_ok=True)
    threads = int(os.environ.get("DENISE_STT_THREADS", "0") or 0)
    if threads <= 0:
        threads = max(2, min(8, (os.cpu_count() or 4) - 2))
    try:
        modele = WhisperModel(
            MODELE,
            device="cpu",
            compute_type="int8",
            download_root=str(DOSSIER_MODEL),
            cpu_threads=threads,
        )
    except Exception as exc:  # réseau absent, disque indisponible…
        raise ModeleIndisponible(
            f"Impossible de charger le modèle de transcription « {MODELE} » : {exc}"
        ) from exc
    _charge = True
    return modele


def precharger() -> None:
    """Préchauffe le modèle en arrière-plan (appelé au démarrage du serveur)."""
    def _tache():
        try:
            _modele()
            print(f"[STT] Modèle Whisper « {MODELE} » chargé (dossier {DOSSIER_MODEL}).")
        except Exception as exc:  # ne bloque pas le serveur
            print("[STT] Préchargement impossible :", exc)

    threading.Thread(target=_tache, daemon=True, name="stt-preload").start()


def etat() -> dict:
    try:
        import faster_whisper  # noqa: F401
        dispo = True
    except ImportError:
        dispo = False
    return {
        "disponible": dispo,
        "charge": _charge,
        "modele": MODELE,
        "langue": LANGUE,
        "dossier": str(DOSSIER_MODEL),
        "local": True,
    }


def _lire_avec_soundfile(donnees: bytes):
    import soundfile as sf

    with sf.SoundFile(io.BytesIO(donnees)) as f:
        x = f.read(dtype="float32", always_2d=True)
        sr = f.samplerate
    return x.mean(axis=1).astype(np.float32), int(sr)


def _lire_avec_av(donnees: bytes):
    """Décode webm/ogg/mp4 (MediaRecorder) ou tout format géré par FFmpeg."""
    import av

    morceaux = []
    with av.open(io.BytesIO(donnees)) as conteneur:
        if not conteneur.streams.audio:
            raise AudioInvalide("Le fichier envoyé ne contient pas de piste audio.")
        flux = conteneur.streams.audio[0]
        resampler = av.audio.resampler.AudioResampler(
            format="flt", layout="mono", rate=FREQUENCE_CIBLE
        )
        for image in conteneur.decode(flux):
            for sortie in resampler.resample(image):
                morceaux.append(
                    sortie.to_ndarray().reshape(-1).astype(np.float32)
                )
        for sortie in resampler.resample(None):
            morceaux.append(sortie.to_ndarray().reshape(-1).astype(np.float32))
    if not morceaux:
        raise AudioInvalide("Aucun son n'a pu être décodé.")
    return np.concatenate(morceaux).astype(np.float32), FREQUENCE_CIBLE


def decoder_audio(donnees: bytes):
    """Retourne (échantillons float32 mono, fréquence)."""
    if not donnees:
        raise AudioInvalide("Fichier audio vide.")
    if len(donnees) > TAILLE_MAX_OCTETS:
        raise AudioInvalide("Fichier audio trop volumineux (12 Mo maximum).")
    try:
        x, sr = _lire_avec_soundfile(donnees)
    except Exception:
        if donnees[:4] == b"RIFF":
            raise AudioInvalide("Fichier WAV illisible.")
        try:
            x, sr = _lire_avec_av(donnees)
        except AudioInvalide:
            raise
        except Exception as exc:
            raise AudioInvalide(f"Format audio non reconnu ({exc}).") from exc
    if x.size == 0:
        raise AudioInvalide("Fichier audio vide.")
    return x, sr


def _reechantillonner(x: np.ndarray, sr: int) -> np.ndarray:
    if sr == FREQUENCE_CIBLE:
        return x.astype(np.float32, copy=False)
    if sr <= 0:
        raise AudioInvalide("Fréquence d'échantillonnage invalide.")
    try:
        from scipy.signal import resample_poly

        g = gcd(FREQUENCE_CIBLE, sr)
        return resample_poly(x, FREQUENCE_CIBLE // g, sr // g).astype(np.float32)
    except Exception:
        # Repli simple (interpolation linéaire) si scipy n'est pas installé.
        n = max(1, int(round(len(x) * FREQUENCE_CIBLE / sr)))
        return np.interp(
            np.linspace(0, len(x) - 1, n, dtype=np.float64),
            np.arange(len(x), dtype=np.float64),
            x.astype(np.float64),
        ).astype(np.float32)


def _lire_wav(donnees: bytes):
    """Lecture WAV via le module standard (sans dépendance) ; None si ce n'est pas un WAV."""
    if donnees[:4] != b"RIFF":
        return None
    try:
        with wave.open(io.BytesIO(donnees), "rb") as w:
            if w.getsampwidth() != 2:
                return None
            canaux, sr, n = w.getnchannels(), w.getframerate(), w.getnframes()
            brut = np.frombuffer(w.readframes(n), dtype=np.int16).astype(np.float32) / 32768.0
        if canaux > 1:
            brut = brut.reshape(-1, canaux).mean(axis=1)
        return brut.astype(np.float32), sr
    except Exception:
        return None


def _nettoyer_texte(texte: str) -> str:
    t = re.sub(r"\s+", " ", str(texte or "")).strip()
    t = re.sub(r"\s+([,.;:!?])", r"\1", t)
    for motif, remplacement in _CORRECTIONS:
        t = motif.sub(remplacement, t)
    t = re.sub(r"^[\s,.;:!?]+", "", t)
    if not t:
        return ""
    t = t[0].upper() + t[1:]
    return t


def transcrire(donnees: bytes) -> dict:
    """Transcrit un audio (WAV, webm/ogg…) en texte français."""
    debut = time.perf_counter()
    x, sr = _lire_wav(donnees) or decoder_audio(donnees)
    x = _reechantillonner(x, sr)
    if x.size == 0:
        raise AudioInvalide("Fichier audio vide.")
    duree = len(x) / FREQUENCE_CIBLE
    if duree < 0.15:
        raise AudioInvalide("Enregistrement trop court : parlez au moins une seconde.")
    if duree > DUREE_MAX_S:
        x = x[: int(DUREE_MAX_S * FREQUENCE_CIBLE)]
        duree = DUREE_MAX_S
    # Silence quasi total : inutile d'appeler Whisper (et cela évite les hallucinations).
    if float(np.sqrt(np.mean(x * x))) < 0.0025:
        return {
            "text": "",
            "duration": round(duree, 2),
            "model": MODELE,
            "ms": int((time.perf_counter() - debut) * 1000),
        }
    # Normalise les enregistrements un peu faibles.
    pic = float(np.max(np.abs(x))) if x.size else 0.0
    if 0.005 < pic < 0.5:
        x = x * (0.7 / pic)

    modele = _modele()
    with _verrou:
        segments, info = modele.transcribe(
            x,
            language=LANGUE,
            beam_size=3,
            vad_filter=False,
            condition_on_previous_text=False,
            initial_prompt=PROMPT,
            hotwords=MOTS_CLES,
        )
        morceaux = []
        for seg in segments:
            if seg.no_speech_prob is not None and seg.no_speech_prob > 0.85:
                continue
            t = (seg.text or "").strip()
            if t:
                morceaux.append(t)
    texte = _nettoyer_texte(" ".join(morceaux))
    return {
        "text": texte,
        "duration": round(duree, 2),
        "model": MODELE,
        "ms": int((time.perf_counter() - debut) * 1000),
    }
