"""Serveur de l'avatar : réutilise l'API énergie, ajoute /chat et sert la page.

Lancement (depuis la racine du projet) :
    python -m uvicorn backend.avatar_app:app --host 127.0.0.1 --port 8000
Puis ouvrir : http://127.0.0.1:8000/avatar
"""
import re
import sys
from pathlib import Path

from fastapi import HTTPException, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from backend.energy.main import app
from backend.energy.agent_tools.energy_tools import (
    compare_energy_scenarios, simulate_energy_reduction, simulate_load_shifting)
from backend.energy.api.energy_routes import ConsumptionRecord
from backend.tts_service import VOIX_DEFAUT, VOIX_FR, synthetiser
from backend import stt_service

ROOT = Path(__file__).resolve().parents[1]
FRONT = ROOT / "frontend"
RAG_DIR = ROOT / "rag"
if str(RAG_DIR) not in sys.path:
    sys.path.append(str(RAG_DIR))  # rag/ utilise des imports directs (import llm)

# Routeur simple par mots-clés (à remplacer par du tool calling LLM)
SIMULATION = re.compile(r"sc[ée]nario|simul|compar|d[ée]cal", re.I)
# « ma pointe », « réduire ma pointe »… mais pas « les heures de pointe » (question RAG).
POINTE_SIMU = re.compile(
    r"\b(ma|mon|notre)\s+pointe\b"
    r"|r[ée]duire\s+(la|ma|notre)\s+pointe"
    r"|pointe\s+(actuelle|en\s+soir[ée]e|du\s+soir)",
    re.I,
)
RESUME = re.compile(
    r"(ma|mes|mon)\s+(consommation|donn[ée]es|profil|facture|pointe)"
    r"|consommation\s+(totale|actuelle|moyenne)"
    r"|combien\s+(je\s+consomme|d['’]?[ée]lectricit[ée]|de\s+kwh|de\s+kilowattheures?)"
    r"|r[ée]sum[ée]\s+(de\s+)?(ma|mes|mon)"
    r"|puissance\s+moyenne",
    re.I,
)


class ChatRequest(BaseModel):
    message: str = Field(min_length=1)
    consumption_data: list[ConsumptionRecord] = Field(min_length=1)
    peak_hours: list[int] = [19, 20, 21]
    off_peak_hours: list[int] = [18, 22]
    reduction_percent: float = Field(10, ge=0, le=100)
    shift_percent: float = Field(20, ge=0, le=100)


def fr(x):
    return f"{x:.2f}".replace(".", ",")


PAIRE = re.compile(
    r"\b(\d{1,2})\s*(?:h|heures?)\b\D{0,15}?(\d+(?:[.,]\d+)?)\s*(?:kw\b|kilowatts?\b)",
    re.I,
)
POURCENT = r"\D{0,40}?(\d+(?:[.,]\d+)?)\s*(?:%|pour ?cent)"
BAISSE = r"(?:r[ée]dui|r[ée]duction|baiss|diminu|[ée]conomis)"


def lire_message(req):
    """Met à jour la requête avec les valeurs dites dans la phrase."""
    change = False
    for champ, mots in [("reduction_percent", BAISSE),
                        ("shift_percent", r"d[ée]cal")]:
        m = re.search(mots + POURCENT, req.message, re.I)
        if m:
            valeur = max(0.0, min(100.0, float(m[1].replace(",", "."))))
            setattr(req, champ, valeur)
            change = True
    paires = PAIRE.findall(req.message)
    if paires:
        jour = req.consumption_data[0].timestamp[:10]
        for h, kw in paires:
            heure = int(h)
            if heure >= 24:
                continue
            puissance = float(kw.replace(",", "."))
            # On modifie la première ligne correspondant à cette heure sans
            # écraser les autres jours déjà présents dans les données.
            cible = next(
                (r for r in req.consumption_data if int(r.timestamp[11:13]) == heure),
                None,
            )
            if cible is not None:
                cible.power_kw = puissance
            else:
                req.consumption_data.append(ConsumptionRecord(
                    timestamp=f"{jour} {heure:02d}:00:00",
                    power_kw=puissance,
                    duration_hours=1,
                ))
            change = True
        req.consumption_data.sort(key=lambda r: r.timestamp)
    return change


def _chart(data, shifting_data=None, peak_hours=None, reduction_percent=0):
    heures = [int(r["timestamp"][11:13]) for r in data]
    chart = {
        "labels": [r["timestamp"][11:16] for r in data],
        "hours": heures,
        "baseline": [r["power_kw"] for r in data],
        "peak_hours": peak_hours if peak_hours is not None else [19, 20, 21],
    }
    if shifting_data is not None:
        chart["reduction"] = [
            r["power_kw"] * (1 - reduction_percent / 100) for r in data]
        chart["shifting"] = [r["power_kw"] for r in shifting_data]
    return chart


def _resume_data(data):
    """Réponse aux questions du type « quelle est ma consommation ? »."""
    heures = [int(r["timestamp"][11:13]) for r in data]
    puissances = [r["power_kw"] for r in data]
    durees = [r["duration_hours"] for r in data]
    total = sum(p * d for p, d in zip(puissances, durees))
    duree_totale = sum(durees)
    moyenne = total / duree_totale if duree_totale else 0.0
    pointe = max(puissances)
    heures_pointe = sorted({h for h, p in zip(heures, puissances) if p == pointe})
    moment = ", ".join(f"{h} heures" for h in heures_pointe)
    answer = (
        f"Sur la période analysée, votre consommation totale est de {fr(total)} kilowattheures. "
        f"Votre pointe atteint {fr(pointe)} kilowatts vers {moment}, "
        f"et votre puissance moyenne est de {fr(moyenne)} kilowatts. "
        "Vous pouvez me demander une simulation de réduction ou de décalage pour comparer des scénarios."
    )
    return {
        "type": "data",
        "emotion": "relaxed",
        "answer": answer,
        "chart": {
            "labels": [r["timestamp"][11:16] for r in data],
            "hours": heures,
            "baseline": puissances,
            "peak_hours": heures_pointe,
        },
    }


# La page d'accueil du serveur combiné redirige vers l'avatar.
app.router.routes[:] = [r for r in app.router.routes if getattr(r, "path", None) != "/"]


@app.get("/", include_in_schema=False)
def home():
    return RedirectResponse("/avatar")


@app.post("/chat")
def chat(req: ChatRequest):
    change = lire_message(req)
    data = [r.model_dump() for r in req.consumption_data]

    if change or SIMULATION.search(req.message) or POINTE_SIMU.search(req.message):
        try:
            res = compare_energy_scenarios(data, req.reduction_percent, req.peak_hours,
                                           req.off_peak_hours, req.shift_percent)
            red = simulate_energy_reduction(data, req.reduction_percent)
            shift = simulate_load_shifting(data, req.peak_hours, req.off_peak_hours,
                                           req.shift_percent)
        except ValueError as exc:
            return {"type": "error", "emotion": "sad",
                    "answer": f"Je ne peux pas simuler avec ces données : {exc}"}
        a, b = res["reduction"], res["load_shifting"]
        answer = (
            f"Votre pointe actuelle est de {fr(res['baseline']['peak_power_kw'])} kilowatts. "
            f"En réduisant la puissance de {req.reduction_percent:g} pour cent sur toute la période, "
            f"vous économisez {fr(red['savings']['energy_kwh'])} kilowattheures. "
            f"En décalant {req.shift_percent:g} pour cent de la consommation de pointe, la pointe "
            f"passe à {fr(b['metrics']['peak_power_kw'])} kilowatts, avec la même énergie totale. "
            "C'est une hypothèse de simulation, pas une garantie.")
        return {
            "type": "simulation", "emotion": "happy", "answer": answer, "point": True,
            "data": data,
            "chart": _chart(data, shift["scenario_data"],
                            req.peak_hours, req.reduction_percent),
        }

    if RESUME.search(req.message):
        return _resume_data(data)

    try:
        import rag_pipeline
        out = rag_pipeline.ask(req.message, language="fr")
        return {"type": "rag", "emotion": "relaxed", **out}
    except Exception as exc:
        print("Erreur RAG :", repr(exc))
        return {"type": "error", "emotion": "sad",
                "answer": "La base documentaire n'est pas disponible pour le moment."}


class TTSRequest(BaseModel):
    text: str = Field(min_length=1, max_length=6000)
    voice: str | None = None


@app.post("/tts")
async def tts(req: TTSRequest):
    """Voix française naturelle (edge-tts) + horodatage des mots pour le lipsync."""
    try:
        return await synthetiser(req.text, req.voice)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        print("Erreur TTS :", repr(exc))
        raise HTTPException(
            status_code=503,
            detail="Synthèse vocale indisponible (connexion Internet requise).",
        )


@app.post("/stt")
async def stt(request: Request):
    """Transcription vocale locale (faster-whisper) du micro de Denise.

    Corps : multipart/form-data avec le champ `file` (WAV, webm, ogg, mp3…)
    ou directement des octets audio bruts (Content-Type: audio/wav).
    Réponse : {"text": "...", "duration": 3.2, "model": "small", "ms": 1800}.
    """
    type_contenu = (request.headers.get("content-type") or "").lower()
    if type_contenu.startswith("multipart/form-data"):
        try:
            formulaire = await request.form()
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Formulaire illisible : {exc}")
        fichier = formulaire.get("file") or formulaire.get("audio")
        if fichier is None or isinstance(fichier, str):
            raise HTTPException(status_code=422, detail="Champ audio « file » manquant.")
        donnees = await fichier.read(stt_service.TAILLE_MAX_OCTETS + 1)
    else:
        donnees = await request.body()
    if not donnees:
        raise HTTPException(status_code=422, detail="Aucun audio reçu.")
    if len(donnees) > stt_service.TAILLE_MAX_OCTETS:
        raise HTTPException(status_code=413, detail="Enregistrement trop volumineux (12 Mo maximum).")
    try:
        return await run_in_threadpool(stt_service.transcrire, donnees)
    except stt_service.AudioInvalide as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except stt_service.ModeleIndisponible as exc:
        print("Erreur STT :", exc)
        raise HTTPException(status_code=503, detail=str(exc))
    except Exception as exc:
        print("Erreur STT inattendue :", repr(exc))
        raise HTTPException(status_code=500, detail="Erreur pendant la transcription vocale.")


@app.on_event("startup")
def _precharger_stt():
    stt_service.precharger()


@app.get("/health", include_in_schema=False)
def health():
    return {
        "status": "ok",
        "avatar": (FRONT / "avatar.vrm").exists(),
        "rag_documents": (RAG_DIR / "documents" / "raw").exists(),
        "vector_store": (RAG_DIR / "vector_store" / "passages.json").exists(),
        "tts_voices": sorted(VOIX_FR),
        "tts_default": VOIX_DEFAUT,
        "stt": stt_service.etat(),
    }


@app.get("/avatar")
def avatar_page():
    return FileResponse(FRONT / "index.html")


app.mount("/static", StaticFiles(directory=FRONT), name="static")
