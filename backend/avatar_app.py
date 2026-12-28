"""Serveur de l'avatar : réutilise l'API énergie, ajoute /chat et sert la page."""
import re
import sys
from pathlib import Path

from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from backend.energy.main import app
from backend.energy.agent_tools.energy_tools import (
    compare_energy_scenarios, simulate_energy_reduction, simulate_load_shifting)
from backend.energy.api.energy_routes import ConsumptionRecord

ROOT = Path(__file__).resolve().parents[1]
FRONT = ROOT / "frontend"
sys.path.append(str(ROOT / "rag"))  # rag/ utilise des imports directs (import llm)

# Routeur simple par mots-clés (à remplacer par du tool calling LLM)
SIMULATION = re.compile(r"pointe|sc[ée]nario|simul|compar|d[ée]cal", re.I)

class ChatRequest(BaseModel):
    message: str = Field(min_length=1)
    consumption_data: list[ConsumptionRecord] = Field(min_length=1)
    peak_hours: list[int] = [19, 20, 21]
    off_peak_hours: list[int] = [18, 22]
    reduction_percent: float = Field(10, ge=0, le=100)
    shift_percent: float = Field(20, ge=0, le=100)

def fr(x):
    return f"{x:.2f}".replace(".", ",")

PAIRE = re.compile(r"\b(\d{1,2})\s*(?:h|heures?)\b\D{0,15}?(\d+(?:[.,]\d+)?)\s*(?:kw\b|kilowatts?\b)", re.I)
POURCENT = r"\D{0,40}?(\d+(?:[.,]\d+)?)\s*(?:%|pour ?cent)"

def lire_message(req):
    """Met à jour la requête avec les valeurs dites dans la phrase."""
    change = False
    for champ, mots in [("reduction_percent", r"(?:r[ée]dui|r[ée]duction|baiss|diminu)"),
                        ("shift_percent", r"d[ée]cal")]:
        m = re.search(mots + POURCENT, req.message, re.I)
        if m:
            setattr(req, champ, float(m[1].replace(",", ".")))
            change = True
    lignes = {int(r.timestamp[11:13]): r for r in req.consumption_data}
    jour = req.consumption_data[0].timestamp[:10]
    for h, kw in PAIRE.findall(req.message):
        if int(h) < 24:
            lignes[int(h)] = ConsumptionRecord(timestamp=f"{jour} {int(h):02d}:00:00",
                power_kw=float(kw.replace(",", ".")), duration_hours=1)
            change = True
    req.consumption_data = [lignes[h] for h in sorted(lignes)]
    return change

@app.post("/chat")
def chat(req: ChatRequest):
    change = lire_message(req)
    if change or SIMULATION.search(req.message):
        data = [r.model_dump() for r in req.consumption_data]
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
        return {"type": "simulation", "emotion": "happy", "answer": answer, "point": True, "data": data,
                "chart": {
                    "labels": [r["timestamp"][11:16] for r in data],
                    "baseline": [r["power_kw"] for r in data],
                    "reduction": [r["power_kw"] * (1 - req.reduction_percent / 100) for r in data],
                    "shifting": [r["power_kw"] for r in shift["scenario_data"]],
                    "peak_hours": req.peak_hours}}
    try:
        import rag_pipeline
        out = rag_pipeline.ask(req.message, language="fr")
        return {"type": "rag", "emotion": "relaxed", **out}
    except Exception as exc:
        print("Erreur RAG :", repr(exc))
        return {"type": "error", "emotion": "sad",
                "answer": "La base documentaire n'est pas disponible pour le moment."}

@app.get("/avatar")
def avatar_page():
    return FileResponse(FRONT / "index.html")

app.mount("/static", StaticFiles(directory=FRONT), name="static")
