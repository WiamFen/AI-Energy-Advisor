
from fastapi import FastAPI
from backend.energy.api.energy_routes import router as energy_router

app = FastAPI(
    title="AI Energy Advisor - Energy Analytics API",
    description="API for energy calculations, simulations and comparisons.",
    version="1.0.0",
)

app.include_router(energy_router)


@app.get("/")
def root():
    return {
        "message": "Energy Analytics API is running",
        "docs": "/docs",
    }
