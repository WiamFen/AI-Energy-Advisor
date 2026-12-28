"""Runs the forecasting API on its own."""
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from api.ml_routes import router

app = FastAPI(title="Energy Forecasting API")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://127.0.0.1:8000", "http://localhost:8000"],
    allow_methods=["*"],
    allow_headers=["*"],
)
app.include_router(router)
