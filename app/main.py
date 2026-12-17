from contextlib import asynccontextmanager
from pathlib import Path
import joblib
import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from app.schemas import HousingFeatures, PredictionResponse

MODEL_PATH = Path("model.joblib")
STATIC_DIR = Path(__file__).parent / "static"

ml_models = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    if MODEL_PATH.exists():
        ml_models["housing"] = joblib.load(MODEL_PATH)
    yield
    ml_models.clear()


app = FastAPI(
    title="California Housing Price Predictor",
    description="API for predicting median house values using a Scikit-Learn model.",
    version="1.0.0",
    lifespan=lifespan,
)

# Mount static directory for the web UI
if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


@app.get("/")
def read_root():
    index_file = STATIC_DIR / "index.html"
    if index_file.exists():
        return FileResponse(index_file)
    return {"message": "California Housing API is running. Visit /docs for Swagger UI."}


@app.get("/health")
def health_check():
    if "housing" not in ml_models:
        raise HTTPException(status_code=503, detail="Model not loaded")
    return {"status": "healthy"}


@app.post("/predict", response_model=PredictionResponse)
def predict(features: HousingFeatures):
    model = ml_models.get("housing")
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    input_array = np.array([[
        features.MedInc,
        features.HouseAge,
        features.AveRooms,
        features.AveBedrms,
        features.Population,
        features.AveOccup,
        features.Latitude,
        features.Longitude,
    ]])

    prediction = float(model.predict(input_array)[0])
    return PredictionResponse(
        predicted_value_100k=round(prediction, 4),
        predicted_price_usd=round(prediction * 100_000, 2),
    )