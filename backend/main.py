from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
import joblib
import json
import os
import numpy as np

app = FastAPI(
    title="CropCast API",
    description="AI-powered crop recommendation system — predict the best crop based on soil and weather conditions.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

MODEL_DIR = os.path.join(os.path.dirname(__file__), "model")
model = joblib.load(os.path.join(MODEL_DIR, "crop_model.pkl"))
label_encoder = joblib.load(os.path.join(MODEL_DIR, "label_encoder.pkl"))
with open(os.path.join(MODEL_DIR, "metadata.json")) as f:
    metadata = json.load(f)


class PredictionInput(BaseModel):
    nitrogen: float = Field(..., ge=0, le=200, description="Nitrogen content in soil (kg/ha)")
    phosphorus: float = Field(..., ge=0, le=200, description="Phosphorus content in soil (kg/ha)")
    potassium: float = Field(..., ge=0, le=300, description="Potassium content in soil (kg/ha)")
    temperature: float = Field(..., ge=-10, le=60, description="Average temperature (°C)")
    humidity: float = Field(..., ge=0, le=100, description="Relative humidity (%)")
    ph: float = Field(..., ge=0, le=14, description="Soil pH value")
    rainfall: float = Field(..., ge=0, le=500, description="Annual rainfall (mm)")


class PredictionResult(BaseModel):
    predicted_crop: str
    confidence: float
    top_3: list[dict]
    input_summary: dict


@app.get("/")
def root():
    return {
        "name": "CropCast API",
        "version": "1.0.0",
        "status": "running",
        "endpoints": ["/predict", "/metadata", "/health"],
    }


@app.get("/health")
def health():
    return {"status": "healthy", "model_loaded": model is not None}


@app.get("/metadata")
def get_metadata():
    return metadata


@app.post("/predict", response_model=PredictionResult)
def predict(input_data: PredictionInput):
    try:
        features = np.array([[
            input_data.nitrogen,
            input_data.phosphorus,
            input_data.potassium,
            input_data.temperature,
            input_data.humidity,
            input_data.ph,
            input_data.rainfall,
        ]])

        probabilities = model.predict_proba(features)[0]
        predicted_idx = np.argmax(probabilities)
        predicted_crop = label_encoder.inverse_transform([predicted_idx])[0]
        confidence = float(probabilities[predicted_idx])

        top_3_indices = np.argsort(probabilities)[-3:][::-1]
        top_3 = [
            {
                "crop": label_encoder.inverse_transform([idx])[0],
                "confidence": round(float(probabilities[idx]), 4),
            }
            for idx in top_3_indices
        ]

        return PredictionResult(
            predicted_crop=predicted_crop,
            confidence=round(confidence, 4),
            top_3=top_3,
            input_summary={
                "nitrogen": input_data.nitrogen,
                "phosphorus": input_data.phosphorus,
                "potassium": input_data.potassium,
                "temperature": input_data.temperature,
                "humidity": input_data.humidity,
                "ph": input_data.ph,
                "rainfall": input_data.rainfall,
            },
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
