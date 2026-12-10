from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel
import asyncio
import os
import random

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

app = FastAPI(title="Cancer Detector API", description="Simulated ML Pipeline Endpoint")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# --- Data Contract ---
# The frontend contract specifies a 3930-feature vector.
FEATURE_DIMENSION = 3930

class PredictionResult(BaseModel):
    prediction: str
    confidence: float
    recommendation: str

@app.get("/", include_in_schema=False)
def index():
    return FileResponse(os.path.join(BASE_DIR, "cancer-detector-ui.html"), media_type="text/html")

@app.post("/predict")
async def predict_cancer(file: UploadFile = File(...)):
    """
    Simulates the end-to-end ML pipeline (Feature Extraction -> Weka Modeling).
    Accepts a mammography image file and returns a simulated prediction.
    """
    if not file.filename.lower().endswith(('.png', '.jpg')):
        raise HTTPException(status_code=400, detail="Invalid file type. Only PNG and JPG are allowed.")

    # Step 1: Feature Extraction (Simulated: CPU-intensive task)
    print(f"Received file: {file.filename}. Starting feature extraction...")
    await asyncio.sleep(1.5)

    # Step 2: Weka Model Inference (Simulated: Classification)
    is_positive = random.choice([True, False])

    if is_positive:
        predicted_label = "Malignant (Positive)"
        confidence = round(random.uniform(0.75, 0.99), 2)
        recommendation = "Immediate follow-up with a specialist is strongly advised based on this model's prediction."
    else:
        predicted_label = "Benign (Negative)"
        confidence = round(random.uniform(0.70, 0.95), 2)
        recommendation = "Routine follow-up and monitoring are suggested. Consult your care provider for full interpretation."

    print("Prediction complete.")

    return PredictionResult(
        prediction=predicted_label,
        confidence=confidence,
        recommendation=recommendation
    )

# Minimal root endpoint for health check
@app.get("/health")
def health_check():
    return {"status": "ok", "model": "simulated_weka_3.8.7"}
