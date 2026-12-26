import joblib

from pathlib import Path
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field


# -----------------------------------------
# 1. Initialize FastAPI
# -----------------------------------------

app = FastAPI(
    title="Fake News Detection API",
    description="Machine Learning based News Classification",
    version="1.0.0"
)


# -----------------------------------------
# 2. Load Saved Model
# -----------------------------------------

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "fake_news_pipeline.pkl"

model = joblib.load(MODEL_PATH)


# -----------------------------------------
# 3. Define Input Schema
# -----------------------------------------

class NewsInput(BaseModel):

    title: str = Field(
        default="",
        max_length=1000
    )

    text: str = Field(
        ...,
        min_length=1
    )


# -----------------------------------------
# 4. Home Endpoint
# -----------------------------------------

@app.get("/")
def home():

    return {
        "message": "Fake News Detection API is running!"
    }


# -----------------------------------------
# 5. Prediction Endpoint
# -----------------------------------------

@app.post("/predict")
def predict_news(data: NewsInput):

    # Combine title and article text
    news = (
        data.title.strip() + " " + data.text.strip()
    ).strip()

    if not news:

        raise HTTPException(
            status_code=400,
            detail="Please provide a news title or article."
        )

    try:

        # Predict using saved pipeline
        prediction = model.predict([news])[0]

        # Return original dataset label
        return {
            "prediction": prediction.item()
            if hasattr(prediction, "item")
            else prediction,
            "message": "News classification completed."
        }

    except Exception as e:

        raise HTTPException(
            status_code=500,
            detail=f"Prediction failed: {str(e)}"
        )