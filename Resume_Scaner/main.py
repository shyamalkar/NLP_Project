
import re
import io
import joblib
import numpy as np
import pandas as pd

from pathlib import Path
from fastapi import FastAPI, UploadFile, File, HTTPException
from pypdf import PdfReader
from docx import Document


# -----------------------------------------
# 1. Initialize FastAPI
# -----------------------------------------

app = FastAPI(
    title="Resume Scanner API",
    description="NLP-based Resume Classification",
    version="1.0.0"
)


# -----------------------------------------
# 2. Load saved NLP components
# -----------------------------------------

BASE_DIR = Path(__file__).resolve().parent

clf = joblib.load(BASE_DIR / "clf.pkl")
encoder = joblib.load(BASE_DIR / "encoder.pkl")
tfidf = joblib.load(BASE_DIR / "tfidf.pkl")


# -----------------------------------------
# 3. Clean resume text
# Same preprocessing used during training
# -----------------------------------------

def cleanResume(txt):

    cleanText = re.sub(r'http\S+\s', ' ', txt)
    cleanText = re.sub(r'RT|cc', ' ', cleanText)
    cleanText = re.sub(r'#\S+\s', ' ', cleanText)
    cleanText = re.sub(r'@\S+', '  ', cleanText)

    cleanText = re.sub(
        '[%s]' % re.escape(
            """!"#$%&'()*+,-./:;<=>?@[\]^_`{|}~"""
        ),
        ' ',
        cleanText
    )

    cleanText = re.sub(r'[^\x00-\x7f]', ' ', cleanText)
    cleanText = re.sub(r'\s+', ' ', cleanText)

    return cleanText


# -----------------------------------------
# 4. Extract text from uploaded resume
# -----------------------------------------

def extract_text(file_bytes, filename):

    extension = Path(filename).suffix.lower()

    try:

        if extension == ".pdf":

            reader = PdfReader(io.BytesIO(file_bytes))

            text = "\n".join(
                page.extract_text() or ""
                for page in reader.pages
            )

        elif extension == ".docx":

            document = Document(io.BytesIO(file_bytes))

            text = "\n".join(
                paragraph.text
                for paragraph in document.paragraphs
            )

        elif extension == ".txt":

            text = file_bytes.decode(
                "utf-8",
                errors="replace"
            )

        else:

            raise HTTPException(
                status_code=400,
                detail="Only PDF, DOCX and TXT files are supported."
            )

        if not text.strip():

            raise HTTPException(
                status_code=400,
                detail="No readable text found in this document."
            )

        return text

    except HTTPException:
        raise

    except Exception as e:

        raise HTTPException(
            status_code=400,
            detail=f"Could not read the uploaded file: {str(e)}"
        )


# -----------------------------------------
# 5. Home endpoint
# -----------------------------------------

@app.get("/")
def home():

    return {
        "message": "Resume Scanner API is running!"
    }


# -----------------------------------------
# 6. Prediction endpoint
# -----------------------------------------

@app.post("/predict")
async def predict_resume(file: UploadFile = File(...)):

    # Read uploaded file
    file_bytes = await file.read()

    if not file_bytes:

        raise HTTPException(
            status_code=400,
            detail="Uploaded file is empty."
        )

    # Extract resume text
    raw_text = extract_text(
        file_bytes,
        file.filename or ""
    )

    # Clean resume
    cleaned_text = cleanResume(raw_text)

    if not cleaned_text.strip():

        raise HTTPException(
            status_code=400,
            detail="Resume contains no usable text after cleaning."
        )

    # Convert text into TF-IDF features
    resume_vector = tfidf.transform([cleaned_text])

    # Convert sparse matrix into dense array
    resume_vector = resume_vector.toarray()

    # Predict encoded category
    prediction = clf.predict(resume_vector)

    # Convert encoded category to original category name
    predicted_category = encoder.inverse_transform(
        np.asarray(prediction, dtype=int)
    )[0]

    return {
        "filename": file.filename,
        "predicted_category": str(predicted_category),
        "message": "Resume classification successful"
    }
