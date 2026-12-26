
import re
from pathlib import Path
from collections import Counter

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field


# -----------------------------------------
# 1. Initialize FastAPI
# -----------------------------------------

app = FastAPI(
    title="Keyword Suggestion API",
    description="Word suggestion and autocorrect using Jaccard similarity",
    version="1.0.0"
)


# -----------------------------------------
# 2. Load Text Corpus
# -----------------------------------------

BASE_DIR = Path(__file__).resolve().parent

FILE_PATH = BASE_DIR / "autocorrect book.txt"

if not FILE_PATH.exists():
    raise FileNotFoundError(
        f"Corpus file not found: {FILE_PATH}"
    )

with open(FILE_PATH, "r", encoding="utf-8") as file:

    data = file.read().lower()

    words = re.findall(r"\w+", data)


# -----------------------------------------
# 3. Calculate Word Frequencies
# -----------------------------------------

word_freq_dict = Counter(words)

V = set(word_freq_dict.keys())

total_words_freq = sum(word_freq_dict.values())

# Calculate probability of each word
probs = {
    word: frequency / total_words_freq
    for word, frequency in word_freq_dict.items()
}


# -----------------------------------------
# 4. Jaccard Similarity
# -----------------------------------------

def get_ngrams(word, n=2):

    # Create character bigrams
    if len(word) < n:
        return {word}

    return {
        word[i:i + n]
        for i in range(len(word) - n + 1)
    }


def jaccard_similarity(word1, word2):

    set1 = get_ngrams(word1)
    set2 = get_ngrams(word2)

    intersection = len(set1.intersection(set2))
    union = len(set1.union(set2))

    if union == 0:
        return 0.0

    return intersection / union


# -----------------------------------------
# 5. Generate Word Suggestions
# -----------------------------------------

def autocorrect(word, top_k=10):

    word = word.lower().strip()

    # Check empty input
    if not word:
        return {
            "word": word,
            "is_known": False,
            "suggestions": []
        }

    # Check whether word already exists
    if word in V:

        return {
            "word": word,
            "is_known": True,
            "message": "The word already exists in the vocabulary.",
            "suggestions": []
        }

    # Calculate similarity against vocabulary
    candidates = []

    for candidate in V:

        similarity = jaccard_similarity(
            word,
            candidate
        )

        # Ignore very dissimilar words
        if similarity >= 0.15:

            candidates.append({
                "word": candidate,
                "similarity": round(similarity, 4),
                "probability": round(probs[candidate], 8),
                "frequency": word_freq_dict[candidate]
            })

    # Sort by similarity first, then frequency
    candidates.sort(
        key=lambda x: (
            x["similarity"],
            x["frequency"]
        ),
        reverse=True
    )

    return {
        "word": word,
        "is_known": False,
        "message": "Suggestions generated successfully.",
        "suggestions": candidates[:top_k]
    }


# -----------------------------------------
# 6. Request Schema
# -----------------------------------------

class WordInput(BaseModel):

    word: str = Field(
        ...,
        min_length=1,
        max_length=100
    )

    top_k: int = Field(
        default=10,
        ge=1,
        le=20
    )


# -----------------------------------------
# 7. Home Endpoint
# -----------------------------------------

@app.get("/")
def home():

    return {
        "message": "Keyword Suggestion API is running!",
        "total_unique_words": len(V),
        "total_words": total_words_freq
    }


# -----------------------------------------
# 8. Suggestion Endpoint
# -----------------------------------------

@app.post("/suggest")
def suggest_word(data: WordInput):

    word = data.word.strip()

    if not word:
        raise HTTPException(
            status_code=400,
            detail="Please enter a valid word."
        )

    result = autocorrect(
        word,
        data.top_k
    )

    return result


# -----------------------------------------
# 9. Vocabulary Endpoint
# -----------------------------------------

@app.get("/stats")
def statistics():

    return {
        "total_words": total_words_freq,
        "unique_words": len(V),
        "most_common_words": [
            {
                "word": word,
                "frequency": frequency
            }
            for word, frequency in word_freq_dict.most_common(10)
        ]
    }
