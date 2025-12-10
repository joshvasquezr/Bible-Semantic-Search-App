import os
import re
import pickle
from typing import List, Tuple, Optional

import nltk
import psycopg
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
import pandas as pd
from collections import Counter
from pathlib import Path
from dotenv import load_dotenv

from nlp import KJVTokenizer, Vocabulary, Word2Vec


THEMES: List[str] = [
    "Love", "Joy", "Peace", "Grief", "Faith",
    "Fear", "Mercy", "Grace", "Doubt", "Forgiveness",
]

# stopwords from KJV (if available)
KJV_STOPWORDS: List[str] = []

# word2vec model for semantic search
WORD2VEC_MODEL: Optional[Word2Vec] = None
WORD2VEC_VOCAB: Optional[Vocabulary] = None
WORD2VEC_TOKENIZER: Optional[KJVTokenizer] = None


def simple_preprocess(text: str) -> str:
    """Lowercase, remove punctuation/numbers, collapse whitespace.
    Keeps it simple to avoid heavy NLTK downloads in containers.
    """
    if text is None:
        return ""
    text = text.lower()
    text = re.sub(r"[^a-z\s]", " ", text)  
    text = re.sub(r"\s+", " ", text).strip()
    return text


def load_training_data() -> Tuple[List[str], List[str]]:
    """Load labeled verse→theme pairs.
    Priority:
      1) CSV file named verses_themes.csv located under ./api or working dir
         with columns: verse, theme
      2) Built-in tiny seed dataset as a fallback (for first run).
    """
    possible_paths = [
        os.path.join(os.getcwd(), "verses_themes.csv"),
        os.path.join(os.path.dirname(__file__), "verses_themes.csv"),
    ]
    for path in possible_paths:
        if os.path.exists(path):
            df = pd.read_csv(path)
            if {"verse", "theme"}.issubset(df.columns):
                verses = df["verse"].astype(str).tolist()
                labels = df["theme"].astype(str).tolist()
                return verses, labels

    # small seed examples per theme
    seed: List[Tuple[str, str]] = [
        ("Love is patient, love is kind.", "Love"),
        ("We love because he first loved us.", "Love"),
        ("The joy of the Lord is your strength.", "Joy"),
        ("Rejoice in the Lord always.", "Joy"),
        ("Blessed are the peacemakers.", "Peace"),
        ("Peace I leave with you; my peace I give you.", "Peace"),
        ("Jesus wept.", "Grief"),
        ("My soul is in deep anguish.", "Grief"),
        ("For we walk by faith, not by sight.", "Faith"),
        ("Now faith is confidence in what we hope for.", "Faith"),
        ("Do not fear, for I am with you.", "Fear"),
        ("Perfect love drives out fear.", "Fear"),
        ("Blessed are the merciful.", "Mercy"),
        ("His mercies are new every morning.", "Mercy"),
        ("By grace you have been saved.", "Grace"),
        ("My grace is sufficient for you.", "Grace"),
        ("Why did you doubt?", "Doubt"),
        ("Help my unbelief.", "Doubt"),
        ("Forgive us our debts, as we forgive our debtors.", "Forgiveness"),
        ("Forgive, and you will be forgiven.", "Forgiveness"),
    ]
    verses, labels = zip(*seed)
    return list(verses), list(labels)


def load_kjv_stopwords(top_k: int = 150) -> List[str]:
    """Derive common/archaic tokens from data/kjv.txt to use as light stopwords.
    Falls back to no extra stopwords if the file is not present.
    """
    candidates = [
        Path(os.getcwd()) / "data" / "kjv.txt",
        Path(__file__).resolve().parents[1] / "data" / "kjv.txt",
    ]
    kjv_path = next((p for p in candidates if p.exists()), None)
    if not kjv_path:
        return []

    counter: Counter[str] = Counter()
    try:
        with kjv_path.open("r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                toks = simple_preprocess(line).split()
                counter.update([t for t in toks if len(t) > 2])
    except Exception:
        return []

    always_keep = {
        "god", "lord", "jesus", "christ", "spirit", "faith",
        "love", "grace", "mercy", "sin", "forgive", "forgiveness",
        "fear", "peace", "joy", "doubt",
    }
    archaic = {"thee", "thou", "thy", "thine", "ye", "art", "hath", "doth", "unto", "saith", "verily"}

    most_common = [w for w, _ in counter.most_common(top_k * 3)]
    derived = [w for w in most_common if w not in always_keep]
    stopset = list(dict.fromkeys([*archaic, *derived]))[:top_k]
    return stopset


def build_pipeline() -> Pipeline:
    try:
        nltk.data.find("tokenizers/punkt")
    except LookupError:
        try:
            nltk.download("punkt", quiet=True)
        except Exception:
            pass

    global KJV_STOPWORDS
    KJV_STOPWORDS = load_kjv_stopwords(top_k=150)

    vectorizer = TfidfVectorizer(
        preprocessor=simple_preprocess,
        ngram_range=(1, 2),
        min_df=1,
        stop_words=KJV_STOPWORDS if KJV_STOPWORDS else None,
    )
    clf = MultinomialNB()
    return Pipeline([
        ("tfidf", vectorizer),
        ("clf", clf),
    ])


def train_model() -> Pipeline:
    X, y = load_training_data()
    pipe = build_pipeline()
    pipe.fit(X, y)
    return pipe


def load_word2vec_model():
    """load word2vec model for semantic search"""
    global WORD2VEC_MODEL, WORD2VEC_VOCAB, WORD2VEC_TOKENIZER

    try:
        # try multiple paths (local dev vs docker)
        model_candidates = ["../word2vec_kjv.npz", "/app/word2vec_kjv.npz", "word2vec_kjv.npz"]
        vocab_candidates = ["../word2vec_kjv_vocab.pkl", "/app/word2vec_kjv_vocab.pkl", "word2vec_kjv_vocab.pkl"]

        model_path = next((p for p in model_candidates if os.path.exists(p)), None)
        vocab_path = next((p for p in vocab_candidates if os.path.exists(p)), None)

        if not model_path or not vocab_path:
            raise FileNotFoundError(f"model files not found. checked: {model_candidates}")

        # load model
        model = Word2Vec(vocab_size=1, embedding_dim=100)
        model.load(model_path)

        # load vocab with custom unpickler to handle module path issues
        import sys
        import types

        # create a custom unpickler that redirects module paths
        class CustomUnpickler(pickle.Unpickler):
            def find_class(self, module, name):
                # redirect old module paths to current nlp module
                if 'Vocabulary' in name:
                    from nlp import Vocabulary
                    return Vocabulary
                if 'KJVTokenizer' in name:
                    from nlp import KJVTokenizer
                    return KJVTokenizer
                if 'Word2Vec' in name:
                    from nlp import Word2Vec
                    return Word2Vec
                return super().find_class(module, name)

        with open(vocab_path, 'rb') as f:
            vocab = CustomUnpickler(f).load()

        # create tokenizer
        tokenizer = KJVTokenizer()

        WORD2VEC_MODEL = model
        WORD2VEC_VOCAB = vocab
        WORD2VEC_TOKENIZER = tokenizer

        print(f"loaded word2vec: {vocab.vocab_size} words, {model.embedding_dim} dims")
    except Exception as e:
        print(f"warning: could not load word2vec model: {e}")


def get_db_connection():
    """connect to postgres database"""
    load_dotenv()

    conn = psycopg.connect(
        host=os.getenv('POSTGRES_HOST', 'localhost'),
        port=os.getenv('POSTGRES_PORT', '5432'),
        dbname=os.getenv('POSTGRES_DB', 'bible_db'),
        user=os.getenv('POSTGRES_USER', 'user'),
        password=os.getenv('POSTGRES_PASSWORD', 'bible')
    )
    return conn


# init app and model
app = FastAPI(title="Bible Verse Theme Classifier", version="0.1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

MODEL: Pipeline = train_model()
load_word2vec_model()


class PredictRequest(BaseModel):
    verse: str


class SearchRequest(BaseModel):
    query: str
    top_k: int = 10


@app.get("/health")
async def health():
    return {"status": "ok", "model_loaded": MODEL is not None, "kjv_stopwords": len(KJV_STOPWORDS)}


@app.post("/predict")
async def predict(req: PredictRequest):
    text = req.verse or ""
    text = text.strip()
    if not text:
        raise HTTPException(status_code=400, detail="'verse' must be a non-empty string")

    probs = None
    try:
        probs = MODEL.predict_proba([text])[0]
        labels = MODEL.named_steps["clf"].classes_
        # Find best
        best_idx = probs.argmax()
        theme = str(labels[best_idx])
        confidence = float(probs[best_idx])
    except AttributeError:

        pred = MODEL.predict([text])[0]
        theme = str(pred)
        confidence = 1.0

    return {"theme": theme, "confidence": round(confidence, 4)}


@app.get("/")
async def root():
    return {"message": "Bible Verse Retrieval API", "themes": THEMES}


@app.post("/search")
async def search(req: SearchRequest):
    """semantic search using word2vec embeddings"""
    # check if model is loaded
    if WORD2VEC_MODEL is None or WORD2VEC_VOCAB is None or WORD2VEC_TOKENIZER is None:
        raise HTTPException(status_code=503, detail="word2vec model not loaded")

    query = req.query.strip()
    if not query:
        raise HTTPException(status_code=400, detail="query must be non-empty")

    # generate query embedding
    tokens = WORD2VEC_TOKENIZER.tokenize(query)
    indices = [WORD2VEC_VOCAB.get_idx(token) for token in tokens]
    indices = [idx for idx in indices if idx != -1]

    if not indices:
        raise HTTPException(status_code=400, detail="no known words in query")

    query_embedding = WORD2VEC_MODEL.get_sentence_vector(indices)
    query_embedding_list = query_embedding.tolist()

    # search database for similar verses
    try:
        conn = get_db_connection()
        cur = conn.cursor()

        # use cosine similarity (1 - cosine distance)
        cur.execute(
            """
            SELECT reference, book, chapter, verse_num, text,
                   1 - (embedding <=> %s::vector) AS similarity
            FROM verses
            WHERE embedding IS NOT NULL
            ORDER BY embedding <=> %s::vector
            LIMIT %s
            """,
            (query_embedding_list, query_embedding_list, req.top_k)
        )

        results = []
        for row in cur.fetchall():
            results.append({
                "reference": row[0],
                "book": row[1],
                "chapter": row[2],
                "verse": row[3],
                "text": row[4],
                "similarity": round(float(row[5]), 4)
            })

        cur.close()
        conn.close()

        return {
            "query": query,
            "results": results,
            "count": len(results)
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"database error: {str(e)}")
