import os
import pickle
import psycopg
import numpy as np
from dotenv import load_dotenv
from nlp import KJVTokenizer, Vocabulary, Word2Vec
from parse_kjv import KJVParser

def load_vocab_safe(vocab_path):
    """Load vocab with custom unpickler to handle module path issues"""
    class CustomUnpickler(pickle.Unpickler):
        def find_class(self, module, name):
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
        return CustomUnpickler(f).load()

def get_sentence_vector(model, indices):
    """Average word embeddings"""
    if not indices:
        return np.zeros(model.embedding_dim)
    embeddings = [model.get_word_vector(idx) for idx in indices]
    return np.mean(embeddings, axis=0)

print("="*60)
print("Populating database with verse embeddings")
print("="*60)

# Parse KJV
print("\n[1/3] Parsing KJV...")
parser = KJVParser()
verses = parser.parse('data/kjv.txt')
print(f"Parsed {len(verses)} verses")

# Load model
print("\n[2/3] Loading word2vec model...")
model = Word2Vec(vocab_size=1, embedding_dim=100)
model.load('word2vec_kjv.npz')
vocab = load_vocab_safe('word2vec_kjv_vocab.pkl')
tokenizer = KJVTokenizer()
print(f"Loaded model: {vocab.vocab_size} words, {model.embedding_dim} dims")

# Generate embeddings
print("\n[3/3] Generating embeddings...")
for i, verse in enumerate(verses):
    tokens = tokenizer.tokenize(verse['text'])
    indices = [vocab.get_idx(token) for token in tokens]
    indices = [idx for idx in indices if idx != -1]
    verse['embedding'] = get_sentence_vector(model, indices)
    if (i + 1) % 5000 == 0:
        print(f"  processed {i + 1}/{len(verses)} verses...")

print(f"Generated embeddings for all {len(verses)} verses")

# Insert into database
print("\n[4/4] Storing in database...")
load_dotenv()
conn = psycopg.connect(
    host=os.getenv('POSTGRES_HOST', 'db'),
    port=os.getenv('POSTGRES_PORT', '5432'),
    dbname=os.getenv('POSTGRES_DB', 'bible_db'),
    user=os.getenv('POSTGRES_USER', 'user'),
    password=os.getenv('POSTGRES_PASSWORD', 'bible')
)
cur = conn.cursor()

data = [(v['book'], v['chapter'], v['verse_num'], v['text'], v['reference'], v['embedding'].tolist())
        for v in verses]

insert_query = """
    INSERT INTO verses (book, chapter, verse_num, text, reference, embedding)
    VALUES (%s, %s, %s, %s, %s, %s::vector)
    ON CONFLICT (reference) DO UPDATE
    SET text = EXCLUDED.text, embedding = EXCLUDED.embedding
"""
cur.executemany(insert_query, data)
conn.commit()

cur.execute("SELECT COUNT(*) FROM verses")
count = cur.fetchone()[0]
print(f"Database now has {count} verses")

cur.close()
conn.close()

print("\n" + "="*60)
print("Database population complete!")
print("="*60)
