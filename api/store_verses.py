import os
import psycopg
from nlp import KJVTokenizer, Vocabulary, Word2Vec
from parse_kjv import generate_verse_embeddings
from dotenv import load_dotenv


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


def insert_verses(verses):
    """insert verses with embeddings into database"""
    print("="*60)
    print("storing verses in database")
    print("="*60)

    conn = get_db_connection()
    cur = conn.cursor()

    # prepare data for insertion
    data = []
    for verse in verses:
        # convert numpy array to list for postgres
        embedding_list = verse['embedding'].tolist()

        data.append((
            verse['book'],
            verse['chapter'],
            verse['verse_num'],
            verse['text'],
            verse['reference'],
            embedding_list
        ))

    # bulk insert
    print(f"\ninserting {len(data)} verses...")

    insert_query = """
        INSERT INTO verses (book, chapter, verse_num, text, reference, embedding)
        VALUES (%s, %s, %s, %s, %s, %s::vector)
        ON CONFLICT (reference) DO UPDATE
        SET text = EXCLUDED.text,
            embedding = EXCLUDED.embedding
    """

    cur.executemany(insert_query, data)

    conn.commit()
    print(f"inserted {len(data)} verses")

    # verify insertion
    cur.execute("SELECT COUNT(*) FROM verses")
    count = cur.fetchone()[0]
    print(f"total verses in database: {count}")

    cur.close()
    conn.close()

    print("\n" + "="*60)
    print("database storage complete!")
    print("="*60)


if __name__ == "__main__":
    # generate embeddings
    verses = generate_verse_embeddings(
        kjv_path="../data/kjv.txt",
        model_path="../word2vec_kjv.npz",
        vocab_path="../word2vec_kjv_vocab.pkl"
    )

    # store in database
    insert_verses(verses)
