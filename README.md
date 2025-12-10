# Bible Verse Semantic Search

**nlp final project**

searching bible verses using word embeddings I trained myself from scratch!

## Running it

need docker installed, then:

```bash
docker compose up -d
```

wait about 30 seconds then go to: http://localhost:3001

search for stuff like "faith and love" or "god is love" and it should similar verses along with a semantic similarity confidence percentage.

## What this program does

- word2vec trained on the whole kjv bible (~800k words)
- embeddings for all 30,985 verses stored in postgres
- uses cosine similarity to find semantically similar verses
- got 71.67% precision on my test queries

## NLP implementation

Implemented skip-gram word2vec with negative sampling entirely from scratch in `word2vec.py`.

Training took ~10 minutes on my laptop. Model is already trained and the weights are in the repo.

## Testing it

**web ui**: http://localhost:3001

**api directly**:
```bash
curl -X POST http://localhost:5001/search \
  -H 'Content-Type: application/json' \
  -d '{"query": "salvation and grace", "top_k": 5}'
```

**run evaluation**:
```bash
cd api && python3 evaluate_search.py
```

## files

- `api/nlp/word2vec.py` - the word2vec implementation
- `api/nlp/tokenizer.py` - handles kjv's archaic english
- `api/main.py` - fastapi backend
- `word2vec_kjv.npz` - trained model (8mb)
- `data/kjv.txt` - bible text i trained on

## How well it works

tested on 10 queries:
- 71.67% precision (finds expected books in top 10)
- 50% top-3 hit rate (expected book in top 3)
- 0.959 average similarity score

It's definitely not perfect but pretty good for my first from-scratch implementation!

## stopping it

```bash
docker compose down
```

## AI usage

used chatGPT for:
- generating test queries and evaluation scripts (`evaluate_search.py`)
- debugging docker networking issues between containers
- creating sample json payloads for api testing
- helping with postgres vector similarity query syntax
- setting up the pgvector docker configuration