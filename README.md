# Document Q&A Assistant (RAG)

Upload PDFs, ask questions, get answers with page citations.

## How it works
PDF -> page-aware chunks -> embeddings -> Qdrant
Question -> vector search + BM25 -> rank fusion -> LLM answer with [n] citations

## Run
    cp .env.example .env      # add your key and model names
    docker compose up --build
Open http://localhost:8000/docs

Without Docker:

    pip install -r requirements-dev.txt
    set -a; . ./.env; set +a
    uvicorn app.main:app --reload

## Test (no API key needed)
    python -m pytest

## Limitations
- No login: for local use only
- Scanned PDFs are not supported (no OCR)
- BM25 scans every chunk per query: fine for small collections only
- A changed file re-uploaded under the same name keeps its old chunks
- If you change EMBED_MODEL, delete data/ and upload again

## Evaluation
    set -a; . ./.env; set +a
    python -m evals.run

Compares three chunk sizes on 20 questions (16 answerable, 4 not) about a fictional handbook.
Results go to evals/results/. This calls your model about 100 times plus embeddings.

| Metric | Meaning |
|---|---|
| hit@3 | Evidence appears in the top 3 chunks |
| mrr | How high the first correct chunk ranks |
| correct | Answer matches the expected one (model-judged) |
| faithful | Claims are supported by the sources (model-judged, non-refusals only) |
| refusal | Says "I don't know" to unanswerable questions |
| sec/q, tokens/q | Latency and chat tokens per question (judge tokens excluded) |

The judge uses the same model that answers, so spot-check details.json by hand.
The dataset is small, so one question moves a score by several points.
