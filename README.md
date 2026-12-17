# Pitch Deck Number Checker

Extracts text from startup pitch deck PDFs, splits slides into overlapping chunks, stores embeddings in FAISS using a local `sentence-transformers` model (`sentence-transformers/all-MiniLM-L6-v2`), extracts key startup metrics (`revenue`, `users`, `market_size`, `funding_ask`), and flags cross-slide or logical inconsistencies.

## Project Structure

- `pitch_deck_checker/pdf_extractor.py`: Extracts per-slide text via PyMuPDF (`pymupdf`) with `pypdf` fallback.
- `pitch_deck_checker/chunker.py`: Splits slide text into overlapping boundary-aware chunks tied to `slide_number`.
- `pitch_deck_checker/vector_store.py`: Embeds chunks locally with `sentence-transformers` and indexes them in `faiss.IndexFlatIP`.
- `pitch_deck_checker/number_extractor.py`: Queries FAISS per metric category and parses currencies, scales (`K`/`M`/`B`), timeframes, and sub-metrics (`ARR`, `MRR`, `TAM`, `SAM`, `SOM`, `MAU`, `DAU`, `active_users`, `paying_customers`, `funding_ask`).
- `pitch_deck_checker/consistency.py`: Flags cross-slide mismatches, ARR vs `MRR * 12` discrepancies, `TAM >= SAM >= SOM` violations, and user funnel contradictions.
- `pitch_deck_checker/api.py`: FastAPI service (`GET /health`, `POST /analyze`, `GET /search`).
- `pitch_deck_checker/cli.py`: CLI runner for analyzing local PDF files.
- `samples/`: Sample startup pitch decks (`sample_pitch_deck.pdf` with deliberate cross-slide discrepancies and `consistent_pitch_deck.pdf`).

## Setup

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python fastapi uvicorn python-multipart pypdf pymupdf faiss-cpu sentence-transformers pytest httpx
```

## Usage

### 1. Run via CLI

```bash
.venv/bin/python -m pitch_deck_checker.cli samples/sample_pitch_deck.pdf
# Or JSON output:
.venv/bin/python -m pitch_deck_checker.cli samples/sample_pitch_deck.pdf --json
```

### 2. Run as a FastAPI Service

```bash
.venv/bin/uvicorn pitch_deck_checker.api:app --reload --port 8000
```

Analyze a PDF:

```bash
curl -X POST "http://127.0.0.1:8000/analyze" \
  -F "file=@samples/sample_pitch_deck.pdf"
```

Query the FAISS index of the last analyzed deck:

```bash
curl "http://127.0.0.1:8000/search?query=funding%20ask&top_k=3"
```

## Tests

```bash
.venv/bin/pytest -v
```

## output
<img width="1097" height="174" alt="Screenshot 2026-12-17 at 1 43 20 PM" src="https://github.com/user-attachments/assets/78ae90f0-ad4d-40cb-94cc-246ea2e6e2be" />
<img width="1097" height="869" alt="Screenshot 2026-12-17 at 1 43 08 PM" src="https://github.com/user-attachments/assets/24e3ed21-8045-48d8-8e92-07fd89b19a0a" />

## Notes for Future Improvements

- Add OCR / vision-based slide parsing to capture metrics embedded inside charts, tables, and image-only PDF slides.
- Pair FAISS retrieval with a small structured LLM or NER pass for complex phrasing, multi-currency normalization, and nuanced timeframes.
- Scope FAISS indexes by deck/session ID with persistent storage instead of a single in-memory `_LAST_STORE` global for concurrent FastAPI requests.

