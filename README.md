# Curriculum-Based AI Tutor

A retrieval-augmented generation (RAG) prototype for NCERT Class 8 Science. It combines retrieval from curriculum material, evidence ranking, answer generation, citations and out-of-syllabus fallback in a Streamlit chat interface.

## Architecture
Authorized curriculum PDFs → text extraction and chunking → MiniLM embeddings → Haystack / FAISS retrieval → evidence re-ranking → LangChain / FLAN-T5 generation → cited answer.

Optional LoRA fine-tuning and OpenAI generation are implemented in the supplied project.

## Setup
Python 3.10+ recommended; model downloads and sufficient RAM are required.
```bash
python -m venv .venv
pip install -r requirements.txt
pip install jupyter
jupyter notebook ai_tutor_class8.ipynb
```
Activate the environment before installing. Use the notebook to build a local corpus and index from authorized textbook PDFs (the `NCERT_PDF_DIR` environment variable can point to your local PDFs). Review its download and training cells before execution. After building the corpus and optional adapter, run:
```bash
streamlit run app.py
```
Use the local FLAN-T5 backend or supply your own OpenAI API key via the environment. Never commit keys.

## Repository structure
- `ai_tutor_class8.ipynb`: ingestion, embedding, retrieval, fine-tuning and evaluation workflow.
- `app.py`: chat UI, chapter selection, citations and relevance gating.
- `requirements.txt`: original dependency specification.
- `report.md`: original project report; reported metrics have not been independently reproduced.

## Public portfolio limitations
The textbook-derived corpus, FAISS index, trained adapter, evaluation CSV and query logs are excluded from this public package to avoid redistributing third-party content, private interactions or derived assets without review. The notebook's saved outputs were cleared; source cells are retained. The app requires locally generated artifacts to run. This is an educational prototype, not a validated teaching product; citations and answers require review.
