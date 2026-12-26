# Curriculum-Based AI Tutor (NCERT Class 8 Science) — Technical Report

## 1. Executive Summary & Objective
This project delivers an end-to-end **Retrieval-Augmented Generation (RAG) AI Tutor** strictly grounded in the **13 chapters of NCERT Class 8 Science**. Designed for middle-school learners, the assistant answers textbook questions in grade-appropriate language, cites exact chapter, section, and page sources for transparency, rejects out-of-syllabus queries with a polite fallback, and logs every interaction for continuous error analysis.

Key quantitative outcomes across the 20-question benchmark (`evaluation.csv`):
- **100% Chapter Retrieval Accuracy (19/19)** across all 13 NCERT chapters (`0.6207` mean in-syllabus cosine similarity).
- **100% Out-of-Syllabus Routing Accuracy (20/20)** using a `0.28` cosine relevance threshold (`Q20` scored `0.2025` and triggered the fallback cleanly).
- **LoRA Alignment Gains on `google/flan-t5-small`**: Fine-tuning 1.76% of parameters (`1.38M` / `78.3M`) on 100 disjoint curated Q-A pairs raised **Mean BLEU** from `0.0813` to **`0.1227`** (+50.9% relative) and **Mean ROUGE-L** from `0.2315` to **`0.3334`** (+44.0% relative).

---

## 2. System Architecture & Methodology

### 2.1 Textbook Ingestion & Cleaning (`class8_science.jsonl`)
The 13 official NCERT Class 8 Science chapter PDFs (`hesc101.pdf`–`hesc113.pdf`) were parsed with PyMuPDF (`pymupdf`) using layout-aware two-column block ordering so left-column and right-column prose remain contiguous while full-width headings/banners stay in reading order. Boilerplate headers/footers (e.g., `2024-25`, `Rationalised`, standalone page numbers), `KEYWORDS` word-banks, and end-of-chapter `Exercises` were stripped to avoid polluting semantic retrieval with unanswered exercise prompts. Section headings (`1.1`, `1.2`, ..., `What You Have Learnt`) were tracked and text was split on sentence boundaries into **395 chunks** (`max_words=180`, `overlap_words=35`; average `133.0` words/chunk, range `20–180`).

### 2.2 Embeddings & Haystack FAISS Vector Store
Each chunk is formatted with chapter and section context (`[Chapter Title | Section] text`) and embedded into 384-dimensional unit vectors using **`sentence-transformers/all-MiniLM-L6-v2`**. Vectors and metadata (`chunk_id`, `chapter_number`, `chapter_title`, `section`, `page`, `raw_text`) are stored in **`FAISSDocumentStore`** (`Flat` index) via **Haystack** (`haystack-ai` + `faiss-haystack`) and persisted to `faiss_index/ncert_class8.faiss`. A Haystack `Pipeline` connects a custom `MiniLMTextEmbedder` component to `FAISSEmbeddingRetriever(top_k=10)`.

### 2.3 Hybrid Evidence Focusing, Guardrails & LangChain RAG
1. **Hybrid Chunk Re-ranking**: Top-10 FAISS hits are re-ranked by `0.80 * cosine_sim + 0.20 * keyword_overlap`, keeping the top 3 chunks.
2. **Sentence-Level Evidence Focusing**: Candidate sentences from the top 3 chunks are scored with `0.75 * sentence_cosine + 0.25 * keyword_overlap`, selecting the top 5 sentences (`top_k_sents=5`) in natural reading order to stay within the generator's 512-token context window.
3. **Out-of-Syllabus Gating**: If the maximum retrieval cosine similarity falls below `0.28`, generation is bypassed and the tutor returns: *"I’m focused on Class 8 Science; try re-phrasing or asking a question from the 13 NCERT Class 8 Science chapters."*
4. **LangChain Generation & Audit Logging**: A LangChain `PromptTemplate | LLM` chain wraps `Seq2SeqLangChainLLM` (or optional `OpenAIGPTLangChainLLM` for `gpt-3.5-turbo` when `OPENAI_API_KEY` is set). Every query, score, citation, and answer is logged to `logs/query_logs.jsonl`.

### 2.4 LoRA Fine-Tuning on `FLAN-T5-Small`
Un-tuned `google/flan-t5-small` (77M parameters) often emits terse fragments (e.g., `"(ii)"` on `Q01`). Using **PEFT LoRA** (`r=16`, `lora_alpha=32`, `lora_dropout=0.05`, `target_modules=["q", "k", "v", "o"]`), we trained `1,376,256` adapter parameters (1.7568% of total) for 6 epochs (`lr=1e-3`, batch size 16) on **100 curated NCERT Q-A pairs** strictly disjoint from the 20 evaluation queries. Training completed in `365.2s` on CPU (final loss `2.2759`) and saved to `models/flan_t5_lora_class8`.

---

## 3. Evaluation Results & Error Analysis

### 3.1 Quantitative Benchmark (20 Diverse Queries)
| Configuration | Scope | Mean BLEU | Mean ROUGE-L | Mean Cosine Sim | Out-of-Syllabus Accuracy |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Base `FLAN-T5-Small` (Pre-LoRA)** | All 20 queries | 0.0813 | 0.2315 | 0.5998 | 100% (1/1) |
| **LoRA `FLAN-T5-Small` (Post-LoRA)** | All 20 queries | **0.1227** | **0.3334** | **0.5998** | **100% (1/1)** |
| **LoRA `FLAN-T5-Small` (In-Syllabus Only)** | 19 NCERT queries | 0.0765 | 0.2983 | 0.6207 | — |

### 3.2 Human Review Summary & Qualitative Error Analysis
- **Strong (4/20 — `Q01`, `Q05`, `Q09`, `Q10`)**: Clear, factually faithful definitions (e.g., `Q05` carbonisation `ROUGE-L=0.4889`, `Q09` endemic species `0.5000`, `Q10` Red Data Book `0.5263`).
- **Partial (5/20 — `Q11`, `Q14`, `Q16`, `Q18`, `Q19`)**: Core concept captured, but a two-part question was half-answered (e.g., `Q11` defined internal fertilisation without contrasting external fertilisation; `Q16` stated the 20–20,000 Hz audible range without addressing vacuum propagation).
- **Needs Improvement (10/20)** — three root causes identified from `logs/query_logs.jsonl`:
  1. *77M Parameter Capacity Limit*: Small Seq2Seq models struggle to synthesize multi-sentence explanations or causal links (`Q07` electrical/oil fires, `Q15` friction as a necessary evil, `Q17` why chromium is used in electroplating).
  2. *Distractor Sentence Attraction*: In `Q14` (`0.3165` cosine), the porter-on-head example in Section 8.8 ranked alongside school-bag straps, causing the small model to mention `"head"` instead of shoulders.
  3. *Section-Level Ambiguity*: In `Q19`, `13.3 Regular and Diffused Reflection` outranked `13.2 Laws of Reflection` because it repeated the phrase `"laws of reflection"`.
- **Out-of-Syllabus Pass (1/20 — `Q20`)**: `"Who won the Cricket World Cup in 2023..."` scored `0.2025` cosine and cleanly returned the fallback message.

---

## 4. Interactive Demo & Future-Work Roadmap

### 4.1 Streamlit Application (`app.py`)
The single-page Streamlit demo (`streamlit run app.py`) provides persistent chat history (`st.session_state`), chapter-level filtering (Ch 1–13), backend switching (`FLAN-T5-Small LoRA`, `FLAN-T5-Small Base`, or `OpenAI GPT-3.5-Turbo`), adjustable relevance threshold, collapsible textbook citations, and live JSONL audit logging.

### 4.2 Future-Work Roadmap
1. **Model Scaling / Hosted Inference**: Upgrade the generator from 77M `FLAN-T5-Small` to `FLAN-T5-Base`/`Large` (250M–780M), quantized `Llama-2-7B-Chat` / `Llama-3-8B`, or `GPT-3.5/4o-mini` via the built-in LangChain hook to eliminate multi-part omissions.
2. **Cross-Encoder Re-Ranking & BM25 Fusion**: Add Reciprocal Rank Fusion (BM25 + `all-MiniLM-L6-v2`) and a lightweight cross-encoder (`ms-marco-MiniLM-L-6-v2`) to resolve section-level ambiguity (e.g., `Q19`, `Q14`).
3. **Multimodal Diagram & Table Support**: Index NCERT figures (`Fig. 4.13` candle flame zones, `Fig. 6.12` binary fission) and tables via vision-language captions.
4. **Pedagogical Socratic Mode & Telemetry**: Use `logs/query_logs.jsonl` for active-learning Q-A curation and add hint-first tutoring prompts for Class 8 exam preparation.
