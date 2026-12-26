"""
Streamlit Single-Page Chat Demo — Curriculum-Based AI Tutor (NCERT Class 8 Science)
Uses Haystack FAISSDocumentStore + all-MiniLM-L6-v2 + LangChain + LoRA-aligned FLAN-T5-Small
(with optional OpenAI GPT-3.5-Turbo when OPENAI_API_KEY is configured).
"""

import json
import os
import re
from dataclasses import replace
from datetime import datetime, timezone
from typing import Any, List, Optional

import numpy as np
import streamlit as st
import torch
from haystack import Document, Pipeline, component
from haystack.document_stores.types import DuplicatePolicy
from haystack_integrations.components.retrievers.faiss import FAISSEmbeddingRetriever
from haystack_integrations.document_stores.faiss import FAISSDocumentStore
from langchain_core.language_models.llms import LLM
from langchain_core.prompts import PromptTemplate
from peft import PeftModel
from sentence_transformers import SentenceTransformer
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
CORPUS_PATH = os.path.join(PROJECT_DIR, "class8_science.jsonl")
FAISS_INDEX_PATH = os.path.join(PROJECT_DIR, "faiss_index", "ncert_class8")
LORA_DIR = os.path.join(PROJECT_DIR, "models", "flan_t5_lora_class8")
LOG_PATH = os.path.join(PROJECT_DIR, "logs", "query_logs.jsonl")

EMBED_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
BASE_LLM_NAME = "google/flan-t5-small"
DEFAULT_THRESHOLD = 0.28

FALLBACK_RESPONSE = (
    "I’m focused on Class 8 Science; try re-phrasing or asking a question "
    "from the 13 NCERT Class 8 Science chapters."
)

CHAPTER_LIST = [
    (1, "Crop Production and Management"),
    (2, "Microorganisms: Friend and Foe"),
    (3, "Coal and Petroleum"),
    (4, "Combustion and Flame"),
    (5, "Conservation of Plants and Animals"),
    (6, "Reproduction in Animals"),
    (7, "Reaching the Age of Adolescence"),
    (8, "Force and Pressure"),
    (9, "Friction"),
    (10, "Sound"),
    (11, "Chemical Effects of Electric Current"),
    (12, "Some Natural Phenomena"),
    (13, "Light"),
]

STOPWORDS = {
    "what", "is", "are", "the", "a", "an", "in", "of", "on", "to", "for", "and", "or",
    "why", "how", "do", "does", "can", "between", "give", "examples", "which", "from",
    "with", "it", "its", "their", "called", "explain", "state", "describe", "two",
}

RAG_PROMPT = PromptTemplate.from_template(
    "Answer the Class 8 Science question using ONLY the textbook facts.\n"
    "Facts: {context}\nQuestion: {question}"
)


def _keywords(text: str) -> set[str]:
    return {w for w in re.findall(r"[a-z0-9]+", text.lower()) if len(w) > 2 and w not in STOPWORDS}


class Seq2SeqLangChainLLM(LLM):
    """LangChain LLM wrapper around HuggingFace Seq2Seq (FLAN-T5-Small / LoRA)."""

    tokenizer: Any
    model: Any
    max_new_tokens: int = 140

    @property
    def _llm_type(self) -> str:
        return "flan_t5_seq2seq"

    def _call(self, prompt: str, stop: Optional[List[str]] = None, **kwargs: Any) -> str:
        inputs = self.tokenizer(prompt, return_tensors="pt", max_length=512, truncation=True)
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=self.max_new_tokens,
                num_beams=2,
                no_repeat_ngram_size=3,
                repetition_penalty=1.2,
                early_stopping=True,
            )
        return self.tokenizer.decode(outputs[0], skip_special_tokens=True).strip()


class OpenAIGPTLangChainLLM(LLM):
    """Optional LangChain LLM wrapper for OpenAI GPT-3.5-Turbo."""

    api_key: str
    model_name: str = "gpt-3.5-turbo"
    temperature: float = 0.1
    max_tokens: int = 220

    @property
    def _llm_type(self) -> str:
        return "openai_gpt35"

    def _call(self, prompt: str, stop: Optional[List[str]] = None, **kwargs: Any) -> str:
        from openai import OpenAI

        client = OpenAI(api_key=self.api_key)
        resp = client.chat.completions.create(
            model=self.model_name,
            temperature=self.temperature,
            max_tokens=self.max_tokens,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are a friendly NCERT Class 8 Science AI tutor. "
                        "Confine your answer strictly to the provided textbook facts in grade-appropriate language."
                    ),
                },
                {"role": "user", "content": prompt},
            ],
        )
        return (resp.choices[0].message.content or "").strip()


@st.cache_resource(show_spinner="Loading SentenceTransformer & Haystack FAISS index...")
def load_retriever():
    embed_model = SentenceTransformer(EMBED_MODEL_NAME)

    @component
    class MiniLMTextEmbedder:
        @component.output_types(embedding=List[float])
        def run(self, text: str):
            emb = embed_model.encode(text, normalize_embeddings=True, show_progress_bar=False)
            return {"embedding": emb.tolist()}

    faiss_file = f"{FAISS_INDEX_PATH}.faiss"
    if os.path.exists(faiss_file):
        document_store = FAISSDocumentStore(index_path=FAISS_INDEX_PATH, index_string="Flat", embedding_dim=384)
    else:
        if not os.path.exists(CORPUS_PATH):
            raise FileNotFoundError(f"Corpus file not found at {CORPUS_PATH}")
        with open(CORPUS_PATH, "r", encoding="utf-8") as f:
            rows = [json.loads(line) for line in f if line.strip()]
        contents = [f"[{r['chapter_title']} | {r['section']}] {r['text']}" for r in rows]
        embs = embed_model.encode(contents, normalize_embeddings=True, show_progress_bar=False)
        docs = [
            Document(
                id=r["chunk_id"],
                content=c,
                embedding=e.tolist(),
                meta={
                    "chunk_id": r["chunk_id"],
                    "chapter_number": int(r["chapter_number"]),
                    "chapter_title": r["chapter_title"],
                    "section": r["section"],
                    "page": int(r["page"]),
                    "raw_text": r["text"],
                },
            )
            for r, c, e in zip(rows, contents, embs)
        ]
        document_store = FAISSDocumentStore(embedding_dim=384)
        document_store.write_documents(docs, policy=DuplicatePolicy.OVERWRITE)
        os.makedirs(os.path.dirname(FAISS_INDEX_PATH), exist_ok=True)
        document_store.save(FAISS_INDEX_PATH)

    pipeline = Pipeline()
    pipeline.add_component("text_embedder", MiniLMTextEmbedder())
    pipeline.add_component("retriever", FAISSEmbeddingRetriever(document_store=document_store, top_k=10))
    pipeline.connect("text_embedder.embedding", "retriever.query_embedding")
    return embed_model, document_store, pipeline


@st.cache_resource(show_spinner="Loading FLAN-T5-Small tutor model...")
def load_flan_model(use_lora: bool = True):
    tokenizer = AutoTokenizer.from_pretrained(BASE_LLM_NAME)
    model = AutoModelForSeq2SeqLM.from_pretrained(BASE_LLM_NAME)
    if use_lora and os.path.exists(os.path.join(LORA_DIR, "adapter_config.json")):
        model = PeftModel.from_pretrained(model, LORA_DIR)
    model.eval()
    return tokenizer, model


def retrieve_and_focus(
    query: str,
    embed_model: SentenceTransformer,
    pipeline: Pipeline,
    top_k_chunks: int = 3,
    top_k_sents: int = 5,
    chapter_filter: Optional[int] = None,
):
    filters = {"field": "meta.chapter_number", "operator": "==", "value": chapter_filter} if chapter_filter else None
    raw_hits = pipeline.run(
        {"text_embedder": {"text": query}, "retriever": {"top_k": 10, "filters": filters}}
    )["retriever"]["documents"]

    q_kw = _keywords(query)
    reranked = []
    for d in raw_hits:
        dist = (1.0 / d.score) - 1.0
        cos_sim = 1.0 - (dist / 2.0)
        d_kw = _keywords(d.content or "")
        lex = (len(q_kw & d_kw) / max(len(q_kw), 1)) if q_kw else 0.0
        hyb = 0.80 * cos_sim + 0.20 * lex
        reranked.append((d, cos_sim, hyb))

    reranked.sort(key=lambda x: -x[2])
    top_docs = [(d, cos) for d, cos, _ in reranked[:top_k_chunks]]

    cand_sents, seen = [], set()
    for d, _ in top_docs:
        for s in re.split(r"(?<=[.!?])\s+", d.meta["raw_text"]):
            s = s.strip()
            if len(s.split()) < 4 or s in seen:
                continue
            if re.match(r"^(Activity \d|Fig\. \d|Table \d|Can you|Do you recall|Let us find out)", s) and len(s.split()) < 14:
                continue
            seen.add(s)
            cand_sents.append(s)

    if not cand_sents:
        return top_docs, (top_docs[0][0].meta["raw_text"] if top_docs else "")

    q_emb = embed_model.encode(query, normalize_embeddings=True, show_progress_bar=False)
    s_embs = embed_model.encode(cand_sents, normalize_embeddings=True, show_progress_bar=False)
    cos_s = s_embs @ q_emb
    lex_s = np.array([len(q_kw & _keywords(s)) / max(len(q_kw), 1) for s in cand_sents])
    hyb_s = 0.75 * cos_s + 0.25 * lex_s
    top_idx = np.argsort(-hyb_s)[:top_k_sents]
    focused_context = " ".join(cand_sents[i] for i in sorted(top_idx))
    return top_docs, focused_context


def log_interaction(entry: dict[str, Any]) -> None:
    os.makedirs(os.path.dirname(LOG_PATH), exist_ok=True)
    with open(LOG_PATH, "a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")


def answer_query(
    query: str,
    embed_model: SentenceTransformer,
    pipeline: Pipeline,
    llm_chain: Any,
    threshold: float = DEFAULT_THRESHOLD,
    chapter_filter: Optional[int] = None,
) -> dict[str, Any]:
    hits, focused_ctx = retrieve_and_focus(
        query, embed_model, pipeline, top_k_chunks=3, top_k_sents=5, chapter_filter=chapter_filter
    )
    max_cos = max((c for _, c in hits), default=0.0)
    out_of_syllabus = max_cos < threshold

    if out_of_syllabus:
        answer = FALLBACK_RESPONSE
        citations = []
    else:
        answer = llm_chain.invoke({"context": focused_ctx, "question": query}).strip()
        citations = [
            {
                "chapter": f"Ch {d.meta['chapter_number']}: {d.meta['chapter_title']}",
                "section": d.meta["section"],
                "page": d.meta["page"],
                "cosine_sim": round(float(c), 4),
                "snippet": d.meta["raw_text"],
            }
            for d, c in hits[:2]
        ]

    log_entry = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "query": query,
        "chapter_filter": chapter_filter,
        "top_cosine": round(float(max_cos), 4),
        "out_of_syllabus": out_of_syllabus,
        "answer": answer,
        "top_citation": f"{citations[0]['chapter']} | {citations[0]['section']} (p.{citations[0]['page']})" if citations else "",
    }
    log_interaction(log_entry)
    return {
        "answer": answer,
        "citations": citations,
        "top_cosine": round(float(max_cos), 4),
        "out_of_syllabus": out_of_syllabus,
    }


def main():
    st.set_page_config(
        page_title="NCERT Class 8 Science AI Tutor",
        page_icon="🔬",
        layout="wide",
    )

    st.title("🔬 NCERT Class 8 Science — AI Tutor")
    st.caption(
        "Retrieval-Augmented Generation (RAG) tutor strictly grounded in the 13 NCERT Class 8 Science chapters "
        "using Haystack FAISS + all-MiniLM-L6-v2 + LangChain."
    )

    embed_model, document_store, retrieval_pipeline = load_retriever()

    with st.sidebar:
        st.header("Tutor Settings")
        st.info(f"Indexed Textbook Chunks: **{document_store.count_documents()}** (13 Chapters)")

        chapter_options = ["All Chapters"] + [f"Ch {num}: {title}" for num, title in CHAPTER_LIST]
        selected_ch = st.selectbox("Chapter Focus", chapter_options)
        chapter_filter = None if selected_ch == "All Chapters" else int(selected_ch.split(":")[0].replace("Ch ", ""))

        backend_choice = st.radio(
            "LLM Generator Backend",
            ["FLAN-T5-Small (LoRA Fine-Tuned)", "FLAN-T5-Small (Base)", "OpenAI GPT-3.5-Turbo"],
        )

        openai_key = ""
        if backend_choice == "OpenAI GPT-3.5-Turbo":
            openai_key = st.text_input(
                "OpenAI API Key",
                value=os.environ.get("OPENAI_API_KEY", ""),
                type="password",
                help="Required only for OpenAI GPT-3.5-Turbo mode.",
            )

        threshold = st.slider(
            "Out-of-Syllabus Cosine Threshold",
            min_value=0.15,
            max_value=0.50,
            value=DEFAULT_THRESHOLD,
            step=0.01,
            help="Queries with maximum textbook similarity below this cutoff trigger the fallback response.",
        )

        st.divider()
        st.subheader("Try Sample Questions")
        sample_questions = [
            "What is the difference between kharif crops and rabi crops?",
            "Why are school bags provided with broad straps?",
            "How does a lightning conductor protect a building?",
            "State the two laws of reflection of light.",
            "Who won the Cricket World Cup in 2023?",
        ]
        for sq in sample_questions:
            if st.button(sq, use_container_width=True):
                st.session_state["pending_prompt"] = sq

        if st.button("Clear Conversation", type="secondary", use_container_width=True):
            st.session_state["messages"] = []
            st.rerun()

        if os.path.exists(LOG_PATH):
            with open(LOG_PATH, "r", encoding="utf-8") as lf:
                log_lines = lf.readlines()
            st.caption(f"Audit log entries recorded: **{len(log_lines)}**")

    if backend_choice == "OpenAI GPT-3.5-Turbo":
        if not openai_key:
            st.warning("Enter an OpenAI API key in the sidebar or switch to local FLAN-T5-Small.")
            st.stop()
        llm_chain = RAG_PROMPT | OpenAIGPTLangChainLLM(api_key=openai_key)
    else:
        use_lora = backend_choice == "FLAN-T5-Small (LoRA Fine-Tuned)"
        tokenizer, model = load_flan_model(use_lora=use_lora)
        llm_chain = RAG_PROMPT | Seq2SeqLangChainLLM(tokenizer=tokenizer, model=model)

    if "messages" not in st.session_state:
        st.session_state["messages"] = [
            {
                "role": "assistant",
                "content": (
                    "Hello! I am your NCERT Class 8 Science AI Tutor. Ask me any question from Chapters 1 to 13, "
                    "and I will answer using textbook facts along with source citations."
                ),
                "citations": [],
                "meta": None,
            }
        ]

    for msg in st.session_state["messages"]:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg.get("meta"):
                st.caption(msg["meta"])
            if msg.get("citations"):
                with st.expander("View Textbook Source Citations"):
                    for idx, cit in enumerate(msg["citations"], start=1):
                        st.markdown(
                            f"**[{idx}] {cit['chapter']}** — *{cit['section']}* (Page {cit['page']} | Cosine: `{cit['cosine_sim']}`)"
                        )
                        st.caption(cit["snippet"])

    user_prompt = st.chat_input("Ask a question from NCERT Class 8 Science...")
    if not user_prompt and st.session_state.get("pending_prompt"):
        user_prompt = st.session_state.pop("pending_prompt")

    if user_prompt:
        st.session_state["messages"].append({"role": "user", "content": user_prompt})
        with st.chat_message("user"):
            st.markdown(user_prompt)

        with st.chat_message("assistant"):
            with st.spinner("Searching NCERT Class 8 Science textbook..."):
                res = answer_query(
                    user_prompt,
                    embed_model=embed_model,
                    pipeline=retrieval_pipeline,
                    llm_chain=llm_chain,
                    threshold=threshold,
                    chapter_filter=chapter_filter,
                )
            st.markdown(res["answer"])
            meta_str = (
                f"Out-of-syllabus guardrail triggered (Top Cosine: {res['top_cosine']})"
                if res["out_of_syllabus"]
                else f"Top Retrieval Cosine Similarity: {res['top_cosine']}"
            )
            st.caption(meta_str)
            if res["citations"]:
                with st.expander("View Textbook Source Citations"):
                    for idx, cit in enumerate(res["citations"], start=1):
                        st.markdown(
                            f"**[{idx}] {cit['chapter']}** — *{cit['section']}* (Page {cit['page']} | Cosine: `{cit['cosine_sim']}`)"
                        )
                        st.caption(cit["snippet"])

        st.session_state["messages"].append(
            {
                "role": "assistant",
                "content": res["answer"],
                "citations": res["citations"],
                "meta": meta_str,
            }
        )


if __name__ == "__main__":
    main()
