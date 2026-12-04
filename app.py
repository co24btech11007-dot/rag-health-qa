"""Minimal web UI:  streamlit run app.py"""
import os
import warnings

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
warnings.filterwarnings("ignore")

import streamlit as st  # noqa: E402

from src.config import MIN_SCORE, SOURCE_URL, TOP_K  # noqa: E402
from src.rag import RAGPipeline  # noqa: E402

EXAMPLES = [
    "What does AB-PMJAY cover?",
    "What are the four pillars of Ayushman Bharat?",
    "What is ABHA?",
    "How is AI used to detect tuberculosis?",
]

st.set_page_config(page_title="India Health Q&A", page_icon="🩺", layout="centered")


@st.cache_resource(show_spinner="Loading the embedding model and index...")
def get_pipeline() -> RAGPipeline:
    return RAGPipeline()


st.title("India's Health Transformation: Q&A")
st.caption(f"Answers come only from the [PIB backgrounder]({SOURCE_URL}), "
           "using semantic search + retrieval-augmented generation.")

with st.sidebar:
    st.header("Settings")
    k = st.slider("Chunks to retrieve (top-k)", 1, 8, TOP_K)
    show_full = st.checkbox("Show full text of retrieved chunks", value=False)
    st.markdown(f"Questions whose best match scores below **{MIN_SCORE}** are answered "
                "as *not in the document* without calling the LLM.")

if "question" not in st.session_state:
    st.session_state.question = ""

cols = st.columns(len(EXAMPLES))
for col, example in zip(cols, EXAMPLES):
    if col.button(example, use_container_width=True):
        st.session_state.question = example

with st.form("ask"):
    question = st.text_input("Your question", key="question",
                             placeholder="e.g. How many Ayushman Arogya Mandirs are functional?")
    submitted = st.form_submit_button("Ask", type="primary")

if (submitted or question) and question.strip():
    with st.spinner("Searching the document and generating an answer..."):
        res = get_pipeline().ask(question, k=k)

    st.subheader("Answer")
    if res.error:
        st.error(res.answer)
        st.caption(res.error)
    elif res.refused:
        st.warning(res.answer)
    else:
        st.markdown(res.answer)

    if res.refused and not res.used_llm:
        st.caption("No passage was similar enough to the question, so the LLM was not called.")

    st.subheader("Closest passages" if res.refused else "Sources")
    for i, r in enumerate(res.sources, start=1):
        cited = i in res.cited
        label = f"{'✅ ' if cited else ''}[{i}] {r.matched_section} · similarity {r.score:.2f}"
        with st.expander(label, expanded=cited and not show_full):
            st.caption(r.title)
            st.markdown(r.chunk["text"] if show_full else r.matched_text[:600] +
                        ("..." if len(r.matched_text) > 600 else ""))
