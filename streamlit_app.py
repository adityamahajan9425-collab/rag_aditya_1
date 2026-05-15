"""
streamlit_app.py
────────────────
Web UI for ISRO / NASA Mission Brief RAG System.
Run: streamlit run streamlit_app.py
"""

import os
import streamlit as st
from rag_pipeline import ISRONASARagPipeline, MISSION_CORPUS

# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="ISRO/NASA Mission Brief RAG",
    page_icon="🚀",
    layout="wide",
)

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## ⚙️ Configuration")
    api_key = st.text_input("Anthropic API Key", type="password",
                            value=os.environ.get("ANTHROPIC_API_KEY", ""))
    top_k   = st.slider("Top-K chunks to retrieve", 2, 8, 4)
    st.markdown("---")
    st.markdown("### 📚 Loaded Missions")
    for m in MISSION_CORPUS:
        st.markdown(f"- **{m['title']}** `{m['agency']}`")
    st.markdown("---")
    st.caption("SISTec Gandhi Nagar | Build with RAG Workshop")

# ── Main header ───────────────────────────────────────────────────────────────
st.title("🚀 ISRO / NASA Mission Brief")
st.subheader("Retrieval-Augmented Generation (RAG) Science Explainer")
st.caption("Problem #10 | SISTec Gandhi Nagar | Two-Day RAG Workshop & Competition")

# ── Load pipeline (cached) ────────────────────────────────────────────────────
@st.cache_resource(show_spinner="Building vector index…")
def load_pipeline(key: str, k: int):
    if key:
        os.environ["ANTHROPIC_API_KEY"] = key
    return ISRONASARagPipeline(top_k=k, rebuild=True)

pipeline = None
if api_key:
    try:
        pipeline = load_pipeline(api_key, top_k)
        st.success("✅ RAG pipeline ready!")
    except Exception as e:
        st.error(f"Pipeline error: {e}")
else:
    st.warning("Enter your Anthropic API key in the sidebar to activate the LLM.")

# ── Tabs ──────────────────────────────────────────────────────────────────────
tab_qa, tab_timeline, tab_compare = st.tabs(["💬 Q&A", "📅 Timeline", "⚖️ Compare"])

# ─── Tab 1: Q&A ──────────────────────────────────────────────────────────────
with tab_qa:
    st.markdown("### Ask anything about ISRO / NASA missions")
    sample_qs = [
        "What instruments did Chandrayaan-3 carry?",
        "What did the Perseverance rover discover?",
        "Why is Aditya-L1 placed at Lagrange point L1?",
        "When did Mangalyaan reach Mars and what was its cost?",
        "What has JWST discovered so far?",
    ]
    st.markdown("**Sample questions:**")
    cols = st.columns(3)
    chosen_sample = None
    for i, sq in enumerate(sample_qs):
        if cols[i % 3].button(sq[:45] + "…" if len(sq) > 45 else sq, key=f"sq{i}"):
            chosen_sample = sq

    query = st.text_input("Your question:", value=chosen_sample or "")

    if st.button("🔍 Ask", type="primary") and query:
        if not pipeline:
            st.error("Pipeline not ready. Add API key.")
        else:
            with st.spinner("Retrieving and generating…"):
                result = pipeline.answer(query)

            st.markdown("#### 📝 Answer")
            st.markdown(result["answer"])

            st.markdown("#### 📚 Cited Source Chunks")
            for s in result["cited_sources"]:
                with st.expander(
                    f"Chunk {s['chunk_id']} | {s['title']} ({s['agency']}) | "
                    f"relevance: {s['score']:.3f}"
                ):
                    st.text(s["preview"])

# ─── Tab 2: Timeline ─────────────────────────────────────────────────────────
with tab_timeline:
    st.markdown("### Extract mission timeline")
    mission_names = [m["title"] for m in MISSION_CORPUS]
    selected = st.selectbox("Select mission:", mission_names)
    if st.button("📅 Extract Timeline"):
        if not pipeline:
            st.error("Pipeline not ready.")
        else:
            with st.spinner("Extracting…"):
                tl = pipeline.extract_timeline(selected)
            st.markdown(f"#### Timeline: {tl['mission']}")
            for event in tl["timeline_events"]:
                st.markdown(f"- {event}")

# ─── Tab 3: Compare ──────────────────────────────────────────────────────────
with tab_compare:
    st.markdown("### Compare two missions")
    mission_names = [m["title"] for m in MISSION_CORPUS]
    col1, col2 = st.columns(2)
    m1 = col1.selectbox("Mission 1:", mission_names, index=0)
    m2 = col2.selectbox("Mission 2:", mission_names, index=3)
    if st.button("⚖️ Compare"):
        if not pipeline:
            st.error("Pipeline not ready.")
        else:
            with st.spinner("Comparing…"):
                cmp = pipeline.compare_missions(m1, m2)
            st.markdown(cmp)
