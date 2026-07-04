import os
import shutil

import streamlit as st

from ingestion.loader import load_website
from ingestion.splitter import split_documents
from ingestion.embeddings import create_vector_store
from generation.generator import WebsiteRAG


# ==============================================================================
# PAGE CONFIG
# ==============================================================================

st.set_page_config(
    page_title="WebRAG",
    page_icon="🌐",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ==============================================================================
# SESSION STATE
# ==============================================================================

if "rag" not in st.session_state:
    st.session_state.rag = None

if "website_loaded" not in st.session_state:
    st.session_state.website_loaded = False

if "website_url" not in st.session_state:
    st.session_state.website_url = ""

if "messages" not in st.session_state:
    st.session_state.messages = []


# ==============================================================================
# HELPERS
# ==============================================================================

VECTOR_DB = "ingestion/vector_store"


def delete_vector_store():
    """
    Delete the previous ChromaDB before indexing a new website.
    """

    if os.path.exists(VECTOR_DB):
        shutil.rmtree(VECTOR_DB)


def index_website(url: str, depth: int):
    """
    Complete indexing pipeline.

    Website
        ↓
    Loader
        ↓
    Splitter
        ↓
    Embeddings
        ↓
    ChromaDB
    """

    delete_vector_store()

    with st.spinner("🌐 Crawling website..."):
        documents = load_website(
            url=url,
            max_depth=depth,
        )

    if len(documents) == 0:
        st.error("No pages found.")
        return False

    with st.spinner("✂️ Splitting documents..."):
        chunks = split_documents(documents)

    with st.spinner("🧠 Generating embeddings..."):
        create_vector_store(chunks)

    with st.spinner("🤖 Initializing RAG pipeline..."):
        st.session_state.rag = WebsiteRAG()

    st.session_state.website_loaded = True
    st.session_state.website_url = url

    st.success(
        f"""
Website indexed successfully!

Pages Loaded : {len(documents)}
Chunks Created : {len(chunks)}
"""
    )

    return True


# ==============================================================================
# SIDEBAR
# ==============================================================================

with st.sidebar:

    st.title("🌐 Website RAG")

    st.markdown(
        """
Ask questions about **any website** using
Retrieval-Augmented Generation (RAG).

The website is

- Crawled recursively
- Split into chunks
- Embedded
- Stored in ChromaDB
- Queried using semantic search
"""
    )

    st.divider()

    website_url = st.text_input(
        "Website URL",
        placeholder="https://docs.streamlit.io",
    )

    crawl_depth = st.slider(
        "Crawler Depth",
        min_value=1,
        max_value=5,
        value=2,
    )

    index_clicked = st.button(
        "🚀 Index Website",
        use_container_width=True,
    )

    if index_clicked:

        if website_url.strip() == "":
            st.warning("Please enter a website URL.")

        else:

            index_website(
                website_url.strip(),
                crawl_depth,
            )

    st.divider()

    if st.session_state.website_loaded:

        st.success("Knowledge Base Ready")

        st.write("Current Website")

        st.code(
            st.session_state.website_url,
            language=None,
        )

        if st.button(
            "🗑 Re-index Website",
            use_container_width=True,
        ):

            delete_vector_store()

            st.session_state.website_loaded = False
            st.session_state.website_url = ""
            st.session_state.messages = []
            st.session_state.rag = None

            st.rerun()

    else:

        st.info("No website indexed.")

    # ==============================================================================
# MAIN PAGE
# ==============================================================================

st.title("🌐 Website RAG Assistant")

st.markdown(
    """
Ask questions about any indexed website using **Retrieval-Augmented Generation (RAG)**.

The assistant answers **only using the indexed website** and provides the corresponding source pages.
"""
)

st.divider()


# ==============================================================================
# SHOW CHAT HISTORY
# ==============================================================================

for message in st.session_state.messages:

    with st.chat_message(message["role"]):

        st.markdown(message["content"])

        if (
            message["role"] == "assistant"
            and "sources" in message
            and len(message["sources"]) > 0
        ):

            with st.expander("📚 Sources Used"):

                for i, source in enumerate(message["sources"], start=1):

                    st.markdown(
                        f"""
**{i}. {source['title']}**

{source['url']}
"""
                    )


# ==============================================================================
# DISABLE CHAT IF WEBSITE NOT INDEXED
# ==============================================================================

if not st.session_state.website_loaded:

    st.info("👈 Please index a website from the sidebar before asking questions.")

    st.stop()


# ==============================================================================
# CHAT INPUT
# ==============================================================================

question = st.chat_input(
    "Ask something about the website..."
)

if question:

    # ----------------------------------------------------
    # USER MESSAGE
    # ----------------------------------------------------

    st.session_state.messages.append(
        {
            "role": "user",
            "content": question,
        }
    )

    with st.chat_message("user"):
        st.markdown(question)

    # ----------------------------------------------------
    # ASSISTANT
    # ----------------------------------------------------

    with st.chat_message("assistant"):

        with st.spinner("Thinking..."):

            result = st.session_state.rag.ask(question)

        answer = result["answer"]

        sources = result["sources"]

        st.markdown(answer)

        if len(sources) > 0:

            with st.expander("📚 Sources Used"):

                for i, source in enumerate(sources, start=1):

                    st.markdown(
                        f"""
**{i}. {source['title']}**

{source['url']}
"""
                    )

    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": answer,
            "sources": sources,
        }
    )    