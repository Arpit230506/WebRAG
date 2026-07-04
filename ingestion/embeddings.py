from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.documents import Document

import os


# Folder where Chroma will persist the vectors
CHROMA_PATH = "ingestion/vector_store"

# Embedding model
EMBEDDING_MODEL = "BAAI/bge-base-en-v1.5"


def create_vector_store(chunks: list[Document]) -> Chroma:
    """
    Creates a persistent ChromaDB vector store
    from the provided document chunks.
    """

    # Create directory if it doesn't exist
    os.makedirs(CHROMA_PATH, exist_ok=True)

    print("\nLoading Embedding Model...")

    embeddings = HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )

    print("Generating Embeddings...")

    vector_store = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=CHROMA_PATH,
        collection_name="website_rag",
    )

    print("\nEmbeddings Stored Successfully!")

    print(f"Chunks Indexed : {len(chunks)}")
    print(f"Database Path  : {CHROMA_PATH}")

    return vector_store