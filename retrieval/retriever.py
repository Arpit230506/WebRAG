from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings

# ----------------------------
# Configuration
# ----------------------------

CHROMA_PATH = "ingestion/vector_store"

EMBEDDING_MODEL = "BAAI/bge-base-en-v1.5"

COLLECTION_NAME = "website_rag"


class WebsiteRetriever:
    """
    Loads the persisted Chroma vector database and
    retrieves the most relevant chunks for a query.
    """

    def __init__(self):

        self.embeddings = HuggingFaceEmbeddings(
            model_name=EMBEDDING_MODEL,
            model_kwargs={"device": "cpu"},
            encode_kwargs={"normalize_embeddings": True},
        )

        self.vector_store = Chroma(
            persist_directory=CHROMA_PATH,
            embedding_function=self.embeddings,
            collection_name=COLLECTION_NAME,
        )

        self.retriever = self.vector_store.as_retriever(
            search_type="similarity",
            search_kwargs={"k": 5},
        )

    def retrieve(self, question: str):
        """
        Retrieve top-k relevant chunks.
        """

        return self.retriever.invoke(question)

    def retrieve_with_scores(self, question: str, k: int = 5):
        """
        Retrieve top-k chunks with similarity scores.
        Useful for debugging.
        """

        return self.vector_store.similarity_search_with_score(
            question,
            k=k,
        )