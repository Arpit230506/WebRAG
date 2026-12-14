from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from sentence_transformers import CrossEncoder

# ----------------------------
# Configuration
# ----------------------------

CHROMA_PATH = "ingestion/vector_store"

EMBEDDING_MODEL = "BAAI/bge-base-en-v1.5"
RERANKER_MODEL = "BAAI/bge-reranker-base"

CANDIDATE_K = 20
RESULT_K = 5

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

        self.reranker = CrossEncoder(RERANKER_MODEL, device="cpu")

    def retrieve(self, question: str):
        """
        Retrieve top-k relevant chunks.
        """

        candidates = self.vector_store.similarity_search(question, k=CANDIDATE_K)
        if not candidates:
            return []

        pairs = [(question, document.page_content) for document in candidates]
        scores = self.reranker.predict(pairs)
        ranked = sorted(
            zip(scores, candidates),
            key=lambda result: float(result[0]),
            reverse=True,
        )

        return [document for _, document in ranked[:RESULT_K]]

    def retrieve_with_scores(self, question: str, k: int = 5):
        """
        Retrieve top-k chunks with similarity scores.
        Useful for debugging.
        """

        return self.vector_store.similarity_search_with_score(
            question,
            k=k,
        )