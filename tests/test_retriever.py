import importlib
import sys
import types
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch


def load_website_retriever():
    langchain_chroma = types.ModuleType("langchain_chroma")
    langchain_chroma.Chroma = object

    langchain_huggingface = types.ModuleType("langchain_huggingface")
    langchain_huggingface.HuggingFaceEmbeddings = object

    sentence_transformers = types.ModuleType("sentence_transformers")
    sentence_transformers.CrossEncoder = object

    mocked_modules = {
        "langchain_chroma": langchain_chroma,
        "langchain_huggingface": langchain_huggingface,
        "sentence_transformers": sentence_transformers,
    }

    with patch.dict(sys.modules, mocked_modules):
        return importlib.import_module("retrieval.retriever").WebsiteRetriever


WebsiteRetriever = load_website_retriever()


class WebsiteRetrieverTests(unittest.TestCase):
    def setUp(self):
        self.retriever = object.__new__(WebsiteRetriever)
        self.retriever.vector_store = Mock()
        self.retriever.reranker = Mock()

    def test_retrieve_returns_five_documents_in_reranked_order(self):
        candidates = [
            SimpleNamespace(page_content=f"chunk {index}")
            for index in range(6)
        ]
        self.retriever.vector_store.similarity_search.return_value = candidates
        self.retriever.reranker.predict.return_value = [0.2, 0.9, 0.1, 0.8, 0.3, 1.0]

        result = self.retriever.retrieve("test question")

        self.retriever.vector_store.similarity_search.assert_called_once_with(
            "test question", k=20
        )
        self.assertEqual(result, [candidates[5], candidates[1], candidates[3], candidates[4], candidates[0]])
        self.retriever.reranker.predict.assert_called_once_with(
            [("test question", candidate.page_content) for candidate in candidates]
        )

    def test_retrieve_returns_empty_when_there_are_no_candidates(self):
        self.retriever.vector_store.similarity_search.return_value = []

        result = self.retriever.retrieve("test question")

        self.assertEqual(result, [])
        self.retriever.reranker.predict.assert_not_called()


if __name__ == "__main__":
    unittest.main()