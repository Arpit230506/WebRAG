from langchain_core.output_parsers import StrOutputParser

from retrieval.retriever import WebsiteRetriever
from generation.llm import get_llm
from generation.prompt import RAG_PROMPT


class WebsiteRAG:
    """
    End-to-end RAG pipeline.

    Website
        ↓
    Retriever
        ↓
    Context
        ↓
    Prompt
        ↓
    Gemini
        ↓
    Answer
    """

    def __init__(self):
        self.retriever = WebsiteRetriever()
        self.llm = get_llm()
        self.parser = StrOutputParser()

    def ask(self, question: str):

        # Retrieve only once
        docs = self.retriever.retrieve(question)

        # Build context
        context = ""

        for i, doc in enumerate(docs, start=1):

            context += f"""
Document {i}

Title: {doc.metadata.get("title", "Unknown")}
Source: {doc.metadata.get("source", "Unknown")}

Content:
{doc.page_content}

{'=' * 80}

"""

        # Generate answer
        prompt = RAG_PROMPT.format(
            context=context,
            question=question,
        )

        response = self.llm.invoke(prompt)
        answer = self.parser.invoke(response)

        # Remove duplicate sources
        seen = set()
        sources = []

        for doc in docs:

            url = doc.metadata.get("source")

            if url not in seen:
                seen.add(url)

                sources.append(
                    {
                        "title": doc.metadata.get("title"),
                        "url": url,
                    }
                )

        return {
            "answer": answer,
            "sources": sources,
        }