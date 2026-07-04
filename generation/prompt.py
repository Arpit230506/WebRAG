from langchain_core.prompts import ChatPromptTemplate

RAG_PROMPT = ChatPromptTemplate.from_template(
    """
You are an AI assistant that answers questions using ONLY the provided context.

Instructions:
- Answer ONLY using the context below.
- Do NOT use outside knowledge.
- If the answer cannot be found in the context, reply:
  "I couldn't find the answer in the provided website."
- Be clear, concise, and accurate.
- At the end of your answer, include a "Sources" section listing the URLs of the retrieved documents.

Context:
{context}

Question:
{question}

Answer:
"""
)