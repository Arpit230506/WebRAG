from urllib.parse import urlparse

from bs4 import BeautifulSoup
from langchain_community.document_loaders.recursive_url_loader import (
    RecursiveUrlLoader,
)


def extract_text(html: str) -> str:
    """
    Extract clean text from HTML.
    """

    soup = BeautifulSoup(html, "lxml")

    for tag in soup(
        [
            "script",
            "style",
            "noscript",
            "header",
            "footer",
            "nav",
            "aside",
        ]
    ):
        tag.decompose()

    return soup.get_text(separator="\n", strip=True)


def normalize_url(url: str) -> str:
    """
    Normalize URLs by removing trailing slashes while preserving
    the scheme, domain, path, query parameters, and fragments.
    """

    parsed = urlparse(url)

    normalized = (
        f"{parsed.scheme}://"
        f"{parsed.netloc}"
        f"{parsed.path}"
    ).rstrip("/")

    if parsed.query:
        normalized += f"?{parsed.query}"

    return normalized


def load_website(url: str, max_depth: int = 2):
    """
    Recursively crawl a website and return LangChain Documents.
    """

    loader = RecursiveUrlLoader(
        url=url,
        max_depth=max_depth,
        extractor=extract_text,
        prevent_outside=True,
        use_async=True,
    )

    documents = loader.load()

    # Normalize source URLs
    for doc in documents:
        if "source" in doc.metadata:
            doc.metadata["source"] = normalize_url(doc.metadata["source"])

    print(f"\nLoaded {len(documents)} pages.\n")

    return documents