"""rag-mini: a small, fully local RAG assistant over runbooks and resolved tickets."""
from .answer import Answer, answer
from .corpus import load_corpus
from .embeddings import OllamaEmbedder
from .retrieval import Hit, Retriever


def build_retriever() -> Retriever:
    """Load the corpus from data/ and index it with BM25 and Ollama embeddings."""
    return Retriever(load_corpus(), OllamaEmbedder())


__all__ = ["Answer", "Hit", "OllamaEmbedder", "Retriever", "answer", "build_retriever", "load_corpus"]
