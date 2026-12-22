"""rag-mini: a small, fully local RAG assistant over runbooks and resolved tickets."""
from .answer import Answer, answer
from .corpus import load_corpus
from .embeddings import OllamaEmbedder
from .rerank import LLMReranker
from .retrieval import Hit, Retriever
from .workflow import corrective_answer


def build_retriever() -> Retriever:
    """Load the corpus from data/ and index it with BM25 and Ollama embeddings."""
    return Retriever(load_corpus(), OllamaEmbedder(), LLMReranker())


__all__ = ["Answer", "Hit", "LLMReranker", "OllamaEmbedder", "Retriever", "answer", "build_retriever",
           "corrective_answer", "load_corpus"]
