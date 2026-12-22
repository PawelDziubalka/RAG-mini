"""Thin wrapper around a local Ollama server: chat and embeddings.

Models can be changed with environment variables:
  RAG_LLM    chat model         (default: qwen3.5:9b)
  RAG_EMBED  embedding model    (default: nomic-embed-text)
  RAG_THINK  "0" to turn off a reasoning model's thinking, "1" to turn it on;
             unset leaves the model's default
"""
from __future__ import annotations

import os
import re

import numpy as np

LLM_MODEL = os.environ.get("RAG_LLM", "qwen3.5:9b")
EMBED_MODEL = os.environ.get("RAG_EMBED", "nomic-embed-text")
_THINK = os.environ.get("RAG_THINK")


def chat(system: str, user: str, schema: dict | None = None, model: str | None = None) -> str:
    """One chat call. With ``schema`` (a JSON Schema) Ollama only lets the model produce matching JSON."""
    import ollama  # imported here so tests run without the client installed

    kwargs = {"options": {"temperature": 0}}
    if schema:
        kwargs["format"] = schema
    if _THINK in ("0", "1"):
        kwargs["think"] = _THINK == "1"
    r = ollama.chat(model=model or LLM_MODEL,
                    messages=[{"role": "system", "content": system},
                              {"role": "user", "content": user}], **kwargs)
    text = r["message"]["content"]
    return re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()


def embed(texts: list[str], model: str | None = None) -> np.ndarray:
    import ollama

    v = np.array(ollama.embed(model=model or EMBED_MODEL, input=texts)["embeddings"], dtype=np.float32)
    return v / np.linalg.norm(v, axis=1, keepdims=True)   # unit vectors: dot product = cosine
