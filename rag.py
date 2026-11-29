# Minimalny RAG lokalnie: kod z ai-engineer-tutorial.html (sekcja RAG).
# Uruchom z folderu rag-mini:  python rag.py "Twoje pytanie"
# Dokumenty: wszystkie pliki *.md z folderu ./docs (także podfoldery).
import pathlib, sys, numpy as np, ollama

EMB = "nomic-embed-text"
LLM = "qwen3.5:9b"       # dowolny model czatu z `ollama list`
DOCS = pathlib.Path(__file__).parent / "docs"

def chunks(text, size=800, overlap=150):
    # najprostszy podział znakowy; lepiej: po nagłówkach i akapitach
    return [text[i:i + size] for i in range(0, len(text), size - overlap)]

def embed(texts):
    v = np.array(ollama.embed(model=EMB, input=texts)["embeddings"], dtype=np.float32)
    return v / np.linalg.norm(v, axis=1, keepdims=True)   # po normalizacji iloczyn = cosinus

# 1) INDEKSOWANIE
docs = [{"src": f"{p.name}#{i}", "text": c}
        for p in DOCS.glob("**/*.md")
        for i, c in enumerate(chunks(p.read_text(encoding="utf-8")))]
if not docs:
    sys.exit(f"Brak plików .md w {DOCS}")
index = embed([d["text"] for d in docs])

# 2) ZAPYTANIE
def retrieve(q, k=4):
    scores = index @ embed([q])[0]
    return [docs[i] for i in np.argsort(-scores)[:k]]

def ask(q, k=4):
    hits = retrieve(q, k)
    ctx = "\n\n".join(f'<doc id="{h["src"]}">\n{h["text"]}\n</doc>' for h in hits)
    system = ("Odpowiadaj wyłącznie na podstawie dokumentów. Po każdym fakcie podaj id "
              "dokumentu w nawiasie []. Jeśli dokumenty nie wystarczają, napisz, że nie wiesz.")
    r = ollama.chat(model=LLM, messages=[
        {"role": "system", "content": system},
        {"role": "user", "content": f"{ctx}\n\nPytanie: {q}"}])
    return r["message"]["content"]

if __name__ == "__main__":
    q = " ".join(sys.argv[1:]) or "Jak skonfigurować SSO?"
    print(f"Fragmentów w indeksie: {len(docs)}")
    print("Pobrane:", [h["src"] for h in retrieve(q)])
    print(ask(q))
