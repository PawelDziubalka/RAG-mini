# Najprostszy eval wyszukiwania (z sekcji Ewaluacja w tutorialu).
# python eval.py
from rag import retrieve

# 20–50 prawdziwych pytań + plik, który MUSI trafić do top-k
golden = [
    {"q": "Jak skonfigurować SSO?",                 "src": "auth.md"},
    {"q": "Jaki jest limit zapytań do API?",         "src": "limits.md"},
    {"q": "Co oznacza błąd 429?",                    "src": "limits.md"},
    {"q": "Jak włączyć logowanie przez Azure AD?",   "src": "auth.md"},
    {"q": "Jak długo przechowujecie kopie zapasowe?", "src": "backup.md"},
    {"q": "Jak przywrócić dane z backupu?",          "src": "backup.md"},
]

def recall_at_k(k=4):
    hits = sum(any(h["src"].startswith(g["src"]) for h in retrieve(g["q"], k))
               for g in golden)
    return hits / len(golden)

for k in (1, 4, 10):
    print(f"recall@{k} = {recall_at_k(k):.0%}")
