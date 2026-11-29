# Kopie zapasowe (przykładowy dokument)

Fikcyjna dokumentacja produktu "Acme Panel", przygotowana tylko do nauki RAG.

## Harmonogram

Pełna kopia bazy danych powstaje codziennie o 02:00 UTC. Co godzinę zapisywane są przyrostowe
logi transakcji, więc w najgorszym razie tracisz dane z ostatniej godziny (RPO = 1 h).

## Retencja

Kopie dzienne przechowujemy 30 dni, tygodniowe 12 tygodni, a miesięczne 12 miesięcy.
Kopie są szyfrowane AES-256 i trzymane w innym regionie niż dane produkcyjne.

## Przywracanie

Przywrócenie danych zleca administrator w zakładce Ustawienia > Kopie zapasowe > Przywróć.
Wybierasz punkt w czasie, a system tworzy nowe środowisko z danymi z tego momentu.
Typowy czas przywrócenia to około 2 godziny (RTO = 2 h).
