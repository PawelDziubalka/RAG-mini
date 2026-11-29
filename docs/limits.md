# Limity API (przykładowy dokument)

Fikcyjna dokumentacja produktu "Acme Panel", przygotowana tylko do nauki RAG.

## Limit zapytań

Plan Free: 60 zapytań na minutę na klucz API.
Plan Pro: 600 zapytań na minutę na klucz API.
Plan Enterprise: limit ustalany indywidualnie, domyślnie 3000 zapytań na minutę.

Limit liczony jest w oknie przesuwnym 60 sekund.

## Przekroczenie limitu

Po przekroczeniu limitu API zwraca kod HTTP 429 Too Many Requests.
Nagłówek `Retry-After` podaje liczbę sekund do ponowienia próby.
Klient powinien ponawiać zapytania z wykładniczym opóźnieniem (exponential backoff).

## Rozmiar zapytania

Maksymalny rozmiar treści zapytania to 10 MB. Większe pliki wysyłaj przez endpoint `/uploads`
w częściach po 5 MB.
