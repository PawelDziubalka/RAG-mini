# Uwierzytelnianie i SSO (przykładowy dokument)

Ten plik to fikcyjna dokumentacja produktu "Acme Panel", przygotowana tylko do nauki RAG.

## Logowanie hasłem

Domyślnie użytkownicy logują się adresem e-mail i hasłem. Hasło musi mieć co najmniej 12 znaków.
Po pięciu nieudanych próbach konto jest blokowane na 15 minut.

## Konfiguracja SSO

Single Sign-On włącza administrator organizacji w zakładce Ustawienia > Bezpieczeństwo > SSO.
Obsługiwane protokoły to SAML 2.0 i OpenID Connect (OIDC).

Kroki dla OIDC:
1. W dostawcy tożsamości (np. Azure AD / Entra ID, Okta, Keycloak) utwórz aplikację typu "Web".
2. Jako adres przekierowania (redirect URI) wpisz `https://panel.acme.example/auth/callback`.
3. Skopiuj Client ID, Client Secret i adres issuer do formularza SSO w Acme Panel.
4. Kliknij "Testuj połączenie", a potem "Włącz SSO".

Po włączeniu SSO logowanie hasłem można wyłączyć dla wszystkich poza kontem awaryjnym (break-glass).

## Uwierzytelnianie dwuskładnikowe

2FA działa z aplikacjami TOTP (Google Authenticator, 1Password) i kluczami FIDO2.
Administrator może wymusić 2FA dla całej organizacji.
