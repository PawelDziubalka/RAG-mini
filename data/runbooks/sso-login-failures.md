# Customer Portal: SSO login failures

The Customer Portal supports single sign-on over OpenID Connect (OIDC) with the customer's
identity provider.

## Symptoms and causes

### Redirect loop after login

The user signs in at the identity provider, comes back to the portal and is sent to the
login page again. Usual causes:
- the portal's clock is off by more than 60 seconds, so tokens look expired or not yet valid;
- cookies are blocked for the portal domain by a browser policy.

Check time sync with `timedatectl` on the portal nodes before anything else.

### "redirect_uri mismatch"

The redirect URI registered at the identity provider must be exactly
`https://portal.example.net/auth/callback`, including the scheme and without a trailing slash.

### "invalid_client"

The client secret has expired or was rotated by the customer. Client secrets at most customers
expire every 12 months. Ask the customer's identity team for a new secret and store it with
`portalctl sso set-secret --tenant <id>`. Never ask the customer to send a secret by e-mail;
use the secure upload link.

## Break-glass access

Each tenant has one break-glass account that can sign in with a password when SSO is down.
Using it requires a P2 incident ticket and must be reported to the customer within 24 hours.
