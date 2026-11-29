# TLS certificates: expiry and renewal

## How renewal works

Public certificates are issued over ACME and renewed automatically 30 days before expiry.
The `cert-expiry` alert fires when a certificate has less than 14 days left, which means
automatic renewal has already failed at least once.

## Common renewal failures

- **HTTP-01 challenge blocked:** a firewall or WAF rule blocks `/.well-known/acme-challenge/`.
  Allow the path for the ACME validation servers and retry.
- **DNS moved:** the domain no longer points to our load balancer, often after the customer
  changed DNS providers. Ask the customer to restore the record or switch to DNS-01 validation.
- **Rate limit at the CA:** too many failed attempts for the same domain. Wait one hour before
  retrying; do not loop retries.

## Manual renewal

Run `certctl renew --domain <domain> --force`, then check the new expiry date with
`certctl show --domain <domain>`. Reload the ingress controller only if the new certificate
is not picked up within 5 minutes.

## Customer-provided certificates

Some customers supply their own certificates (for example for internal domains). These are
not renewed automatically: notify the customer contact 30 days before expiry and record the
reminder in the ticket.
