# Billing API: HTTP 429 and rate limits

## Default limits

Every tenant gets 600 requests per minute and a burst of 100 requests. Limits are counted
per API key, not per IP address. Batch endpoints (`/v2/invoices/batch`) count as 10 requests.

When a tenant exceeds the limit, the API returns `429 Too Many Requests` with a
`Retry-After` header in seconds. Clients should back off exponentially and honor that header.

## Diagnosing 429 errors

1. Open the "Billing API / Rate limits" dashboard and filter by the tenant's API key.
2. Check whether the spike comes from one API key or from many. One key usually means a
   retry loop in the client's integration.
3. Look for missing `Retry-After` handling in the client logs: requests arriving every few
   milliseconds after a 429 are a clear sign.

## Raising a tenant's limit

Raising a limit needs approval from the service manager. Limits can be raised to at most
3000 requests per minute without a capacity review.

1. Create a change request with the tenant ID, the requested limit and the business reason.
2. After approval, run `billingctl limits set --tenant <id> --rpm <value>`.
3. The change is live within 2 minutes; verify it on the dashboard.

## Escalation

If 429 errors affect more than 5 tenants at the same time, the problem is probably on our side
(for example a misconfigured gateway). Treat it as a P2 incident and page the platform on-call.
