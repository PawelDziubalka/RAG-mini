# Background job queue backlog

The Billing API processes invoices, PDF generation and e-mail delivery in background workers
that read from a job queue.

## Alert

The `queue-backlog` alert fires when more than 5000 jobs wait for longer than 10 minutes.
Customers notice delayed invoice PDFs and e-mails first.

## Diagnosis

1. Check whether workers are running: `kubectl get pods -l app=billing-worker`.
2. If workers are running but slow, look at the job error rate. A single poison job that
   fails and is retried forever can block a partition.
3. Check the PDF renderer: when it is slow, PDF jobs pile up while other job types are fine.

## Fixes

- **Scale workers:** `kubectl scale deploy/billing-worker --replicas=<n>`. Up to 12 replicas
  are allowed; above that the database connection pool runs out.
- **Poison jobs:** move the failing job to the dead-letter queue with
  `jobctl dlq move --job <id>` and open a problem ticket for the development team.
- **PDF renderer:** restart it with `kubectl rollout restart deploy/pdf-renderer`. Restarting
  is safe: jobs in progress are retried.

## After the incident

Jobs in the dead-letter queue are not retried automatically. List them in the incident report
so the development team can decide what to replay.
