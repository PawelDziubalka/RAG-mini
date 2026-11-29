# Nightly backups and restore

## Schedule and retention

Full backups of the production databases run every night at 01:30 UTC. Daily backups are kept
for 30 days and monthly backups (from the first day of the month) for 12 months. WAL archiving
allows point-in-time recovery (PITR) to any moment in the last 7 days.

Backups are stored encrypted in a separate storage account in another region.

## Checking a failed backup job

1. Open the job history in the scheduler and read the last 50 log lines of the failed run.
2. The most common causes are an expired storage credential and a full staging disk on the
   backup host (`/srv/backup-staging`).
3. After fixing the cause, start the job manually: `backupctl run --db <name>`.
   A manual run does not change the retention schedule.

## Restore to a point in time

1. Get written approval from the customer contact: a restore overwrites data.
2. Restore into a new instance first, never directly over production:
   `backupctl restore --db <name> --target-time "2026-05-04 13:45:00+00" --to <new-instance>`
3. Ask the customer to verify the data on the new instance, then switch the application's
   connection string.

## Restore tests

A restore test of every production database is done quarterly and recorded in the service
report. A backup that was never restored is not considered verified.
