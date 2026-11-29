# PostgreSQL: disk usage alerts

## Alert thresholds

The `pg-disk-usage` alert fires at 85% (warning) and 92% (critical) of the data volume.
At 95% PostgreSQL may stop accepting writes, so a critical alert is handled as a P2 incident.

## Find what is using the space

1. Check the WAL directory size: `du -sh /var/lib/postgresql/16/main/pg_wal`.
2. If WAL is large, look for inactive replication slots:
   `SELECT slot_name, active, restart_lsn FROM pg_replication_slots;`
   An inactive slot keeps WAL forever. This was the root cause in most past incidents.
3. Otherwise find the largest tables:
   `SELECT relname, pg_size_pretty(pg_total_relation_size(relid)) FROM pg_statio_user_tables ORDER BY pg_total_relation_size(relid) DESC LIMIT 10;`

## Fixes

### Inactive replication slot

Confirm with the DBA on duty that the replica is decommissioned, then drop the slot:
`SELECT pg_drop_replication_slot('<slot_name>');`
Never drop a slot that belongs to a running replica: the replica would need a full rebuild.

### Table bloat

Run `VACUUM (VERBOSE, ANALYZE) <table>;` during low traffic. `VACUUM FULL` locks the table and
is allowed only in a maintenance window.

### Expanding the volume

Volumes can be grown online by up to 50% without a change request. Larger growth needs a
change request and a capacity review.
