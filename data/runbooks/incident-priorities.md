# Incident priorities and SLA

## Priorities

| Priority | Meaning | Response time | Resolution target |
|---|---|---|---|
| P1 | Service down for all users or data loss in progress | 15 minutes | 4 hours |
| P2 | Major function broken or many users affected | 30 minutes | 8 hours |
| P3 | Minor function broken, workaround exists | 4 business hours | 3 business days |
| P4 | Question or cosmetic issue | 1 business day | 10 business days |

Response time means the first human reply to the customer, not an automatic acknowledgement.

## Paging

P1 and P2 incidents page the on-call engineer immediately. P1 incidents also page the service
manager. Outside business hours P3 and P4 tickets wait for the next business day.

## Changing priority

The engineer may raise the priority at any time. Lowering a P1 or P2 needs the customer's
agreement, recorded in the ticket.

## SLA clock

The SLA clock stops while the ticket waits for the customer ("Pending customer" status) and
restarts when the customer replies. A ticket with no customer reply for 10 business days may be
closed after one reminder.
