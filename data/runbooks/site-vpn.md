# Site-to-site VPN to customer plants

Production plants connect to the monitoring platform over IPsec site-to-site tunnels. Plant
data collectors (historian gateways) send process data through these tunnels.

## Tunnel down alert

The `vpn-tunnel-down` alert fires after a tunnel has been down for 5 minutes. Data collectors
buffer up to 24 hours of data locally, so short outages lose no data, but dashboards for the
plant stop updating.

## Diagnosis

1. Check phase 1 (IKE) status on our gateway: `ipsec statusall <tunnel-name>`.
2. If phase 1 fails with "NO_PROPOSAL_CHOSEN", the plant side changed its encryption settings.
   Compare the proposals with the values in the customer's network sheet.
3. If phase 1 is up but phase 2 fails, the traffic selectors (subnets) usually do not match.
4. If nothing reaches our gateway at all, the plant's internet link or firewall is the likely
   cause: contact the plant's OT contact person, not the customer's central IT.

## Rules for OT networks

Never restart or reconfigure equipment on the plant side. Changes on the plant network are made
only by the plant's own staff, in their maintenance windows. Our side of the tunnel may be
restarted at any time with `ipsec restart <tunnel-name>`.

## Escalation

If a tunnel is down for more than 8 hours, inform the service manager: local buffers on the
data collectors will be full after 24 hours.
