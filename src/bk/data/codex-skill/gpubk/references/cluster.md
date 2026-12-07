# GPUBK Cluster (multi-node) Use

Read this only when `bk c status --json` succeeds (CLI) or `get_gpu_cluster_context` is
present (MCP): a trusted node catalog is configured. On a single host, ignore this file.

## Interfaces

If `get_gpu_cluster_context` is present, a trusted catalog is configured. For a
cross-node request, call `check_gpu_cluster_readiness` once in the session (with
`require_jobs=true` before scheduled launch), use `recommend_cluster_gpu_booking`, then
`create_cluster_gpu_booking` for the requested reservation. Preserve the returned node name in
`NODE/ID`; use that qualified ID with `edit_my_cluster_gpu_booking` or
`cancel_my_cluster_gpu_booking`. Reuse the same operation ID only for an exact retry
and never reroute an uncertain write.

## CLI

When `bk c status --json` succeeds, the client has a federated node catalog.
Run `bk c check --json` before the first cross-node write in a session; do not route
to a node whose catalog entry has `enabled=false` or whose check status is not `ready`.
Before relying on scheduled launch across the cluster, run `bk c check --jobs --json`
and require every enabled node's worker check to pass. A normal check may remain ready
for reservation-only use while warning that an existing pending job lacks a running worker.
Use `bk c rec COUNT DURATION --json` before a cross-node write and keep the
returned node name attached to every reservation ID. Use `bk c COUNT DURATION --json`
for automatic single-node placement or `bk @NODE ... --json` for an explicit node.
Agents should pass exact ISO 8601 through `--start`. The human `-t/--at` form is
resolved once by the client and is not a structured protocol field.
To attach a private scheduled command, keep all GPUBK options before the delimiter:
`bk c COUNT DURATION --op-id ID --json -- COMMAND ARG...`. Do not move retry flags
after `--`; those arguments belong exclusively to the workload. Require the destination
to advertise `scheduled_jobs`, `scheduled_job_path_snapshot`, and `private_job_specs`.
Do not assume the caller's local working directory exists on the selected host. Use
destination-valid absolute executable and script paths; the remote non-interactive SSH
session determines the captured working directory and `PATH`.
After any cluster write, inspect the destination `result.warnings`. A committed
reservation with a stopped, unseen, invalid, or wrong-instance worker is not proof that
its scheduled command will launch; report the node-specific remediation to the user.
Never merge identities by username; only administrator-provided `(node_id, uid)`
principal mappings are authoritative. A cluster reservation never spans hosts.
Treat `principal` as reporting metadata only. Keep the original node ID and numeric UID
for ownership decisions, and surface mapping warnings from `bk c check --json`.
Never recommend `user@host` for a shared root-owned catalog. Use a username-free host
or per-user SSH alias so the destination broker sees each caller's own remote UID.
On a client without local GPUs, do not invent a local node or run `cluster init`.
Probe the first remote node and, only after explicit administrator approval, run the
tokenized `add_argv`; the first `cluster add` safely creates a remote-only catalog.
If an operation retry may belong to a disabled node, surface the unresolved routing
error instead of generating a new operation ID or writing to another node. When the
original destination is known, retry the exact intent against `bk @NODE` with the same
operation ID; never send that retry back through automatic cluster placement.

## Administration

- Never run `sudo bk admin cluster delete` without explicit administrator approval. It
  removes only client-side routing, but every user on that client immediately loses the
  federated view; it must not be presented as a way to delete remote reservations or data.
