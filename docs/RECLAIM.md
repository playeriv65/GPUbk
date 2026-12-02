# Reclaim idle reservations

This laboratory extension uses the monitor's existing GPU snapshots. It does not
launch another driver sampler, signal processes or remove private command specs.

`no_show_grace_seconds` is disabled at zero in existing private/system configs.
The rootless initializer enables 3600 seconds and a 600-second monitor interval.
The policy is bound to the ledger; clients cannot override it to bypass admission
or reclaim another UID's booking.

`no_show_exempt_uids` lists owners that never run GPU work themselves, such as a
booking bot holding reservations for people it could not map to a UID. Their
reservations are never observed or reclaimed (retention reason `owner-exempt`);
`bk server init --no-show-exempt-uid UID` (repeatable) writes the list.

Evidence is stored per reservation and binds its UID, start time, selected GPU
indices and stable device UUIDs. All reserved devices must have complete,
trustworthy process observations. The first sample starts an absence window.
Consecutive samples extend it only while their gaps stay within 2.5 monitor
intervals (1500 s at the default 600 s; `reclaim.py` `_maximum_gap_seconds`).
Missing devices, changed identities, unknown or ambiguous process ownership, an
invisible busy device, stale telemetry or a collector restart gap reset or block
the proof.

Any observed owner process counts as use even at zero utilization and resets
the absence window; the booking becomes reclaimable again only after a new full
window without the owner's processes, whether or not it was used earlier.
Claimed, running or uncertain managed jobs, and pending jobs with a launch marker,
also hold the booking; a finished job does not.

A reservation is reclaimable only when, judged under the ledger lock, all of
these hold (`reclaim.py` `_retention_reason`):

- it started at least `no_show_grace_seconds` ago;
- no managed job is claimed, running, uncertain or pending with a launch marker;
- the absence window spans at least `no_show_grace_seconds` (`last - absent_since`);
- the last sample is at most 2.5 monitor intervals old (1500 s by default), so the
  decision is made right after the sample that completes the proof and never on
  an older sample.

With grace 3600 s and a 600 s interval the first sample falls within 10 minutes
after the start and the window needs 3600 s of samples, so a booking that is never
used is reclaimed 60 to 70 minutes after its start, and one whose processes stop is
reclaimed 60 to 70 minutes after they stop (plus loop jitter). One missed round keeps the
window; a longer gap restarts it and the booking is retained for at least another
grace interval. Missing, stale or ambiguous evidence always retains the booking.
Reclamation never signals a process.

The monitor samples at one fixed cadence for every reservation, exclusive ones
included: NVML sampling at these intervals was measured to have no effect on GPU
timing, so there is no per-reservation sampling mode.

The service rechecks all conditions inside one locked ledger transaction, so a
worker claim and a reclaim cannot both win. The booking is cancelled with an
audited reason; a never-claimed pending job becomes cancelled too. Repeating the
operation has no further effect.

The rootless server invokes the policy from its monitor. Its owner can also run
one bounded pass over persisted evidence:

```bash
bk reclaim --once --json
```

This command does not query GPUs. Another client UID cannot use the shared
reclaimer. In a private ledger, reclamation is limited to the executing user's
own reservations.

The proof is sampled and cooperative. It does not establish that a short manual
CUDA context never existed between samples, and it cannot atomically control an
external process that bypasses the managed launcher. Real process ownership and
handover still need host acceptance testing. Reservation cancellation is not
physical device revocation.
