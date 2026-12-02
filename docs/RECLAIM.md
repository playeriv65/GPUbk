# Reclaim reservations that never started

This laboratory extension uses the monitor's existing GPU snapshots. It does not
launch another driver sampler, signal processes or remove private command specs.

`no_show_grace_seconds` is disabled at zero in existing private/system configs.
The rootless initializer enables 3600 seconds and a 60-second monitor interval. The policy is bound to the ledger;
clients cannot override it to bypass admission or reclaim another UID's booking.

Evidence is stored per reservation and binds its UID, start time, selected GPU
indices and stable device UUIDs. All reserved devices must have complete,
trustworthy process observations. Missing devices, changed identities, unknown
or ambiguous process ownership, an invisible busy device, stale telemetry or a
collector restart gap reset or block the proof.

## Continuous verified absence

A reservation has a planned sampling interval `T`: `monitor_interval_seconds`
(default 60) for a normal reservation, `quiet_sample_interval_seconds`
(default 1800) for a quiet one. Evidence keeps `absent_since`, the time of the
last sample and `absent_samples`, the number of samples in the current window.
A sample extends the window only if all of these hold:

1. every reserved device shows complete process telemetry and no owner process;
2. the gap to the previous sample is at most `T + 1.5 * monitor_interval_seconds`
   (the planned interval plus monitor-loop jitter; `reclaim.py`
   `_maximum_gap_seconds`);
3. the device identities equal those of the previous sample.

Anything else restarts the window at the current sample, or sets the evidence to
"owner process observed", which is permanent for the reservation. Samples may
therefore be sparse, but the window never contains an unobserved stretch longer
than `T` plus jitter.

A reservation is reclaimable only when, judged under the ledger lock, all of
these hold (`reclaim.py` `_retention_reason`):

- it started at least `no_show_grace_seconds` ago;
- no worker claim, launch marker or non-pending job state exists;
- the window spans at least `no_show_grace_seconds` (`last - absent_since`) and
  holds at least two samples (`MIN_ABSENT_SAMPLES`);
- the last sample is at most `2.5 * monitor_interval_seconds` old, so the
  decision is made right after the sample that completes the proof and never on
  an older sample; between two sparse checks evidence is not touched and not
  reclaimable.

With grace 3600 s and a 1800 s quiet interval, samples fall at about 0, 30 and
60 minutes after the start (`absent_samples` = 3), so a quiet no-show is
reclaimed about one hour plus one monitor round after its start. A normal
reservation is reclaimed at the first monitor round after one hour.
A missed sparse check (device unavailable, monitor down for longer than the gap
bound) restarts the window, so the booking is retained for at least another
grace interval. Reclamation never signals a process.

Any observed owner process counts as use even at zero utilization. Once a
reservation has started, the evidence remains marked as started; a later idle
period never becomes a no-show. Worker claims, launch/PID markers and non-pending
job states also block reclamation.

Reclamation requires the booking to have started at least one grace interval ago
and a full grace interval of sampled absence with a fresh last sample. The
service rechecks all conditions inside one locked ledger transaction, so a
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

## Quiet reservations

`--quiet` marks a reservation whose GPUs must not be sampled for timing. The
monitor skips exactly those GPUs for the whole reservation, except for sparse
checks: one at the reservation start, one every `quiet_sample_interval_seconds`,
and one in the last `quiet_final_sample_lead_seconds` before `end_at` (an
interval check inside that last window also counts). The schedule is kept in
memory, so after a monitor restart each active quiet reservation is checked once
at once, like a new one. The checks feed the usage audit, no-show reclaim and the
end-of-reservation evidence. All other GPUs are sampled every
`monitor_interval_seconds`. If a GPU is covered by a quiet reservation and by a
non-quiet one, the GPU is protected and the non-quiet reservation gets no
continuous evidence (its booking is retained).

NVML is queried per device, so a subset can be skipped. The `nvidia-smi`
fallback always queries every device; in a round with a protected GPU the monitor
therefore does not run it, and every GPU is reported unknown for that round (the
monitor prints a warning). Unknown occupancy never proves absence, so no
reclaim evidence is recorded for those GPUs in such rounds.

Collector status marks skipped GPUs `quiet` with their last sample time, and a
deliberate quiet window does not make the collector `degraded`. `bk st` and the
agent context show `quiet`, never idle or busy. Managed launches still check the
GPU once before a job starts; that check belongs to the launch, not the monitor.

The proof is sampled and cooperative. It does not establish that a short manual
CUDA context never existed between samples, and it cannot atomically control an
external process that bypasses the managed launcher. Real process ownership and
handover still need host acceptance testing. Reservation cancellation is not
physical device revocation.
