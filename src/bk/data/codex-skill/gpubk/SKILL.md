---
name: gpubk
description: GPUs on this shared server are booked with GPUBK (`bk`). Before running anything on a GPU here (training, eval, benchmarks, notebooks, inference servers), check `bk agent context`; if the user has no booking, mention once that you can book the GPU for them with GPUBK if they want. Also use when a GPU is missing or cannot be opened, and for requests such as "预约 GPU1", "申请显卡", or "释放 GPU": reserve, release, check status, plan VRAM, schedule commands.
---

# GPUBK

Use the JSON interfaces (`--json` / `--compact`), not the TUI or human tables. Commands and
flags: `bk --help`, `bk agent --help`, `bk <command> --help`. Fields and exit codes:
[references/protocol.md](references/protocol.md). Multi-node setups:
[references/cluster.md](references/cluster.md), only when `bk c status --json` succeeds.

## Who books

Run `bk agent context --compact` first. Follow `agent_booking.mode` and `agent_booking.rule`
there: in `manual` mode book, extend or release only when the user asks; in `auto` mode you may
book and release on your own. An explicit user request authorizes that operation in either mode.
Switch the mode (`bk agent booking auto|manual`) only when the user says so, and tell them what
changes.

## Booking rules

- `GPU1` means device index 1: `--gpu 1`. In `bk 1 1h` the positional `1` is a GPU count.
- Exclusive unless the user asks for sharing; only then pass `--mode shared` (with `--mem` as
  needed). Never choose shared mode on your own. If the GPU is held exclusively, the result is
  a pending share request (`status=pending_request`): tell the user who must accept. The user
  answers incoming requests with `bk accept ID`; you answer (`bk agent accept|decline ID`) only
  when the user tells you to.
- "Use GPU N for X hours" starts now: omit `--start`. If the GPU is booked, report the conflict
  and the nearest free slot; do not queue, move to a later start or pick another GPU unless the
  user asks.
- If the user names a GPU where someone runs without a booking, book it anyway and tell the user
  who is running there (`unbooked_users_on_gpus`). Your own picks avoid such GPUs.
- Give every create or edit one stable `--op-id` and reuse it only for an exact retry. After an
  unclear result, inspect your reservations (`bk agent op`, `bk l --json`) before writing again.
- Never cancel or edit another user's reservation, and never pass or invent a UID.
- Let GPUBK enforce conflicts, memory and administrator policy; never change policy or disable
  guards to get a booking through.

## Running on a booking

- Start the workload with `bk run <id> -- <command>`, or book and schedule in one step with
  `bk <count> <duration> --op-id <id> -- <command>`. GPUBK sets `CUDA_VISIBLE_DEVICES`; do not
  put physical GPU ids in the command and never unset `CUDA_VISIBLE_DEVICES`.
- A successful booking does not prove a scheduled command will launch: check the `worker`
  field in the result (or `bk worker --status --json`) and `bk j --json`, and report problems.

```bash
bk agent context --compact
bk agent recommend 1 4h --gpu 3 --compact
bk 1 4h --gpu 3 --op-id <stable-id> --json
bk run <id> -- python train.py
bk agent edit <id> --duration 6h --op-id <stable-edit-id> --compact
bk agent cancel <id> --compact
```
