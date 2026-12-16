# Operating contract

- This repository is maintained independently by playeriv65; it is derived from lzzmm/GPUbk (see NOTICE). Keep the attribution, the `authors` entry and the unchanged Apache-2.0 LICENSE.
- GPUBK is not published to PyPI, and `gpubk` there is another project. Never install or document it by bare name; use the repository URL from the `Repository` project URL (`src/bk/package_source.py`).
- Read README.md, docs/ROOTLESS.md and docs/ARCHITECTURE.md before changing deployment or admission.
- Use Python 3.12 and uv with the checked-in lock file for development.
- Keep one broker as the authority. Authenticate clients with kernel peer credentials; never accept a supplied UID as identity.
- Perform conflict, GPU-memory and host-budget checks inside the locked ledger transaction.
- Preserve existing reservations, workloads, private specs and user configuration.
- Install only Agent Skills. Do not modify user AGENTS.md, CLAUDE.md, shell files or MCP configuration automatically.
- Keep host policy in configuration, and private identities, traces, credentials and run artifacts outside public Git history.
- A reservation expiry is not proof that a physical GPU is free. Unknown occupancy must not be interpreted as absence.
- Idle reclamation requires a full grace period of trustworthy samples without an owner process; a live owner process or an active managed job holds the booking. Never signal another user's processes.
- Periodic NVML sampling at the default 600 s interval was measured to have no effect on GPU timing; there is no sampling-pause mode. Prompt refresh must not query GPU drivers.
- Validate with synthetic devices and disposable Bash processes before requesting a real GPU acceptance run.
- Use English for comments and new documentation.
- Run Ruff, relevant tests, the full regression suite and package checks before publishing changes.
