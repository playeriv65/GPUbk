# Releasing GPUBK

GPUBK is not published to PyPI or any other package index; the `gpubk` project on PyPI
belongs to someone else. A release is a version, a changelog entry, a Git tag on `main`
and a wheel installed from that tag with `bk update`.

1. Set the version in `src/bk/__init__.py`. Package metadata reads it from
   `bk.__version__`.
2. In `CHANGELOG.md`, rename `Unreleased` to `VERSION - YYYY-MM-DD` and keep the entries
   short. Say which fixes came from upstream releases.
3. Run the checks with the locked environment:

   ```bash
   make check
   make test
   ```

   When scheduling, monitor or storage code changed, also run `bk doctor --probe --strict`
   as the configured `monitor_uid` on a real multi-GPU host with an isolated `BK_DATA_DIR`.
   Every GPU must report `capabilities.stable_device_identifier=true`; after one bounded
   `bk monitor --once` sample, `collector.stable_device_identifier_gap=[]` and
   `collector.process_identity_gap=[]`. Start no workloads or services for this check.

4. Build the wheel into a scratch directory and install it into a fresh environment:

   ```bash
   uv build --wheel --out-dir /tmp/gpubk-wheel
   python3 -m venv /tmp/gpubk-smoke
   /tmp/gpubk-smoke/bin/python -m pip install --no-deps /tmp/gpubk-wheel/gpubk-*.whl
   BK_DATA_DIR=/tmp/gpubk-smoke-data BK_GPU_COUNT=2 /tmp/gpubk-smoke/bin/bk --version
   ```

   Also confirm `unzip -l` lists `LICENSE` and `NOTICE` under `*.dist-info/licenses/`.
   Delete both temporary directories afterwards.

5. For a release that touches the broker, ledger or monitor, run the SSH acceptance on a
   GPU host. It fetches the exact committed checkout from GitHub, tests it in a private
   directory, inspects the deployed services and downloads a checksum-verified report:

   ```bash
   python3 tools/remote_acceptance.py USER@GPU-HOST \
     --remote-python /opt/gpubk/bin/python \
     --system-bk /usr/local/bin/bk \
     --sudo
   ```

   For cluster changes, also test the wheel on two SSH hosts with simulated GPUs:

   ```bash
   python3 tools/cluster_acceptance.py USER@GPU-HOST-A USER@GPU-HOST-B \
     --wheel /tmp/gpubk-wheel/gpubk-VERSION-py3-none-any.whl
   ```

6. Commit the version and changelog, push, wait for `CI`, and merge to `main`. Tag that
   exact commit:

   ```bash
   VERSION=$(PYTHONPATH=src python -c 'from bk import __version__; print(__version__)')
   git tag -a "v$VERSION" -m "GPUBK $VERSION"
   git push origin "v$VERSION"
   ```

7. Install the tag on each server and verify:

   ```bash
   bk update --ref "v$VERSION"            # preview, shows the exact source
   sudo bk update --apply --ref "v$VERSION"
   ```

   See [UPGRADING.md](UPGRADING.md) for the manual steps, rollback and release-specific
   notes.

`LICENSE` stays the unmodified Apache-2.0 text, `NOTICE` keeps the credit to the original
project, and `authors` in `pyproject.toml` keeps the original author.
