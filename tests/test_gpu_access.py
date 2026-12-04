import os
import tempfile
import unittest
from datetime import timedelta
from pathlib import Path
from unittest import mock

from bk.config import Config, GpuAccessRoots
from bk import gpu as gpu_module
from bk.gpu import GpuProcessSnapshot, GpuSnapshot
from bk.gpu_access import (
    config_for_uid,
    gpu_allowance,
    launch_device_tokens,
    read_proc_devices,
    require_gpus_allowed,
)
from bk.models import MODE_EXCLUSIVE, MODE_SHARED, Actor, BookingError, BookingRequest
from bk.scheduler import add_booking
from bk.storage import LedgerStore
from bk.timeparse import utc_now

from test_scheduler import ceil_5m

UUIDS = [f"GPU-{index:08d}-0000-4000-8000-00000000abcd" for index in range(6)]
RESTRICTED_UID = 1043
OPEN_UID = 1000

DROPIN = """[Slice]
DevicePolicy=closed
# GPU 2, 3
DeviceAllow=/dev/nvidia2 rw
DeviceAllow=/dev/nvidia3 rw
DeviceAllow=/dev/nvidiactl rw
DeviceAllow=/dev/nvidia-uvm rw
DeviceAllow=char-pts rw
"""


class FakeHost:
    """A temporary systemd unit tree and NVIDIA proc tree."""

    def __init__(self, root: Path, gpus: int = 4, minors=None):
        self.etc = root / "etc"
        self.run = root / "run"
        self.control = root / "control"
        self.proc = root / "proc"
        for path in (self.etc, self.run, self.control, self.proc):
            path.mkdir()
        minors = list(range(gpus)) if minors is None else minors
        # Bus ids ascend with index; directory names are shuffled on purpose.
        for index, minor in enumerate(minors):
            bus = f"0000:{0x10 + index * 0x10:02x}:00.0"
            directory = self.proc / bus
            directory.mkdir()
            (directory / "information").write_text(
                f"Model: \t NVIDIA RTX\nIRQ:   \t 1\nGPU UUID: \t {UUIDS[index]}\n"
                f"Device Minor: \t {minor}\nBus Location: \t {bus}\n",
                encoding="utf-8",
            )

    @property
    def roots(self) -> GpuAccessRoots:
        return GpuAccessRoots(
            unit_dirs=(self.control, self.etc, self.run), nvidia_proc_gpus=self.proc
        )

    def dropin(self, uid, text, name="50-gpu.conf", base=None, unit=None):
        directory = (base or self.etc) / (unit or f"user-{uid}.slice.d")
        directory.mkdir(parents=True, exist_ok=True)
        (directory / name).write_text(text, encoding="utf-8")


class GpuAccessTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.host = FakeHost(self.root)
        self.config = Config(
            data_dir=self.root / "data", gpu_count=4, gpu_access_roots=self.host.roots
        )

    def tearDown(self):
        self.tmp.cleanup()

    def allowed(self, uid=RESTRICTED_UID):
        allowance = gpu_allowance(self.config, uid)
        return None if allowance is None else allowance.allowed

    def test_user_without_dropin_is_unrestricted(self):
        self.host.dropin(RESTRICTED_UID, DROPIN)
        self.assertIsNone(self.allowed(OPEN_UID))
        self.assertIs(config_for_uid(self.config, OPEN_UID), self.config)

    def test_closed_policy_limits_to_allowed_gpus(self):
        self.host.dropin(RESTRICTED_UID, DROPIN)
        self.assertEqual(self.allowed(), (2, 3))
        self.assertEqual(config_for_uid(self.config, RESTRICTED_UID).enabled_gpus, (2, 3))

    def test_strict_policy_is_also_closed(self):
        self.host.dropin(RESTRICTED_UID, DROPIN.replace("closed", "strict"))
        self.assertEqual(self.allowed(), (2, 3))

    def test_auto_policy_is_unrestricted(self):
        self.host.dropin(RESTRICTED_UID, DROPIN.replace("closed", "auto"))
        self.assertIsNone(self.allowed())

    def test_closed_policy_without_nvidia_entries_allows_none(self):
        self.host.dropin(RESTRICTED_UID, "[Slice]\nDevicePolicy=closed\nDeviceAllow=/dev/tty rw\n")
        self.assertEqual(self.allowed(), ())

    def test_empty_device_allow_resets_earlier_entries(self):
        self.host.dropin(RESTRICTED_UID, DROPIN)
        self.host.dropin(
            RESTRICTED_UID, "[Slice]\nDeviceAllow=\nDeviceAllow=/dev/nvidia1 rw\n", name="60-reset.conf"
        )
        self.assertEqual(self.allowed(), (1,))

    def test_char_nvidia_means_all_gpus(self):
        self.host.dropin(RESTRICTED_UID, "[Slice]\nDevicePolicy=closed\nDeviceAllow=char-nvidia-frontend rw\n")
        self.assertEqual(self.allowed(), (0, 1, 2, 3))

    def test_glob_entry_matches_every_minor(self):
        self.host.dropin(RESTRICTED_UID, "[Slice]\nDevicePolicy=closed\nDeviceAllow=/dev/nvidia* rw\n")
        self.assertEqual(self.allowed(), (0, 1, 2, 3))

    def test_read_only_entry_does_not_grant_a_gpu(self):
        self.host.dropin(
            RESTRICTED_UID, "[Slice]\nDevicePolicy=closed\nDeviceAllow=/dev/nvidia1 r\nDeviceAllow=/dev/nvidia2 rw\n"
        )
        self.assertEqual(self.allowed(), (2,))

    def test_other_sections_and_comments_are_ignored(self):
        self.host.dropin(
            RESTRICTED_UID,
            "[Unit]\nDeviceAllow=/dev/nvidia0 rw\n[Slice]\n; DeviceAllow=/dev/nvidia1 rw\n"
            "DevicePolicy=closed\nDeviceAllow=/dev/nvidia3 rw\n",
        )
        self.assertEqual(self.allowed(), (3,))

    def test_files_apply_in_name_order_and_higher_root_wins_same_name(self):
        self.host.dropin(RESTRICTED_UID, DROPIN)
        self.host.dropin(RESTRICTED_UID, DROPIN.replace("nvidia2", "nvidia0"), base=self.host.run)
        self.assertEqual(self.allowed(), (2, 3))  # /etc outranks /run for the same name
        self.host.dropin(RESTRICTED_UID, "[Slice]\nDevicePolicy=closed\nDeviceAllow=/dev/nvidia1 rw\n",
                         name="10-gpu.conf", base=self.host.control)
        self.assertEqual(self.allowed(), (1, 2, 3))

    def test_template_slice_dropin_applies_to_every_user(self):
        self.host.dropin(0, "[Slice]\nDevicePolicy=closed\nDeviceAllow=/dev/nvidia0 rw\n", unit="user-.slice.d")
        self.assertEqual(self.allowed(OPEN_UID), (0,))

    def test_minors_are_mapped_to_indices_by_pci_order(self):
        host = FakeHost(self.root / "second", minors=[7, 5, 3, 1]) if (self.root / "second").mkdir() is None else None
        config = Config(data_dir=self.root / "data", gpu_count=4, gpu_access_roots=host.roots)
        host.dropin(RESTRICTED_UID, "[Slice]\nDevicePolicy=closed\nDeviceAllow=/dev/nvidia5 rw\nDeviceAllow=/dev/nvidia1 rw\n")
        self.assertEqual(gpu_allowance(config, RESTRICTED_UID).allowed, (1, 3))

    def test_missing_proc_falls_back_to_minor_as_index_with_note(self):
        config = Config(
            data_dir=self.root / "data",
            gpu_count=4,
            gpu_access_roots=GpuAccessRoots(unit_dirs=(self.host.etc,), nvidia_proc_gpus=self.root / "none"),
        )
        self.host.dropin(RESTRICTED_UID, DROPIN)
        allowance = gpu_allowance(config, RESTRICTED_UID)
        self.assertEqual(allowance.allowed, (2, 3))
        self.assertIn("minors taken as GPU indices", allowance.note)

    def test_proc_count_mismatch_falls_back_with_note(self):
        config = Config(data_dir=self.root / "data", gpu_count=8, gpu_access_roots=self.host.roots)
        self.host.dropin(RESTRICTED_UID, DROPIN)
        allowance = gpu_allowance(config, RESTRICTED_UID)
        self.assertEqual(allowance.allowed, (2, 3))
        self.assertIn("4 NVIDIA proc entries for 8", allowance.note)

    def test_dropin_changes_are_seen_on_the_next_call(self):
        self.assertIsNone(self.allowed())
        self.host.dropin(RESTRICTED_UID, DROPIN)
        self.assertEqual(self.allowed(), (2, 3))

    def test_require_gpus_allowed_names_the_allowed_gpus(self):
        self.host.dropin(RESTRICTED_UID, DROPIN)
        with self.assertRaisesRegex(BookingError, r"GPU 0 is not allowed .* allow GPU 2,3"):
            require_gpus_allowed(self.config, RESTRICTED_UID, [0], 1)
        with self.assertRaisesRegex(BookingError, r"requested 3 GPU\(s\).*only GPU 2,3"):
            require_gpus_allowed(self.config, RESTRICTED_UID, None, 3)
        require_gpus_allowed(self.config, RESTRICTED_UID, [3], 1)
        require_gpus_allowed(self.config, OPEN_UID, [0], 1)


class BrokerBookingTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        self.host = FakeHost(root)
        self.host.dropin(RESTRICTED_UID, DROPIN)
        self.config = Config(
            data_dir=root / "data", gpu_count=4, max_shared_users=1, gpu_access_roots=self.host.roots
        )
        self.store = LedgerStore(self.config.data_dir)
        self.start = ceil_5m(utc_now() + timedelta(days=1))

    def tearDown(self):
        self.tmp.cleanup()

    def request(self, uid, **overrides):
        values = dict(
            actor=Actor(uid, f"u{uid}"), count=1, duration_seconds=1800, start_at=self.start, mode=MODE_SHARED
        )
        values.update(overrides)
        return BookingRequest(**values)

    def test_automatic_placement_uses_only_allowed_gpus(self):
        other = RESTRICTED_UID + 2
        self.host.dropin(other, DROPIN)
        self.host.dropin(other + 1, DROPIN)
        placed = set()
        for uid in (RESTRICTED_UID, other):
            result = add_booking(self.store, self.config, self.request(uid, mode=MODE_EXCLUSIVE))
            placed.add(result.reservation["gpus"][0])
        self.assertEqual(placed, {2, 3})
        with self.assertRaises(BookingError):  # GPUs 0 and 1 are never candidates
            add_booking(self.store, self.config, self.request(other + 1, mode=MODE_EXCLUSIVE))

    def test_explicit_gpu_outside_the_allowlist_is_rejected(self):
        with self.assertRaisesRegex(BookingError, r"GPU 1 is not allowed for your account; the administrators allow GPU 2,3"):
            add_booking(self.store, self.config, self.request(RESTRICTED_UID, preferred_gpus=[1]))
        result = add_booking(self.store, self.config, self.request(RESTRICTED_UID, preferred_gpus=[3]))
        self.assertEqual(result.reservation["gpus"], [3])

    def test_replay_and_retry_ignore_other_users_bookings_outside_the_allowlist(self):
        from bk.scheduler import find_applied_create

        add_booking(self.store, self.config, self.request(OPEN_UID, preferred_gpus=[0]))
        add_booking(self.store, self.config, self.request(OPEN_UID + 1, preferred_gpus=[1]))
        request = self.request(RESTRICTED_UID, op_id="retry-1", preferred_gpus=[2])
        self.assertIsNone(find_applied_create(self.store.load(), self.config, request))
        created = add_booking(self.store, self.config, request)
        replay = find_applied_create(self.store.load(), self.config, request)
        self.assertEqual(replay.reservation["id"], created.reservation["id"])
        again = add_booking(self.store, self.config, request)
        self.assertFalse(again.created)

    def test_unrestricted_user_is_unaffected(self):
        result = add_booking(self.store, self.config, self.request(OPEN_UID, preferred_gpus=[0]))
        self.assertEqual(result.reservation["gpus"], [0])

    def test_actor_uid_decides_not_the_caller(self):
        # The broker passes the acting user's UID (including `--as`); the policy follows it.
        with self.assertRaises(BookingError):
            add_booking(self.store, self.config, self.request(RESTRICTED_UID, preferred_gpus=[0]))
        add_booking(self.store, self.config, self.request(OPEN_UID, preferred_gpus=[0]))


class LaunchTokenTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.host = FakeHost(Path(self.tmp.name))
        self.config = Config(data_dir=Path(self.tmp.name) / "data", gpu_count=4, gpu_access_roots=self.host.roots)

    def tearDown(self):
        self.tmp.cleanup()

    def test_proc_table_resolves_physical_index_without_nvml(self):
        self.assertEqual(launch_device_tokens(self.config, [3, 1], []), (UUIDS[3], UUIDS[1]))

    def test_proc_wins_over_renumbered_nvml_snapshot(self):
        # In a restricted slice NVML lists the one visible GPU as index 0.
        renumbered = [GpuSnapshot(index=0, name='x', device_uuid=UUIDS[3])]
        self.assertEqual(launch_device_tokens(self.config, [0], renumbered), (UUIDS[0],))

    def test_snapshot_is_used_when_proc_is_unknown(self):
        config = Config(
            data_dir=Path(self.tmp.name) / "data",
            gpu_count=4,
            gpu_access_roots=GpuAccessRoots(unit_dirs=(), nvidia_proc_gpus=Path(self.tmp.name) / "none"),
        )
        devices = [GpuSnapshot(index=1, name='x', device_uuid=UUIDS[1])]
        self.assertEqual(launch_device_tokens(config, [1], devices), (UUIDS[1],))

    def test_bare_index_only_when_no_uuid_is_obtainable(self):
        config = Config(
            data_dir=Path(self.tmp.name) / "data",
            gpu_count=4,
            gpu_access_roots=GpuAccessRoots(unit_dirs=(), nvidia_proc_gpus=Path(self.tmp.name) / "none"),
        )
        self.assertEqual(launch_device_tokens(config, [3], []), ("3",))

    def test_simulation_mode_ignores_proc(self):
        with mock.patch.dict(os.environ, {"BK_GPU_SIM_FILE": "/x"}):
            self.assertEqual(launch_device_tokens(self.config, [3], []), ("3",))

    def test_proc_devices_parse_minor_uuid_and_bus_order(self):
        devices = read_proc_devices(self.host.roots)
        self.assertEqual([item.uuid for item in devices], UUIDS[:4])
        self.assertEqual([item.index for item in devices], [0, 1, 2, 3])


class FakeSampler:
    """An NVML that enumerates only the GPUs the slice may open."""

    def __init__(self, visible):
        self.devices = visible  # list of (uuid, busy)

    def snapshots(self, _count):
        result = []
        for index, (uuid, busy) in enumerate(self.devices):
            processes = (
                (GpuProcessSnapshot(pid=99, uid=5, username="other", gpu_memory_mb=900),)
                if busy
                else ()
            )
            result.append(
                GpuSnapshot(
                    index=index,
                    name="fake",
                    memory_used_mb=900 if busy else 0,
                    memory_total_mb=96000,
                    utilization_percent=100 if busy else 0,
                    processes=processes,
                    source="nvml",
                    device_uuid=uuid,
                )
            )
        return result


class PhysicalSnapshotTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.host = FakeHost(Path(self.tmp.name), gpus=6)
        self.config = Config(
            data_dir=Path(self.tmp.name) / "data", gpu_count=6, gpu_access_roots=self.host.roots
        )

    def tearDown(self):
        self.tmp.cleanup()

    def snapshot(self, visible):
        with mock.patch.object(gpu_module, "_nvml_sampler", return_value=FakeSampler(visible)):
            return gpu_module.snapshot(self.config)

    def test_renumbered_nvml_devices_are_mapped_by_uuid(self):
        # The slice allows GPU 2 and 5; NVML lists them as 0 and 1.
        devices = self.snapshot([(UUIDS[2], True), (UUIDS[5], False)])
        self.assertEqual([item.index for item in devices], list(range(6)))
        self.assertEqual(len(devices[2].processes), 1)
        self.assertEqual(devices[2].device_uuid, UUIDS[2])
        self.assertEqual(devices[5].processes, ())
        self.assertEqual(devices[5].source, "nvml")

    def test_invisible_gpus_are_unknown_not_idle(self):
        from bk.usage import GPU_LIVE_BUSY, GPU_LIVE_IDLE, GPU_LIVE_UNKNOWN, assess_gpu_live_states

        devices = self.snapshot([(UUIDS[2], True), (UUIDS[5], False)])
        states = assess_gpu_live_states(devices, 6)
        self.assertEqual(states[2].status, GPU_LIVE_BUSY)
        self.assertEqual(states[5].status, GPU_LIVE_IDLE)
        for index in (0, 1, 3, 4):
            self.assertEqual(states[index].status, GPU_LIVE_UNKNOWN)

    def test_advice_avoids_the_physically_busy_gpu(self):
        from bk.advisor import build_gpu_advice

        devices = self.snapshot([(UUIDS[2], True), (UUIDS[5], False)])
        advice = build_gpu_advice(self.config, snapshots=devices, history={})
        allowed = [gpu for gpu in advice.order if gpu in (2, 5)]
        self.assertEqual(allowed, [5, 2])
        self.assertEqual(advice.live_states[2].reason, "user=other pid=99")

    def test_unrestricted_enumeration_keeps_physical_order(self):
        devices = self.snapshot([(UUIDS[index], index == 3) for index in range(6)])
        self.assertEqual(len(devices[3].processes), 1)
        self.assertEqual(devices[0].processes, ())

    def test_unknown_uuids_fall_back_to_enumeration_order(self):
        devices = self.snapshot([("GPU-not-in-table", False)] * 2)
        self.assertEqual([item.index for item in devices][:2], [0, 1])

    def test_missing_proc_table_keeps_enumeration_order(self):
        config = Config(
            data_dir=Path(self.tmp.name) / "data",
            gpu_count=2,
            gpu_access_roots=GpuAccessRoots(unit_dirs=(), nvidia_proc_gpus=Path(self.tmp.name) / "none"),
        )
        with mock.patch.object(
            gpu_module, "_nvml_sampler", return_value=FakeSampler([(UUIDS[2], False), (UUIDS[5], False)])
        ):
            devices = gpu_module.snapshot(config)
        self.assertEqual([item.device_uuid for item in devices], [UUIDS[2], UUIDS[5]])


if __name__ == "__main__":
    unittest.main()
