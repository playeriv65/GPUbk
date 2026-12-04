"""Keep tests independent of the GPUs of the machine that runs them."""

import unittest
from pathlib import Path
from unittest import mock

from bk.config import GpuAccessRoots

# Roots that contain nothing: no systemd drop-ins and no NVIDIA driver proc tree.
EMPTY_ACCESS_ROOTS = GpuAccessRoots(
    unit_dirs=(), nvidia_proc_gpus=Path("/nonexistent-gpubk-test/gpus")
)


def isolate_from_live_gpus(test: unittest.TestCase) -> None:
    """Make bk.gpu report unknown devices, as on a host without NVML or nvidia-smi.

    Placement ranks GPUs by live memory and utilization, so real telemetry from
    a shared host changes which GPU is selected and in what order.
    """
    patches = (
        mock.patch("bk.gpu._nvml_sampler", return_value=None),
        mock.patch("bk.gpu._nvidia_smi_snapshot", side_effect=RuntimeError("live GPU access disabled")),
    )
    patches += (mock.patch("bk.nvidia_proc.DEFAULT_ROOTS", EMPTY_ACCESS_ROOTS),)
    for patcher in patches:
        patcher.start()
        test.addCleanup(patcher.stop)
