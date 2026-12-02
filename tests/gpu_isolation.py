"""Keep tests independent of the GPUs of the machine that runs them."""

import unittest
from unittest import mock


def isolate_from_live_gpus(test: unittest.TestCase) -> None:
    """Make bk.gpu report unknown devices, as on a host without NVML or nvidia-smi.

    Placement ranks GPUs by live memory and utilization, so real telemetry from
    a shared host changes which GPU is selected and in what order.
    """
    patches = (
        mock.patch("bk.gpu._nvml_sampler", return_value=None),
        mock.patch("bk.gpu._nvidia_smi_snapshot", side_effect=RuntimeError("live GPU access disabled")),
    )
    for patcher in patches:
        patcher.start()
        test.addCleanup(patcher.stop)
