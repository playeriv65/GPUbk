import os
import pty
import shutil
import subprocess
import tempfile
import unittest
from importlib import resources
from pathlib import Path


NOTICE = "GPUBK: GPUs on this server are shared by booking with"
AGENT_VARIABLES = ("CLAUDECODE", "CODEX_THREAD_ID")


class NvidiaSmiNoticeTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        self.wrapper_dir = root / "wrapper"
        self.driver_dir = root / "driver"
        self.wrapper_dir.mkdir()
        self.driver_dir.mkdir()
        source = resources.files("bk").joinpath("data", "shell", "nvidia-smi")
        self.wrapper = self.wrapper_dir / "nvidia-smi"
        self.wrapper.write_text(source.read_text(encoding="utf-8"), encoding="utf-8")
        self.wrapper.chmod(0o755)
        driver = self.driver_dir / "nvidia-smi"
        driver.write_text(
            '#!/bin/sh\nprintf "real %s|" "$@"; echo\necho "driver warning" >&2\nexit 7\n',
            encoding="utf-8",
        )
        driver.chmod(0o755)

    def tearDown(self):
        self.tmp.cleanup()

    def _env(self, path, **extra):
        env = {
            key: value
            for key, value in os.environ.items()
            if key not in AGENT_VARIABLES
        }
        env["PATH"] = path
        env.update(extra)
        return env

    def _run(self, *args, path=None, stderr_tty=False, **extra):
        env = self._env(
            path or f"{self.wrapper_dir}:{self.driver_dir}:/usr/bin:/bin", **extra
        )
        if not stderr_tty:
            return subprocess.run(
                ["nvidia-smi", *args], env=env, capture_output=True, text=True
            )
        primary, secondary = pty.openpty()
        try:
            result = subprocess.run(
                ["nvidia-smi", *args],
                env=env,
                stdout=subprocess.PIPE,
                stderr=secondary,
                text=True,
            )
            os.close(secondary)
            secondary = -1
            terminal = b""
            while True:
                try:
                    chunk = os.read(primary, 4096)
                except OSError:
                    break
                if not chunk:
                    break
                terminal += chunk
        finally:
            if secondary >= 0:
                os.close(secondary)
            os.close(primary)
        result.stderr = terminal.decode()
        return result

    def test_captured_stderr_gets_the_notice_and_driver_output_is_untouched(self):
        result = self._run("--query-gpu=index", "a b")

        self.assertEqual(result.returncode, 7)
        self.assertEqual(result.stdout, "real --query-gpu=index|real a b|\n")
        self.assertEqual(result.stderr.count(NOTICE), 1)
        self.assertTrue(result.stderr.rstrip().endswith("driver warning"))

    def test_person_at_a_terminal_sees_only_the_driver_output(self):
        result = self._run(stderr_tty=True)

        self.assertEqual(result.returncode, 7)
        self.assertEqual(result.stdout, "real |\n")
        self.assertNotIn("GPUBK", result.stderr)
        self.assertIn("driver warning", result.stderr)

    def test_agent_with_a_terminal_still_gets_the_notice(self):
        for variable in AGENT_VARIABLES:
            with self.subTest(variable=variable):
                result = self._run(stderr_tty=True, **{variable: "1"})
                self.assertIn(NOTICE, result.stderr)

    def test_wrapper_skips_its_own_directory_even_through_a_symlink(self):
        alias = Path(self.tmp.name) / "alias"
        alias.symlink_to(self.wrapper_dir)

        result = self._run(
            path=f"{alias}:{self.wrapper_dir}:{self.driver_dir}:/usr/bin:/bin"
        )

        self.assertEqual(result.returncode, 7)
        self.assertEqual(result.stderr.count(NOTICE), 1)

    def test_missing_driver_fails_with_status_127(self):
        shutil.rmtree(self.driver_dir)
        tools = Path(self.tmp.name) / "tools"
        tools.mkdir()
        (tools / "dirname").symlink_to(shutil.which("dirname"))

        result = self._run(path=f"{self.wrapper_dir}:{tools}")

        self.assertEqual(result.returncode, 127)
        self.assertIn("no driver nvidia-smi", result.stderr)


if __name__ == "__main__":
    unittest.main()
