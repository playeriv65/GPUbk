import subprocess
import tempfile
import tomllib
import unittest
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
from unittest import mock

from bk import package_source
from bk.cli import _update_command
from bk.models import BookingError

ROOT = Path(__file__).resolve().parents[1]
REPOSITORY = "https://example.invalid/org/GPUbk"


class FakeMetadata:
    def __init__(self, urls):
        self.urls = urls

    def get_all(self, name):
        return self.urls if name == "Project-URL" else None


class PackageSourceTests(unittest.TestCase):
    def test_repository_url_matches_pyproject(self):
        pyproject = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
        self.assertEqual(package_source.repository_url(), pyproject["project"]["urls"]["Repository"])

    def test_repository_url_is_read_from_metadata(self):
        urls = ["Homepage, https://example.invalid/home", f"Repository, {REPOSITORY}/"]
        with mock.patch.object(package_source.metadata, "metadata", return_value=FakeMetadata(urls)):
            self.assertEqual(package_source.repository_url(), REPOSITORY)
            self.assertEqual(
                package_source.git_requirement("gpu", "v1"), f"gpubk[gpu] @ git+{REPOSITORY}@v1"
            )

    def test_missing_metadata_or_url_fails_clearly(self):
        with mock.patch.object(
            package_source.metadata, "metadata", side_effect=package_source.metadata.PackageNotFoundError
        ):
            with self.assertRaisesRegex(BookingError, "metadata for gpubk is missing"):
                package_source.repository_url()
        with mock.patch.object(
            package_source.metadata, "metadata", return_value=FakeMetadata(["Homepage, https://x.invalid"])
        ):
            with self.assertRaisesRegex(BookingError, "no Repository project URL"):
                package_source.repository_url()

    def test_install_hint_never_uses_a_bare_name(self):
        with mock.patch.object(package_source, "repository_url", return_value=REPOSITORY):
            self.assertEqual(package_source.install_hint("mcp"), f"pip install 'gpubk[mcp] @ git+{REPOSITORY}@main'")
        with mock.patch.object(package_source, "repository_url", side_effect=BookingError("missing")):
            self.assertNotIn("pip install", package_source.install_hint("mcp"))

    def test_extras_none_has_no_brackets(self):
        with mock.patch.object(package_source, "repository_url", return_value=REPOSITORY):
            self.assertEqual(package_source.git_requirement("none"), f"gpubk @ git+{REPOSITORY}@main")


class UpdateCommandTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.managed_python = Path(self.tmp.name) / "opt" / "bin" / "python"
        self.managed_python.parent.mkdir(parents=True)
        self.managed_python.write_text("", encoding="utf-8")
        self.commands = []
        self.fail_on = None
        for patch in (
            mock.patch("bk.cli.MANAGED_PYTHON", self.managed_python),
            mock.patch.object(package_source, "repository_url", return_value=REPOSITORY),
            mock.patch("bk.cli.shutil.which", return_value="/usr/bin/git"),
            mock.patch("bk.cli.subprocess.run", side_effect=self.fake_run),
            mock.patch("bk.cli._verify_updated_deployment"),
            mock.patch("bk.cli.os.geteuid", return_value=0),
        ):
            patch.start()
            self.addCleanup(patch.stop)

    def fake_run(self, command, **kwargs):
        command = [str(part) for part in command]
        self.commands.append(command)
        if command[1:4] == ["-m", "pip", "wheel"]:
            directory = Path(command[command.index("--wheel-dir") + 1])
            (directory / "gpubk-9.9.9-py3-none-any.whl").write_text("", encoding="utf-8")
        if self.fail_on and self.fail_on(command):
            raise subprocess.CalledProcessError(1, command)
        return subprocess.CompletedProcess(command, 0)

    def run_update(self, argv):
        output, errors = StringIO(), StringIO()
        with redirect_stdout(output), redirect_stderr(errors):
            result = _update_command(argv)
        return result, output.getvalue()

    def test_preview_shows_the_exact_repository_source(self):
        result, text = self.run_update([])
        self.assertEqual(result, 0)
        self.assertIn(f"gpubk[gpu] @ git+{REPOSITORY}@main", text)
        self.assertIn("sudo bk update --apply --extras gpu", text)
        self.assertEqual(self.commands, [])

    def test_preview_carries_ref_into_the_administrator_command(self):
        _, text = self.run_update(["--ref", "v1.2.3", "--extras", "all"])
        self.assertIn(f"gpubk[all] @ git+{REPOSITORY}@v1.2.3", text)
        self.assertIn("sudo bk update --apply --extras all --ref v1.2.3", text)

    def test_apply_builds_first_then_replaces_the_package_by_direct_reference(self):
        result, _ = self.run_update(["--apply", "--yes"])
        self.assertEqual(result, 0)
        build, stop, force, extras, reconcile = 0, 1, 2, 3, 4
        self.assertEqual(self.commands[build][1:4], ["-m", "pip", "wheel"])
        self.assertIn(f"git+{REPOSITORY}@main", self.commands[build])
        self.assertIn("--no-deps", self.commands[build])
        self.assertEqual(self.commands[stop][:2], ["systemctl", "stop"])
        self.assertEqual(self.commands[force][1:4], ["-m", "pip", "install"])
        self.assertIn("--force-reinstall", self.commands[force])
        self.assertIn("--no-deps", self.commands[force])
        self.assertTrue(self.commands[force][-1].endswith("gpubk-9.9.9-py3-none-any.whl"))
        self.assertEqual(self.commands[extras][-1].split(" @ ")[0], "gpubk[gpu]")
        self.assertTrue(self.commands[extras][-1].split(" @ ")[1].startswith("file://"))
        self.assertNotIn("--force-reinstall", self.commands[extras])
        self.assertEqual(self.commands[reconcile][1:5], ["-m", "bk", "admin", "install"])
        self.assertEqual(len(self.commands), 5)

    def test_pip_command_never_contains_a_bare_gpubk_requirement(self):
        for argv in (["--apply", "--yes"], ["--apply", "--yes", "--extras", "none"],
                     ["--apply", "--yes", "--extras", "all", "--ref", "abc123"]):
            with self.subTest(argv=argv):
                self.commands.clear()
                self.run_update(argv)
                for command in self.commands:
                    if command[1:3] != ["-m", "pip"]:
                        continue
                    for arg in command[3:]:
                        self.assertNotRegex(arg, r"^gpubk(\[[a-z,]+\])?([<>=!~].*)?$")
                        if arg.startswith("gpubk"):
                            self.assertRegex(arg, r"^gpubk(\[[a-z,]+\])? @ (git\+https://|file:///)")

    def test_extras_none_skips_the_dependency_step(self):
        self.run_update(["--apply", "--yes", "--extras", "none"])
        installs = [c for c in self.commands if c[1:4] == ["-m", "pip", "install"]]
        self.assertEqual(len(installs), 1)
        self.assertIn("--force-reinstall", installs[0])

    def test_local_wheel_skips_the_build_and_the_repository(self):
        wheel = Path(self.tmp.name) / "gpubk-1.0.0-py3-none-any.whl"
        wheel.write_text("", encoding="utf-8")
        with mock.patch("bk.cli.shutil.which", return_value=None):
            _, preview = self.run_update(["--from", str(wheel)])
            self.run_update(["--apply", "--yes", "--from", str(wheel)])
        self.assertIn(wheel.resolve().as_uri(), preview)
        self.assertFalse(any(command[1:4] == ["-m", "pip", "wheel"] for command in self.commands))
        force = next(c for c in self.commands if "--force-reinstall" in c)
        self.assertEqual(force[-1], str(wheel.resolve()))

    def test_bad_arguments_and_environment_fail_before_any_command(self):
        with self.assertRaisesRegex(BookingError, "existing gpubk-.*whl"):
            self.run_update(["--from", str(Path(self.tmp.name) / "missing.whl")])
        with mock.patch("bk.cli.shutil.which", return_value=None):
            with self.assertRaisesRegex(BookingError, "git is required"):
                self.run_update([])
        with mock.patch.object(package_source, "repository_url", side_effect=BookingError("no URL")):
            with self.assertRaisesRegex(BookingError, "no URL"):
                self.run_update([])
        with self.assertRaises(SystemExit), redirect_stderr(StringIO()):
            self.run_update(["--from", "x.whl", "--ref", "v1"])
        self.assertEqual(self.commands, [])

    def test_build_failure_leaves_services_running(self):
        self.fail_on = lambda command: command[1:4] == ["-m", "pip", "wheel"]
        with self.assertRaisesRegex(BookingError, "nothing was changed"):
            self.run_update(["--apply", "--yes"])
        self.assertFalse(any(command[0] == "systemctl" for command in self.commands))

    def test_install_failure_restarts_the_services(self):
        self.fail_on = lambda command: "--force-reinstall" in command
        with self.assertRaisesRegex(BookingError, "upgrade failed"):
            self.run_update(["--apply", "--yes"])
        self.assertEqual(self.commands[-1][:2], ["systemctl", "start"])

    def test_confirmation_shows_the_source_and_can_cancel(self):
        output = StringIO()
        with redirect_stdout(output), mock.patch("builtins.input", return_value="n"):
            result = _update_command(["--apply"])
        self.assertEqual(result, 0)
        self.assertIn(f"Install source: gpubk[gpu] @ git+{REPOSITORY}@main", output.getvalue())
        self.assertEqual(self.commands, [])


if __name__ == "__main__":
    unittest.main()
