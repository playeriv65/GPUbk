# Modified by playeriv65; see NOTICE.
import hashlib
import re
import runpy
import subprocess
import sys
import unittest
from pathlib import Path

from bk import __version__
from bk.systemd import system_unit_text


ROOT = Path(__file__).resolve().parents[1]
ACTION_REF = re.compile(r"^\s*-\s+uses:\s+([^\s@]+)@([^\s#]+)")
COMMIT_SHA = re.compile(r"[0-9a-f]{40}")
APACHE_2_NORMALIZED_SHA256 = "c71d239df91726fc519c6eb72d318ec65820627232b2f796219e87dcf35d0ab4"


def public_docs(language: str) -> str:
    if language == "en":
        paths = (ROOT / "README.md", ROOT / "docs" / "GUIDE.md")
    else:
        paths = (ROOT / "README.zh-CN.md", ROOT / "docs" / "GUIDE.zh-CN.md")
    return "\n".join(path.read_text(encoding="utf-8") for path in paths)


class ReleaseConfigurationTests(unittest.TestCase):
    def test_user_facing_brand_uses_consistent_capitalization(self):
        legacy = "GPU" + "bk"
        files = [
            ROOT / "README.md",
            ROOT / "README.zh-CN.md",
            ROOT / "CHANGELOG.md",
            ROOT / "docs" / "RELEASING.md",
            ROOT / "SECURITY.md",
            ROOT / "docs" / "TELEMETRY.md",
            ROOT / "docs" / "UPGRADING.md",
            ROOT / "setup.py",
        ]
        files.extend((ROOT / "src").rglob("*.py"))
        files.extend((ROOT / "src").rglob("*.md"))
        files.extend((ROOT / "src").rglob("*.service"))
        files.extend((ROOT / ".github").rglob("*.yml"))

        offenders = [
            str(path.relative_to(ROOT))
            for path in files
            if legacy
            in re.sub(
                r"github\.com/([^/\s]+)/GPUbk",
                r"github.com/\1/GPUBK",
                path.read_text(encoding="utf-8"),
            )
        ]
        self.assertEqual(offenders, [])

    def test_source_build_guard_rejects_an_ignored_build_isolation(self):
        setup_namespace = runpy.run_path(str(ROOT / "setup.py"))
        require_setuptools = setup_namespace["_require_setuptools"]

        require_setuptools("77.0.0")
        require_setuptools("83.0.0")
        with self.assertRaisesRegex(RuntimeError, "Upgrade pip.*built GPUBK wheel"):
            require_setuptools("59.6.0")
        with self.assertRaisesRegex(RuntimeError, "cannot verify"):
            require_setuptools("unknown")

    def test_public_distribution_is_gpubk_and_cli_stays_bk(self):
        pyproject = (ROOT / "pyproject.toml").read_text(encoding="utf-8")

        self.assertRegex(pyproject, r'(?m)^name = "gpubk"$')
        self.assertRegex(pyproject, r'(?m)^bk = "bk\.entrypoint:main"$')

        public_files = [
            ROOT / "README.md",
            ROOT / "README.zh-CN.md",
            ROOT / "docs" / "RELEASING.md",
            ROOT / "src" / "bk" / "mcp_server.py",
            ROOT / ".github" / "workflows" / "ci.yml",
        ]
        old_distribution = "bk-" + "gpu-booker"
        old_skill = "bk-" + "gpu-scheduler"
        for path in public_files:
            text = path.read_text(encoding="utf-8")
            self.assertNotIn(old_distribution, text, str(path.relative_to(ROOT)))
            self.assertNotIn(old_skill, text, str(path.relative_to(ROOT)))

    def test_source_distribution_keeps_release_tests_self_contained(self):
        manifest = (ROOT / "MANIFEST.in").read_text(encoding="utf-8")

        self.assertIn("recursive-include tests test_*.py", manifest)
        self.assertIn("recursive-include tools *.py", manifest)
        self.assertIn("recursive-include .github/workflows *.yml", manifest)

    def test_remote_gpu_acceptance_runner_is_packaged_and_documented(self):
        english = public_docs("en")
        chinese = public_docs("zh")
        releasing = (ROOT / "docs" / "RELEASING.md").read_text(encoding="utf-8")
        command = "python3 tools/remote_acceptance.py USER@GPU-HOST"

        self.assertTrue((ROOT / "tools" / "remote_acceptance.py").is_file())
        self.assertTrue((ROOT / "tools" / "acceptance_remote.py").is_file())
        self.assertIn(command, english)
        self.assertIn(command, chinese)
        self.assertIn("tools/remote_acceptance.py", releasing)

    def test_cluster_acceptance_and_design_are_packaged_and_documented(self):
        english = public_docs("en")
        chinese = public_docs("zh")
        releasing = (ROOT / "docs" / "RELEASING.md").read_text(encoding="utf-8")
        manifest = (ROOT / "MANIFEST.in").read_text(encoding="utf-8")
        command = "python3 tools/cluster_acceptance.py user@gpu-a user@gpu-b"

        self.assertTrue((ROOT / "tools" / "cluster_acceptance.py").is_file())
        self.assertTrue((ROOT / "docs" / "CLUSTER.md").is_file())
        self.assertTrue((ROOT / "src" / "bk" / "admin_cluster.py").is_file())
        self.assertTrue((ROOT / "src" / "bk" / "admin_command.py").is_file())
        self.assertIn(command, english)
        self.assertIn(command, chinese)
        self.assertIn("tools/cluster_acceptance.py", releasing)
        self.assertIn("recursive-include docs *.md", manifest)
        workflow = (ROOT / ".github/workflows/ci.yml").read_text(encoding="utf-8")
        self.assertIn('"bk/admin_cluster.py"', workflow)
        self.assertIn('"bk/admin_command.py"', workflow)

    def test_version_entrypoint_does_not_import_the_full_cli(self):
        code = (
            "import sys\n"
            "from bk.entrypoint import main\n"
            "result = main(['--version'])\n"
            "raise SystemExit(0 if result == 0 and 'bk.cli' not in sys.modules else 1)\n"
        )
        result = subprocess.run(
            [sys.executable, "-c", code],
            cwd=ROOT,
            text=True,
            capture_output=True,
            check=False,
        )

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout, f"bk {__version__}\n")

    def test_default_readme_is_english_with_a_packaged_chinese_guide(self):
        english = (ROOT / "README.md").read_text(encoding="utf-8")
        chinese = (ROOT / "README.zh-CN.md").read_text(encoding="utf-8")
        pyproject = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
        manifest = (ROOT / "MANIFEST.in").read_text(encoding="utf-8")

        self.assertIn('readme = "README.md"', pyproject)
        self.assertIn(
            "**English** | [简体中文](https://github.com/playeriv65/GPUbk/blob/main/README.zh-CN.md)",
            english,
        )
        self.assertIn("[English](README.md) | **简体中文**", chinese)
        self.assertIn("include README.zh-CN.md", manifest)
        self.assertIn("## Install", english)
        self.assertIn("## 安装", chinese)
        self.assertNotIn("The detailed guide below is currently in Chinese.", english)

    def test_shared_server_setup_uses_service_owned_broker_storage(self):
        english = public_docs("en")
        chinese = public_docs("zh")
        security = (ROOT / "SECURITY.md").read_text(encoding="utf-8")

        for text in (english, chinese):
            self.assertIn("sudo bk admin init", text)
            self.assertIn("--access group --group gpuusers", text)
            self.assertIn("--service-user", text)
            self.assertIn("/opt/gpubk", text)
            self.assertIn("bk admin transfer NEWUSER --dry-run", text)
            self.assertIn("bk admin transfer --recover --yes", text)
            self.assertIn("bk admin services install --yes", text)
            self.assertIn("gpubk-broker.service", text)
            self.assertIn("gpubk-monitor.service", text)
            self.assertIn("bk admin uninstall --dry-run --purge-data", text)
            self.assertIn("0644", text)
            self.assertIn("0755", text)
            self.assertNotIn("0777", text)
        self.assertIn("account owns the ledger", security)
        self.assertIn("SO_PEERCRED", security)
        self.assertIn("bk admin transfer", security)
        self.assertIn("bk admin services", security)
        self.assertNotIn("defaults to open cooperative access", security)

    def test_telemetry_contract_is_packaged_and_linked(self):
        telemetry = (ROOT / "docs" / "TELEMETRY.md").read_text(encoding="utf-8")
        manifest = (ROOT / "MANIFEST.in").read_text(encoding="utf-8")
        readme = (ROOT / "README.md").read_text(encoding="utf-8")

        self.assertIn("recursive-include docs *.md", manifest)
        self.assertIn("gpubk.usage.v1", telemetry)
        self.assertIn("TelemetrySink", telemetry)
        self.assertIn("TELEMETRY.md", readme)

    def test_release_docs_require_stable_scheduled_job_device_binding(self):
        readme = public_docs("en")
        security = (ROOT / "SECURITY.md").read_text(encoding="utf-8")
        releasing = (ROOT / "docs" / "RELEASING.md").read_text(encoding="utf-8")
        telemetry = (ROOT / "docs" / "TELEMETRY.md").read_text(encoding="utf-8")
        protocol = (
            ROOT / "src" / "bk" / "data" / "codex-skill" / "gpubk"
            / "references" / "protocol.md"
        ).read_text(encoding="utf-8")

        self.assertIn("NVML indices equal CUDA ordinals", readme)
        self.assertIn("stable UUIDs", security)
        self.assertIn("capabilities.stable_device_identifier=true", releasing)
        self.assertIn("collector.stable_device_identifier_gap=[]", releasing)
        self.assertIn("legacy v1 heartbeat", telemetry)
        self.assertIn("capabilities.stable_device_identifier", protocol)

    def test_upgrade_guide_is_packaged_and_linked(self):
        guide = (ROOT / "docs" / "UPGRADING.md").read_text(encoding="utf-8")
        manifest = (ROOT / "MANIFEST.in").read_text(encoding="utf-8")
        english = (ROOT / "README.md").read_text(encoding="utf-8")
        chinese = (ROOT / "README.zh-CN.md").read_text(encoding="utf-8")

        self.assertIn("recursive-include docs *.md", manifest)
        self.assertIn("UPGRADING.md", english)
        self.assertIn("UPGRADING.md", chinese)
        self.assertIn("0.1.x to 0.2.x", guide)
        self.assertIn("weighted `--share` capacity", guide)
        self.assertIn("monitor_uid", guide)
        self.assertIn('pip install --upgrade "gpubk[gpu] @ file://', guide)
        self.assertIn("--force-reinstall", guide)
        self.assertIn("sudo bk update --apply", guide)
        self.assertIn("bk admin transfer NEWUSER --dry-run", guide)
        self.assertIn("bk admin install --yes", guide)
        self.assertIn("preserves every scheduling and GPU policy field", guide)
        self.assertIn("Do not run a 0.1 worker", guide)

    def test_bundled_monitor_unit_defers_timing_to_trusted_config(self):
        unit = (ROOT / "src" / "bk" / "data" / "systemd" / "bk-monitor.service").read_text(
            encoding="utf-8"
        )

        self.assertIn("ExecStart=@PYTHON_EXECUTABLE@ -m bk monitor\n", unit)
        self.assertNotIn("--interval", unit)
        self.assertNotIn("--rollup", unit)
        self.assertIn("RestartPreventExitStatus=75 77 78", unit)
        self.assertIn("StartLimitIntervalSec=0", unit)
        self.assertNotIn("StartLimitBurst", unit)
        self.assertIn("RestartSec=10", unit)
        self.assertNotIn("OOMScoreAdjust", unit)

    def test_bundled_worker_unit_has_bounded_failure_recovery(self):
        unit = (ROOT / "src" / "bk" / "data" / "systemd" / "bk-worker.service").read_text(
            encoding="utf-8"
        )

        self.assertIn("RestartPreventExitStatus=75 78", unit)
        self.assertIn("TimeoutStopSec=75", unit)
        self.assertIn("StartLimitIntervalSec=0", unit)
        self.assertNotIn("StartLimitBurst", unit)
        self.assertIn("RestartSec=10", unit)
        self.assertNotIn("OOMScoreAdjust", unit)

    def test_bundled_system_units_are_non_root_and_boot_persistent(self):
        directory = ROOT / "src" / "bk" / "data" / "systemd" / "system"
        broker = (directory / "gpubk-broker.service").read_text(encoding="utf-8")
        monitor = (directory / "gpubk-monitor.service").read_text(encoding="utf-8")

        for unit in (broker, monitor):
            self.assertIn("User=@SERVICE_UID@", unit)
            self.assertIn("Group=@SERVICE_GID@", unit)
            self.assertIn("ProtectSystem=strict", unit)
            self.assertIn("NoNewPrivileges=true", unit)
            self.assertIn("WantedBy=multi-user.target", unit)
            self.assertNotIn("User=root", unit)
            self.assertIn("StartLimitIntervalSec=0", unit)
            self.assertNotIn("StartLimitBurst", unit)
            self.assertIn("RestartSec=10", unit)
            self.assertIn("OOMScoreAdjust=-900", unit)
        rendered_broker = system_unit_text(
            "broker",
            python_executable="/opt/gpubk/bin/python",
            config_file=Path("/var/lib/gpubk/config.json"),
            service_uid=1000,
            service_gid=1000,
            data_dir=Path("/var/lib/gpubk"),
            socket_directory=Path("/run/gpubk"),
        )
        self.assertIn("RuntimeDirectoryPreserve=yes", rendered_broker)
        self.assertIn("Wants=gpubk-broker.service", monitor)
        self.assertNotIn("ProtectClock=", monitor)
        self.assertNotIn("DevicePolicy=", monitor)
        self.assertNotIn("DeviceAllow=", monitor)
        self.assertIn("ProtectClock=true", broker)
        self.assertIn("ReadWritePaths=@DATA_DIRECTORY@\n", monitor)
        self.assertNotIn("@SOCKET_DIRECTORY@", monitor)

    def test_prerelease_targets_a_documented_final_version(self):
        init = (ROOT / "src" / "bk" / "__init__.py").read_text(encoding="utf-8")
        changelog = (ROOT / "CHANGELOG.md").read_text(encoding="utf-8")
        match = re.search(r'^__version__ = "([^"]+)"$', init, re.MULTILINE)

        self.assertIsNotNone(match)
        candidate = re.fullmatch(r"(\d+\.\d+\.\d+)rc[1-9]\d*", match.group(1))
        if candidate:
            self.assertIn(f"## {candidate.group(1)} - Unreleased", changelog)

    def test_external_github_actions_are_pinned_to_commit_shas(self):
        workflows = ROOT / ".github" / "workflows"
        if not workflows.is_dir():
            self.skipTest("GitHub workflows are not included in this source distribution")

        unpinned = []
        for path in sorted(workflows.glob("*.yml")):
            for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
                match = ACTION_REF.match(line)
                if match and not match.group(1).startswith("./") and not COMMIT_SHA.fullmatch(match.group(2)):
                    unpinned.append(f"{path.relative_to(ROOT)}:{number}: {match.group(0).strip()}")

        self.assertEqual(unpinned, [], "mutable GitHub Action refs:\n" + "\n".join(unpinned))

    def test_quality_coverage_uses_one_normalized_source_tree(self):
        workflow = (ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
        pyproject = (ROOT / "pyproject.toml").read_text(encoding="utf-8")

        self.assertIn("python -m pip install -e '.[mcp]'", workflow)
        for tool in ("bandit", "coverage", "ruff", "pip-audit"):
            self.assertIn(tool, workflow)
        self.assertIn("python -m pip install --upgrade 'pip>=26.1.2'", workflow)
        self.assertRegex(
            pyproject,
            r'(?s)\[tool\.coverage\.paths\]\s+source = \[\s+"src/bk",\s+"\*/site-packages/bk",\s+\]',
        )

    def test_ci_runs_security_and_package_structure_checks(self):
        workflow = (ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")

        self.assertIn("bandit -q -r src/bk tools --severity-level medium", workflow)
        self.assertIn("ruff check src tests benchmarks tools", workflow)
        self.assertIn("AdminRootLifecycleTests", workflow)
        self.assertIn("validate-pyproject pyproject.toml", workflow)
        self.assertIn("check-wheel-contents dist/*.whl", workflow)
        self.assertIn("gpu-extra:", workflow)
        self.assertIn("python -m pip install '.[gpu]'", workflow)
        self.assertIn("nvmlDeviceGetProcessUtilization", workflow)
        self.assertIn("Verify scheduled-command wheel flow", workflow)
        self.assertIn('"bk/tutorial.py"', workflow)
        self.assertIn("GPUBK tutorial 1/", workflow)
        self.assertIn("service uninstall worker --target-dir", workflow)
        self.assertIn('"BK_WORKER_LIVE_GUARD": "0"', workflow)
        self.assertIn('stored["job"]["status"] != "succeeded"', workflow)

    def test_there_is_no_package_index_publication(self):
        workflows = ROOT / ".github" / "workflows"
        if workflows.is_dir():
            self.assertEqual([path.name for path in workflows.glob("*.yml")], ["ci.yml"])
            ci = (workflows / "ci.yml").read_text(encoding="utf-8")
            for word in ("gh-action-pypi-publish", "id-token", "TWINE_PASSWORD", "PYPI_RELEASE_ENABLED"):
                self.assertNotIn(word, ci)
        self.assertFalse((ROOT / "tools" / "verify_index_artifacts.py").exists())

    def test_public_release_metadata_is_complete(self):
        pyproject = (ROOT / "pyproject.toml").read_text(encoding="utf-8")

        self.assertIn('authors = [{ name = "lzzmm", email = "cortexcyh@gmail.com" }]', pyproject)
        self.assertIn(
            'maintainers = [{ name = "playeriv65", email = "playeriv65@gmail.com" }]',
            pyproject,
        )
        self.assertRegex(pyproject, r'(?m)^license = "Apache-2\.0"$')
        self.assertRegex(pyproject, r'(?m)^license-files = \["LICENSE", "NOTICE"\]$')
        self.assertIn('Repository = "https://github.com/playeriv65/GPUbk"', pyproject)
        self.assertIn(
            'Issues = "https://github.com/playeriv65/GPUbk/issues"', pyproject
        )
        self.assertIn('"Original project" = "https://github.com/lzzmm/GPUbk"', pyproject)
        self.assertNotIn("Upstream =", pyproject)

        license_digest = hashlib.sha256((ROOT / "LICENSE").read_bytes()).hexdigest()
        self.assertEqual(license_digest, APACHE_2_NORMALIZED_SHA256)

    def test_release_process_is_a_tag_and_an_install_from_it(self):
        guide = (ROOT / "docs" / "RELEASING.md").read_text(encoding="utf-8")

        self.assertIn("not published to PyPI", guide)
        self.assertIn("make check", guide)
        self.assertIn("make test", guide)
        self.assertIn("uv build --wheel", guide)
        self.assertIn('git tag -a "v$VERSION"', guide)
        self.assertIn('bk update --ref "v$VERSION"', guide)
        for word in ("trusted publisher", "PYPI_RELEASE_ENABLED", "twine", "immutab"):
            self.assertNotIn(word, guide)

    def test_documentation_never_installs_gpubk_by_bare_name(self):
        bare = re.compile(r"(?<![/\w.-])gpubk(?:\[[^\]]*\])?(?! @)(?![\w/.\[-])")
        files = [ROOT / "README.md", ROOT / "README.zh-CN.md", ROOT / "SECURITY.md"]
        files.extend((ROOT / "docs").glob("*.md"))
        files.extend((ROOT / "src").rglob("*.py"))
        offenders = []
        for path in files:
            for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
                if "pip install" in line and bare.search(line):
                    offenders.append(f"{path.relative_to(ROOT)}:{number}: {line.strip()}")
        self.assertEqual(offenders, [])

    def test_documentation_links_point_to_this_repository_and_existing_files(self):
        docs = [ROOT / "SECURITY.md", *(ROOT / "docs").glob("*.md")]
        readmes = [ROOT / "README.md", ROOT / "README.zh-CN.md"]
        absolute = re.compile(r"https://github\.com/([^/\s)]+)/GPUbk(?:\.git)?/blob/[^/\s)]+/([^\s)#]+)")
        relative = re.compile(r"\]\((?!https?:|#|mailto:)([^)#\s]+)")
        problems = []
        for path in docs + readmes:
            text = path.read_text(encoding="utf-8")
            for owner, target in absolute.findall(text):
                if owner != "playeriv65" or not (ROOT / target).is_file():
                    problems.append(f"{path.relative_to(ROOT)}: {owner}/{target}")
            for target in relative.findall(text):
                if not (path.parent / target).resolve().exists():
                    problems.append(f"{path.relative_to(ROOT)}: {target}")
        self.assertEqual(problems, [])
        for path in docs:
            self.assertNotIn("lzzmm", path.read_text(encoding="utf-8"), path.name)
        for path in readmes:
            mentions = [
                line for line in path.read_text(encoding="utf-8").splitlines() if "lzzmm" in line
            ]
            self.assertEqual(len(mentions), 1, path.name)
            self.assertIn("https://github.com/lzzmm/GPUbk)", mentions[0])

    def test_notice_and_readmes_credit_the_original_project(self):
        notice = (ROOT / "NOTICE").read_text(encoding="utf-8")
        self.assertIn("lzzmm/GPUbk 0.2.8", notice)
        self.assertIn("0.2.9", notice)
        self.assertIn("Apache License 2.0", notice)
        self.assertIn("independently", notice)
        for name, credit in (
            ("README.md", "https://github.com/lzzmm/GPUbk"),
            ("README.zh-CN.md", "https://github.com/lzzmm/GPUbk"),
            ("AGENTS.md", "lzzmm/GPUbk"),
        ):
            text = (ROOT / name).read_text(encoding="utf-8")
            self.assertIn(credit, text, name)
            self.assertNotIn("laboratory fork", text, name)


if __name__ == "__main__":
    unittest.main()
