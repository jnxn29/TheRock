# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from configure_test_artifacts import select_test_platform


@pytest.mark.parametrize(
    "gpu_runner, cpu_runner, expected",
    [
        ("", "", "linux"),
        ("linux-gpu", "linux-cpu", "linux"),
        ("windows-gpu", "linux-cpu", "windows"),
        ("linux-gpu", "WINDOWS-cpu", "windows"),
        ("WSL-gpu", "linux-cpu", "wsl"),
        ("wsl-gpu", "windows-cpu", "windows"),
        ("windows-gpu", "wsl-cpu", "windows"),
        ("linux-gpu", "wsl-cpu", "linux"),
    ],
)
def test_platform_selection(gpu_runner: str, cpu_runner: str, expected: str) -> None:
    assert select_test_platform(gpu_runner, cpu_runner) == expected


@pytest.fixture
def source_dir(tmp_path: Path) -> Path:
    source = tmp_path / "source checkout with spaces"
    (source / "build_tools/github_actions").mkdir(parents=True)
    return source


def _write_generator(source: Path, body: str) -> None:
    (source / "build_tools/github_actions/fetch_test_configurations.py").write_text(
        body, encoding="utf-8"
    )


def _run_script(source: Path, *args: str) -> subprocess.CompletedProcess[str]:
    # Only the workflow checkout contains the helper; the source ref may predate it.
    helper = (
        source.parent
        / ".workflow-tools/build_tools/github_actions/configure_test_artifacts.py"
    )
    helper.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(Path(__file__).resolve().parents[1] / helper.name, helper)
    unrelated_cwd = source.parent / "unrelated working directory"
    unrelated_cwd.mkdir(exist_ok=True)
    return subprocess.run(
        [sys.executable, str(helper), "--source-dir", str(source), *args],
        cwd=unrelated_cwd,
        env={
            **os.environ,
            "GITHUB_OUTPUT": str(source.parent / "output.json"),
            "GENERATOR_CALLS": str(source.parent / "calls.jsonl"),
            "TEST_RUNS_ON": "inherited-gpu",
            "TEST_RUNS_ON_CPU": "inherited-cpu",
            "CI_CONFIG_PATH": "ci-config",
        },
        text=True,
        capture_output=True,
        timeout=30,
    )


def _recording_generator(*, supports_scope: bool) -> str:
    scope_argument = "parser.add_argument('--test-scope')\n" if supports_scope else ""
    return (
        "import argparse, json, os, sys\n"
        "from pathlib import Path\n"
        "with open(os.environ['GENERATOR_CALLS'], 'a', encoding='utf-8') as stream:\n"
        "    stream.write(json.dumps(sys.argv[1:]) + '\\n')\n"
        "parser = argparse.ArgumentParser()\n"
        "parser.add_argument('--platform')\n"
        + scope_argument
        + "args, unknown = parser.parse_known_args()\n"
        "payload = {\n"
        "    'platform': args.platform,\n"
        "    'cwd': str(Path.cwd()),\n"
        "    'gpu': os.environ['TEST_RUNS_ON'],\n"
        "    'cpu': os.environ['TEST_RUNS_ON_CPU'],\n"
        "    'ci_config': os.environ['CI_CONFIG_PATH'],\n"
        "}\n"
        "Path(os.environ['GITHUB_OUTPUT']).write_text(json.dumps(payload), encoding='utf-8')\n"
    )


@pytest.mark.parametrize("scope", [None, "all", "family", "generic"])
def test_old_source_uses_current_helper(source_dir: Path, scope: str | None) -> None:
    _write_generator(source_dir, _recording_generator(supports_scope=False))
    args = [] if scope is None else ["--test-scope", scope]
    result = _run_script(source_dir, *args)
    output = source_dir.parent / "output.json"
    calls = [
        json.loads(line)
        for line in (source_dir.parent / "calls.jsonl").read_text().splitlines()
    ]
    assert not (
        source_dir / "build_tools/github_actions/configure_test_artifacts.py"
    ).exists()
    if scope in (None, "all"):
        assert result.returncode == 0, result.stderr
        assert calls == [["--platform", "linux"]]
        payload = json.loads(output.read_text())
        assert Path(payload["cwd"]) == source_dir.resolve()
        assert payload["gpu"] == payload["cpu"] == ""
    else:
        assert result.returncode != 0
        assert f"does not support test_scope={scope!r}" in result.stderr
        assert calls == [["--help"]]
        assert not output.exists()


@pytest.mark.parametrize("scope, gpu_runner", [("family", "WSL-gpu"), ("generic", "")])
def test_supported_scope_passes_cli_and_environment(
    source_dir: Path, scope: str, gpu_runner: str
) -> None:
    _write_generator(source_dir, _recording_generator(supports_scope=True))
    result = _run_script(
        source_dir,
        "--test-scope",
        scope,
        "--test-runs-on",
        gpu_runner,
        "--test-runs-on-cpu",
        "WINDOWS-cpu",
    )
    assert result.returncode == 0, result.stderr
    calls = [
        json.loads(line)
        for line in (source_dir.parent / "calls.jsonl").read_text().splitlines()
    ]
    assert calls == [["--help"], ["--platform", "windows", "--test-scope", scope]]
    assert json.loads((source_dir.parent / "output.json").read_text()) == {
        "platform": "windows",
        "cwd": str(source_dir.resolve()),
        "gpu": gpu_runner,
        "cpu": "WINDOWS-cpu",
        "ci_config": "ci-config",
    }


def test_generic_sanity_conflict_does_not_invoke_generator(source_dir: Path) -> None:
    _write_generator(source_dir, _recording_generator(supports_scope=True))
    result = _run_script(
        source_dir,
        "--test-scope",
        "generic",
        "--sanity-check-only-for-family",
        "TRUE",
    )
    assert result.returncode != 0
    assert (
        "test_scope=generic cannot be combined with sanity_check_only_for_family"
        in result.stderr
    )
    assert not (source_dir.parent / "calls.jsonl").exists()
    assert not (source_dir.parent / "output.json").exists()


@pytest.mark.parametrize("scope", ["all", "family"])
def test_generator_failures_preserve_status_and_diagnostics(
    source_dir: Path, scope: str
) -> None:
    # family fails while probing --help; all fails during the actual generation.
    _write_generator(
        source_dir,
        "import sys\nsys.stderr.write('generator diagnostic\\n')\nsys.exit(7)\n",
    )
    result = _run_script(source_dir, "--test-scope", scope)
    assert result.returncode == 7
    assert "generator diagnostic" in result.stderr
    assert not (source_dir.parent / "output.json").exists()


def test_missing_generator_fails_before_writing_output(source_dir: Path) -> None:
    result = _run_script(source_dir)
    assert result.returncode != 0
    assert "fetch_test_configurations.py" in result.stderr
    assert not (source_dir.parent / "output.json").exists()
