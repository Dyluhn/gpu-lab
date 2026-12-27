"""The checkout launcher, module entry point and installed CLI share one command tree."""

import json
import os
import shlex
import subprocess
import sys
from pathlib import Path

import pytest

from gpu_lab import __version__, cli, doctor
from gpu_lab.calibrate import run as calibrate
from gpu_lab.contract.engine import runner
from gpu_lab.feedback import cli as feedback
from gpu_lab.radiance import gpulab
from gpu_lab.trace import analyzer

ROOT = Path(__file__).resolve().parents[1]
LAB = ROOT / "bin/gpu-lab"


def test_top_level_help_and_version(tmp_path):
    env = dict(os.environ, GPU_LAB_PYTHON=sys.executable)
    for prefix in ([LAB], [sys.executable, "-m", "gpu_lab"]):
        cwd = tmp_path if prefix == [LAB] else ROOT
        version = subprocess.check_output([*prefix, "--version"], env=env, cwd=cwd, text=True)
        assert version.strip() == f"gpu-lab {__version__}"
        help_text = subprocess.check_output([*prefix, "--help"], env=env, cwd=cwd, text=True)
        for name in cli.MODULES:
            assert f"  {name} " in help_text


@pytest.mark.parametrize("name", cli.MODULES)
def test_help_is_available_offline(name, capsys):
    with pytest.raises(SystemExit) as exc:
        cli.main([name, "--help"])
    assert exc.value.code == 0
    assert f"usage: gpu-lab {name}" in capsys.readouterr().out


def test_unknown_command_suggests_but_never_runs(capsys):
    assert cli.main(["calibrat"]) == 2
    out, err = capsys.readouterr()
    assert not out and "Did you mean 'calibrate'" in err


@pytest.mark.parametrize(
    "args",
    [
        ["speed", "--release", "x"],
        ["--machine", "a file", "--dry-run", "kl"],
        ["--machine=profile", "ab"],
        ["--dry-run", "contract", "--label", "trial"],
        ["contract", "--model", "test.rad", "--release=1.0"],
        ["contract", "--release", "2.1.0"],
        ["kernels", "--help"],
        ["compare", "a", "b"],
    ],
)
def test_legacy_radiance_routes_are_lossless(args, monkeypatch):
    seen = []
    monkeypatch.setattr(gpulab, "main", lambda argv: seen.append(argv) or 3)
    assert cli.main(args) == 3
    assert cli.main(["radiance", *args]) == 3
    assert seen == [args, args]


@pytest.mark.parametrize("args", [["run", "--help"], ["verdict", "r.json"], ["--help"], []])
def test_server_contract_does_not_start_radiance(args, monkeypatch):
    seen = []
    monkeypatch.setattr(gpulab, "main", lambda _: pytest.fail("unexpected engine launch"))
    monkeypatch.setattr(runner, "main", lambda argv: seen.append(argv) or 1)
    assert cli.main(["contract", *args]) == 1
    assert seen == [args]


def test_signal_handler_restored_and_raw_arguments_unchanged(monkeypatch):
    import signal

    old_handler = signal.getsignal(signal.SIGTERM)
    seen = []

    def fake(args):
        assert signal.getsignal(signal.SIGTERM) is feedback.interrupt
        seen.extend(args)
        return 130

    monkeypatch.setattr(feedback, "main", fake)
    args = ["run", "--baseline", "path with spaces", "--arg=--flag", "--arg=two words"]
    assert cli.main(["feedback", *args]) == 130
    assert seen == args and signal.getsignal(signal.SIGTERM) is old_handler


def test_doctor_without_rocm_does_not_require_drivers(monkeypatch, capsys):
    monkeypatch.setenv("PATH", "")
    monkeypatch.delenv("ROCM_PATH", raising=False)
    monkeypatch.setattr(doctor, "discover", list)
    assert cli.main(["doctor", "--json"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["version"] == __version__ and data["missing"] == []
    assert not data["checks"]["hipcc"]["available"]
    assert cli.main(["doctor", "--require", "hipcc", "--require", "kfd", "--json"]) == 2
    assert json.loads(capsys.readouterr().out)["missing"] == ["hipcc", "kfd"]


def test_devices_reports_missing_driver_in_json(monkeypatch, capsys):
    def missing():
        raise ValueError("no KFD topology found")

    monkeypatch.setattr(doctor, "discover", missing)
    assert cli.main(["devices", "--json"]) == 2
    assert "KFD" in json.loads(capsys.readouterr().out)["reason"]


def test_installation_does_not_take_git_provenance_from_an_unrelated_parent(tmp_path, monkeypatch):
    (tmp_path / ".git").mkdir()
    for module in (calibrate, runner):
        monkeypatch.setattr(module, "ROOT", tmp_path / "wheel")
    monkeypatch.setattr(subprocess, "run", lambda *a, **kw: pytest.fail("must not run git"))
    assert runner.runner_commit() == calibrate.source_version() == f"gpu-lab {__version__}"


def test_shipped_presets_are_independent_of_cwd(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "fast").write_text("not a contract")
    for tier in ("fast", "full", "soak"):
        args = runner.build_parser().parse_args(
            [
                "run",
                "--url",
                "http://127.0.0.1",
                "--model",
                "toy",
                "--out",
                "unused",
                "--contract",
                tier,
                "--metrics-map",
                "vllm",
            ]
        )
        assert runner.inputs(args)[0].tier == tier
    assert runner.preset("./fast", "contracts", ".yaml") == "./fast"
    assert not (tmp_path / "unused").exists()


def test_json_stdout_is_clean_even_with_output_file(tmp_path, capsys):
    path = ROOT / "trace/fixtures/rocprof"
    output = tmp_path / "analysis.json"
    assert cli.main(["trace", str(path), "--output", str(output)]) == 0
    assert json.loads(capsys.readouterr().out) == json.loads(output.read_text())


def test_trace_capture_is_a_preview_and_preserves_argv(tmp_path, capsys):
    output = tmp_path / "new results"
    command = ["my-worker", "two words", "--arg=a'b"]
    assert cli.main(["trace", "capture", "--out-dir", str(output), "--", *command]) == 0
    argv = shlex.split(capsys.readouterr().out.removeprefix("Dry run: "))
    assert argv[-len(command) :] == command and not output.exists()


@pytest.mark.parametrize(
    "text",
    [
        "",
        "bad,data\n1,2",
        "start_ts,end_ts,name\n3,2,reverse",
        "start_ts,end_ts,name\n-1,2,negative",
        "start_ts,end_ts,name\n0,2,",
    ],
)
def test_bad_traces_fail_cleanly(text, capsys, tmp_path):
    path = tmp_path / "trace.csv"
    path.write_text(text)
    assert cli.main(["trace", str(path)]) == 2
    out, err = capsys.readouterr()
    assert not out and err and "Traceback" not in err


def test_single_torch_rank_is_never_duplicated(tmp_path, monkeypatch, capsys):
    path = tmp_path / "rank0_trace.json"
    path.write_text("{}")
    seen = []
    monkeypatch.setattr(analyzer, "analyze_torch_traces", lambda a, b: seen.append((a, b)) or {"ranks": [0]})
    for arg in (tmp_path, path):
        assert cli.main(["trace", str(arg), "--format", "torch"]) == 0
        assert json.loads(capsys.readouterr().out) == {"ranks": [0]}
    assert seen == [(path, None), (path, None)]


def test_legacy_extension_import_shares_the_registry():
    import modelshape
    from gpu_lab import modelshape as namespaced
    from gpu_lab.safety import gpu_safe_exit
    from safety.rdna4_exit import rdna4_safe_exit

    assert namespaced.register_family is modelshape.register_family
    assert rdna4_safe_exit is gpu_safe_exit


def test_calibrate_uses_the_guard_by_default(tmp_path, monkeypatch):
    monkeypatch.setenv("GPU_LAB_CLI_PYTHON", "original")
    calls = []

    def fake_calibrate(args, *, standalone_calibration):
        assert os.environ["GPU_LAB_CLI_PYTHON"] == sys.executable
        assert standalone_calibration
        calls.append(args)
        return 3

    monkeypatch.setattr(feedback, "main", fake_calibrate)
    monkeypatch.setattr(calibrate, "main", lambda args: calls.append(args) or 0)
    args = ["--device", "0", "--out", str(tmp_path / "run")]
    assert cli.main(["calibrate", *args]) == 3
    assert os.environ["GPU_LAB_CLI_PYTHON"] == "original"
    assert cli.main(["calibrate", "raw", "--dry-run"]) == 0
    assert calls == [["calibrate", *args], ["--dry-run"]]


def test_step_trace_capture_directory_prefers_csv_even_with_exported_json(tmp_path, capsys):
    (tmp_path / "results.json").write_text("{}")
    csv = "start_ts,end_ts,name\n1,2,kernel\n"
    (tmp_path / "kernel_trace.csv").write_text(csv)
    assert cli.main(["trace", str(tmp_path)]) == 0
    assert json.loads(capsys.readouterr().out)["format"] == "rocprofv3_csv"
    for name in ("rank0", "rank0-duplicate"):
        (tmp_path / name).mkdir()
        (tmp_path / name / "kernel_trace.csv").write_text(csv)
    assert cli.main(["trace", str(tmp_path)]) == 2
    assert "Ambiguous rank" in capsys.readouterr().err


def test_tune_json_returns_the_written_manifest(tmp_path, capsys):
    path = tmp_path / "out.json"
    space = ROOT / "tuning/fixtures/vector_add.json"
    assert cli.main(["tune", "--space", str(space), "--output", str(path), "--json"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert json.loads(path.read_text()) == result
    assert result["statistics"]["valid_configurations"] == 3


def test_doctor_can_require_optional_tools_without_importing_them(monkeypatch, capsys):
    from importlib import util

    find_spec = util.find_spec
    monkeypatch.setattr(util, "find_spec", lambda m: None if m in {"numpy", "TraceLens", "hta"} else find_spec(m))
    monkeypatch.setenv("PATH", "")
    assert cli.main(["doctor", "--require", "numpy", "--require", "guidellm", "--json"]) == 2
    data = json.loads(capsys.readouterr().out)
    assert data["missing"] == ["guidellm", "numpy"]
    assert not data["checks"]["hta"]["available"] and not data["checks"]["tracelens"]["available"]
