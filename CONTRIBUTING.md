# Contributing to GPU Lab

A useful change makes an assumption visible, measures something reproducibly or
helps another person get the same answer. Include a test that would catch the
problem your change addresses.

## Setup

Use a fresh checkout and Python 3.12 for development. The installed core supports
Python 3.11 and later on Linux.

```sh
uv sync --frozen --python 3.12 --group dev
. .venv/bin/activate
gpu-lab doctor
gpu-lab demo
python -m pytest -q -rs
python -m pytest -q -m slow
python -m pytest -q radiance/test_accept.py
python -m unittest discover -s radiance -p 'test_*.py'
python scripts/check_privacy.py
```

Optional tools are locked for Python 3.12. Add the groups you need to the sync
command. For example, `uv sync --frozen --python 3.12 --group dev --group trace`
enables additional trace readers. Keep groups you still use in the command, since
an exact sync can remove packages outside the selected groups.

| Group | Includes |
|---|---|
| `trace` | TraceLens and Holistic Trace Analysis for non-CSV traces |
| `counters` | IntelliKit Metrix and Linex |
| `tuning` | kernel_tuner |
| `serving` | GuideLLM and CPU PyTorch for load generation |

A PyTorch GPU worker runs with its own `python3` on `PATH` and needs a matching
ROCm, CUDA or XPU build. `envs/rocm_env_setup.sh` documents the separate ROCm toolchain.
See [GPU support](docs/HARDWARE.md) for the compiler checks, vendor libraries
and opt-in physical validation. The CPU test suite uses simulated driver libraries.
Only the Magpie and ExLlamaV3 integrations need the optional submodules.
To prepare them from a clean checkout, run `git submodule update --init` and
then `scripts/apply_patches.sh`.

For performance work, read the [agent handbook](AGENTS.md) and the
[decision rules](docs/PERFORMANCE.md#read-the-decision). The optional proof
tests exercise an installed Lean 4.34.1 compiler. Run the following commands
to check both true and deliberately false claims with the same compiler as CI.

```sh
gpu-lab doctor --require lean
GPU_LAB_REQUIRE_LEAN=1 python -m pytest -q tests/test_perf_lean.py
```

## Where to make a change

- `gpu_lab/cli.py` routes the installed `gpu-lab` command, `python -m gpu_lab` and
  the launchers in `bin/`. Load optional dependencies only when a command needs them.
- `gpu_lab/perf/` owns suite validation, live and paired collection, the decision
  policy, cost models, HTML history and the optional proof template.
- `gpu_lab/engines/` contains the [inference protocols](docs/ADDING_AN_ENGINE.md).
  Test new transports for incomplete replies, timeouts and accidental disclosure of inputs.
- `gpu_lab/hardware/` contains driver bindings, monitoring and compiler checks.
  Keep discovery passive and report compilation, numerical validation and timings separately.
- `gpu_lab/workflow/` holds validation, execution and report rendering.
  For a new step, define its allowed inputs, run the same code as the direct
  command, preserve the native evidence and document units and status codes.
  Update [the workflow reference](docs/WORKFLOWS.md) and add success and failure controls.
- Keep runtime assets in the package allowlist in `pyproject.toml`. Resolve them
  with `gpu_lab.paths` so an installed wheel works outside a source tree.
  Treat the working directory as belonging to the caller.
- Model parsers live in `gpu_lab/modelshape/families.py`. Keep architecture
  constants there and in fixtures or tests. See [adding a model](docs/ADDING_A_MODEL.md).
  Engine-specific settings belong in adapter code or data files such as metrics maps.
- Use a measured profile for hardware ceilings. Reject unknown inputs and mark
  unavailable evidence as skipped or untested. Document any approximations.
  For a new contract check add a fault to `gpu_lab/contract/engine/fake_model.py`
  and verify that it causes the intended failure.

## Test the distribution

Build the source archive, then build a wheel from the archive. Test with a clean
interpreter so an editable install cannot hide missing files.

```sh
uv lock --check
uv build --no-sources
uv venv --python 3.11 .venv-wheel
uv pip install --python .venv-wheel/bin/python dist/*.whl
.venv-wheel/bin/python -I scripts/smoke_install.py
```

`scripts/smoke_install.py` runs installed commands in a temporary directory with
spaces in its name, checks reports and uses a local HTTP test server. CI also
checks the [command table](TOOLS.md) and [requirements](REQUIREMENTS.md).

## Tests and hardware

- The default pytest run covers fast CPU tests. Mark longer controls with
  `@pytest.mark.slow`. Use `python -m pytest -m 'not gpu'` for both CPU suites.
- Mark tests that need real hardware with `@pytest.mark.gpu`. They stay out of
  hosted CI. A missing optional dependency should trigger a skip naming it.
- For measurements, choose a free non-display card and use the
  [guarded feedback commands](docs/FEEDBACK.md). Use `gpu-lab guard run -- ...`
  for direct jobs and `gpu-lab safe-exit --pid PID` for a process you own.
- Include the date, hardware target, command, result and limitations with any
  hardware claim. State when a check only compiled code or inspected a binary.

## Pull requests

Keep each pull request focused. Describe the effect on users and how you tested
it. Check the staged files for personal paths, hostnames, private IPs, device
serials, credentials and run data. Use placeholders such as `/home/user`,
`127.0.0.1` and `0000:01:00.0`. Contributions are licensed under
[Apache-2.0](LICENSE).
