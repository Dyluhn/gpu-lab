# Contributing to gpu-lab

Thanks for helping. gpu-lab's value is that its numbers can be trusted, so the bar is about evidence more than style.

## Setup

```sh
uv sync --group dev                  # Python 3.12; core needs only PyYAML
uv run python -m pytest -q           # fast CPU suite, must stay green and fast (a few seconds)
uv run python -m pytest -q -m slow   # slow CPU tests (fake-server contract rounds, hipcc builds)
python3 -m unittest discover -s radiance -p 'test_*.py'
python3 scripts/check_privacy.py     # CI fails on any hit
```

## Rules of the road

- **Fail closed.** An input the code does not understand is refused by name, never guessed. A config key `modelshape`
  does not read, a metric a benchmark cannot measure, a ceiling without provenance: each is an error or an explicit
  `SKIP`/`untested`, never a silent default. Opt-in escape hatches (`--best-effort`) must say loudly what they assumed.
- **Measured, not quoted.** Ceilings come from `gpu-lab-calibrate` on the machine in question, never from a datasheet.
- **Every check has a control.** A test that cannot fail is not coverage. New contract checks come with a fake-server
  fault that makes them fail (`contract/engine/fake_model.py`); new model families come with a fixture whose parameter
  count matches the checkpoint exactly (docs/ADDING_A_MODEL.md).
- **Nothing about your machine in the tree.** No home paths, hostnames, private IPs, device serials, user names or
  tokens. Use placeholders (`/home/user`, `127.0.0.1`, `0000:01:00.0`). `scripts/check_privacy.py` enforces it.
- **No architecture or model constants outside `modelshape/families.py`** (and fixtures/tests). Engine-specific code
  lives in its adapter (`radiance/`), or in data files (metrics maps, trace category presets).

## Tests and markers

- Default `pytest -q` runs the fast CPU suite. Mark anything over ~0.25 s `@pytest.mark.slow`.
- Mark anything that needs a real GPU `@pytest.mark.gpu`; it never runs in CI. Say in the PR which card and ISA you ran
  it on (`rocminfo` name, e.g. gfx1103) and paste the result.
- A test whose optional dependency is missing must `pytest.skip`/`importorskip` naming the dependency.

## Running on real GPUs

- Run GPU work through `bin/gpu-guard run -- ...` and select one card (`ROCR_VISIBLE_DEVICES`); avoid the card driving
  your display.
- Tear GPU processes down with `bin/gpu-safe-exit --pid PID` rather than `kill -9`.
- Hardware results in docs or TOOLS.md carry the date, the card, the ISA and the exact command.

## Pull requests

- One topic per PR, with tests. Keep commits focused; explain *why* in the message.
- RDNA 3 and RDNA 4 results are both welcome; if you only have one, say which.
- By contributing you agree your contribution is licensed under Apache-2.0 (LICENSE).
