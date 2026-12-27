# gpu-lab requirements

Each row is a requirement and the command whose failure means it is unmet. Run from the repo root.
Fast tier: `python3 -m pytest -q` (slow CPU tests: `-m slow`) and `python3 -m unittest discover -s radiance -p 'test_*.py'`.

| id | requirement | check |
|---|---|---|
| R1 | no architecture or model constants in source | `rg -n -i -e qwen -e flash.?next -e deepseek -e mixtral -e 'llama-?[0-9]' -e gemma --glob '!**/fixtures/**' --glob '!gpu_lab/modelshape/families.py' --glob '!scripts/check_privacy.py' --glob '!**/*.md' --glob '!third_party/**' --glob '!tests/**' --glob '!**/test_*.py' .` is empty (`gpu_lab/modelshape/families.py` is the one place `model_type` names belong; the privacy scanner has a host-name pattern that also matches the search, tests may name real models in fixtures, `llama-?[0-9]` names Llama models without matching the exllamav3 library or the llama.cpp engine) |
| R2 | nothing about one person's machine in the tree: no home or mount paths, user or host names, private IPs, device serials or secrets | `python3 scripts/check_privacy.py` exits 0 (CI runs it on every push) |
| R3 | config.json parses into one shape for every fixture family; param count within 0.5% of published | `pytest tests/test_modelshape.py` |
| R4 | an unknown shape-changing config key is refused by name | `pytest tests/test_modelshape.py -k refuse` |
| R5 | SOL refuses without measured ceilings and never reads datasheet values | `pytest tests/test_sol_model.py -k ceiling` |
| R6 | SOL decode bytes match hand-computed oracles: dense B=1 = all weights + KV; MoE B=1 = active weights; MoE batch uses the distinct-expert formula | `pytest tests/test_sol_model.py -k oracle` |
| R7 | trace categories are generic op classes from one data file; radiance and vLLM kernel-name fixtures classify with < 5% "other" by time | `pytest tests/test_trace_pipeline.py` |
| R8 | ATT helper has no default kernel filter | `pytest tests/test_instruction_tracing.py -k filter` |
| R9 | KL compare has no default reference and no absolute paths | `pytest tests/test_kld_compare.py -k no_default` |
| R10 | a tuning search space is a data file; a toy kernel space loads, and compiles when hipcc exists (else SKIP) | `pytest tests/test_search_space.py` |
| R11 | radiance tool: profile required; KL flags from the chosen release profile; summarize handles a dense-model log with no expert fields | `python3 -m unittest discover -s radiance -p 'test_*.py'` |
| R12 | removed plugin-only pieces are gone and nothing references them | `rg -n -e 'repro\.' -e repro-run -e geak -e speculators -e asv_bench -e dispatch_dump -e GPUReproducer --glob '!**/*.md' --glob '!third_party/**' .` is empty |
| R13 | every external tool pinned once at its newest release or a written reason; one install command | `uv lock --check` passes; TOOLS.md lists each pin with its newest release (`tests/test_tools_table.py`) |
| R14 | a test whose dependency is absent SKIPs by name, never errors or passes | `python3 -m pytest -q -rs` on a machine without the optional deps shows SKIP lines naming the dependency, 0 errors |
| R15 | a fresh clone installs and passes CPU tests without optional tools | `git archive --format=tar --prefix=gpu-lab/ HEAD \| podman run --rm -i --pull=never ghcr.io/astral-sh/uv:python3.12-bookworm-slim sh -ec 'tar -x -C /tmp && cd /tmp/gpu-lab && uv sync --frozen --group dev && .venv/bin/python -m pytest -q -rs && .venv/bin/python -m unittest discover -s radiance -p "test_*.py"'` (check `podman images` for the image first; installing dependencies needs network access) |

## Installation and workflows

`python -m pytest -q -m "not gpu" tests/test_cli.py tests/test_wrappers.py tests/test_workflow.py`
checks command routing, existing launchers, templates, offline validation, server
controls and report status. The [installed-wheel check](CONTRIBUTING.md#test-the-distribution)
verifies that Python imports, bundled assets and nested commands also work outside the checkout.

## Local change feedback

`python3 -m pytest -q tests/test_feedback*.py tests/test_lds_bundles.py` checks device selection,
artifact identity, recovery, coverage, known answers, timing decisions, trace parsing and linked
HIP libraries on the CPU. Add `-m slow` for process group teardown. Use the
[hardware controls](docs/FEEDBACK.md) to confirm a new deployment.

## The serving contract (2026-11-18, `contract/README.md`)

| id | requirement | check |
|---|---|---|
| R16 | every engine-layer check has a control: it passes against the clean fake server and fails, at the named cell, under the fault it exists to catch; where the fault leaves nothing to judge (an engine that never preempts, a server whose KV is too large for the preemption check, no graph-replay counter) the cell is `untested`, never a pass; preemption sized from a known KV capacity preempts and passes | `pytest tests/test_contract_controls.py` |
| R17 | a contract with an unknown key or another schema version is refused by name; a section left out is `untested`, never passed, and makes the verdict `incomplete`, unless the file lists it under `not_in_tier` (another tier's file measures it) | `pytest tests/test_contract_spec.py` |
| R18 | verdict rules are hand-checked: efficiency floor, the cliff rule between neighbouring cells, throughput drop, p99/p50, a floor above the measurement fails, merge across server variants and across tier files (a check measured under two contract files is refused), and the merged result written with `verdict --out` | `pytest tests/test_contract_verdict.py tests/test_contract_floors.py` |
| R19 | kernel layer: rad-kbench output parses exactly; a failed case, an out-of-bounds write, a fusion that differs, or a batch size served only on the host fails; a kernel with no oracle and a contract batch size rad-kbench never ran are `untested`; a size the engine does not serve (the op's declared band stops below it in the run at that `--max-tok`, or the reference refuses every case there) is listed as not served, with its evidence, not a cell, except a row count equal to rad-kbench's sequences x (depth + 1), which stays `untested` naming `--max-seqs`; per-row invariance is the engine layer's (invariance at every contract batch size), not a kernel cell; a contract without a kernel section is refused | `python3 -m unittest radiance.test_kernel_contract` |
| R20 | `gpu-lab contract` and `gpu-lab kernels` refuse before any lock (no card named, missing SOL input, unknown contract, an `--only` check the runner does not have); the contract step is opt-in; on 2.x one `gpu-lab contract` runs every server variant its tier needs (main; small-KV for preemption; spec at `--spec-depth`; soak after full), all configured and checked before the one GPU session (the small-KV pass checked again once sized from the main pass's measured KV, and run once more when radiance refuses it for fixed KV costs it then names), and exits with their merged verdict, a pass that is not valid ending it by name | `python3 -m unittest radiance.test_gpulab.ContractWiring radiance.test_gpulab.Scripts` |
| R21 | manual gate (needs the cards): a radiance release or kernel change is contract-clean only when `gpu-lab kernels --contract full` and `gpu-lab contract --contract full --spec-depth N` (N the shipped draft depth; with it the small-KV, spec and soak passes, merged) both exit 0; keep the result paths with the release notes | run them; a skipped or untested cell means not clean |
| R22 | graph replay is judged from the engine's own pass counters (a JSON page entry in the metrics map sums /stats fields; radiance's map reads `passes` there): eager launch at one C fails that C's `graph_replay`, a graph recorded again every step fails `graph_rerecord` and not `graph_replay`, a map without a recording counter leaves `graph_rerecord` one `untested` cell | `pytest tests/test_contract_controls.py -k graph tests/test_contract_client.py -k json` |
| R23 | a TP server judged at a stated link (`--project-link-gbps`): the step's link bytes (the server's count, else SOL's) re-priced from the measured link to the stated one, judged against the floor at the stated link; a projected step not above that floor is `skip`, never a pass; refused without SOL inputs or below TP2; gpu-lab takes it from the machine file's `project_link_gbps` for TP passes only | `pytest tests/test_contract_floors.py -k projection tests/test_contract_runner.py` and `python3 -m unittest radiance.test_gpulab.ContractWiring` |
| R24 | per-op speed floor: kernel Speed reports are required at contract sizes; the benchmark card's measured calibration (explicit machine and PCI, never the slowest-card fallback) and conservative byte/compute rules produce floor/time efficiency, times above the floor beyond the case interval or 1% fail, low efficiency fails, a bytes-only floor (compute not modelled) passes fast kernels and leaves slow ones untested, a bytes floor on operands under rad-kbench's rotation threshold (maybe cached) fails slow kernels and leaves fast ones untested, and missing evidence stays untested; every run benches with the contract flush and its own report | `pytest radiance/test_op_floors.py radiance/test_kernel_contract.py` |
