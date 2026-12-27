# Kernel tuning spaces

To execute a constrained search space on a selected GPU with a known-answer worker, use
[`gpu-lab feedback tune`](../docs/FEEDBACK.md#search-a-parameter-space). It compares
accepted variants against a fixed baseline and retains execution logs and per-case decisions.

`gpu-lab tune --space tuning/fixtures/vector_add.json --output reports/space.json`
enumerates a space without a compiler or GPU. Add `--compile` to compile each
accepted configuration and inspect its object with `gpu_lab/safety/lds_check.py`.
Compilation requires the compiler in the space's argv template on PATH and
`llvm-readobj` for inspection. No kernel is executed. Failed compilation,
missing metadata and failed LDS checks produce failed variants and a nonzero exit.

The JSON fields are all required: `source` (relative to the JSON file),
`compile_command` (argv list, never a shell), `parameters` (names to finite value
lists), `constraints` (arithmetic, comparisons, Boolean expressions),
`max_lds_bytes` and `dynamic_lds_bytes`. Compile arguments may interpolate parameter
names, `{source}` and `{output}`. Set the LDS budget and compiler target for the
machine being tuned; no architecture or model is implicit. Calls, attribute access
and unknown parameter names in constraints are refused.
