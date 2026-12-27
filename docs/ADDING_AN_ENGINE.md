# Using gpu-lab with a new serving engine

gpu-lab talks to engines over HTTP only. Anything that implements the OpenAI API works with `gpu-lab contract`
and `gpu-lab kld --backend openai`; nothing in the core imports an engine. This page is the checklist.

## 1. What the server must expose

| endpoint | used by | needed for |
|---|---|---|
| `GET /v1/models` | contract (start-up check, `max_model_len` if reported) | always |
| `POST /v1/completions`, streaming | contract decode/prefill/context/soak timing | always |
| a list of token ids as `prompt` | contract prompt lengths | exact lengths (otherwise lengths are approximate) |
| `POST /v1/chat/completions` | contract `features` | the features check |
| `logprobs` on completions | contract determinism/invariance probes; kld | those checks |
| `echo: true` + `logprobs` + `max_tokens: 0` (prompt logprobs) | `kld-compare --backend openai` | KLD between servers |
| `GET /metrics` (Prometheus text) | contract cells that read engine counters | optional (see 2) |

Use `gpu-lab init api --template server` for a small API and determinism check.
For a broader contract, start your server and select a matching metrics map.

```sh
gpu-lab contract run --url http://127.0.0.1:8000 --model MODEL_ID \
    --contract fast --out runs/my-engine-fast --metrics-map my-engine.json
```

Exit 0 pass, 1 fail, 3 incomplete (a cell was skipped or untested), 2 usage or server not answering.

## 2. Write a metrics map

A metrics map is a JSON object from gpu-lab's canonical metric names to your engine's series. Start from the closest
preset in `contract/metrics_maps/` (`vllm.json`, `llamacpp.json`, `radiance.json`, `minimal_http_only.json`).

```json
{
  "_doc": "my-engine 1.2 /metrics",
  "running": "myengine:requests_running",
  "waiting": "myengine:requests_waiting",
  "kv_usage": {"series": "myengine:kv_usage_ratio", "labels": {"rank": "0"}},
  "generation_tokens": "myengine:generated_tokens_total",
  "graph_steps": {"json": "/stats", "sum": ["passes.replayed"]},
  "prefix_hits": null
}
```

- Canonical names: `running`, `waiting`, `kv_usage`, `prefix_hits`, `prefix_queries`, `generation_tokens`,
  `preemptions` (vLLM names by default), and optional `decode_steps`, `decode_step_seconds`, `draft_tokens`,
  `draft_accepted`, `kv_capacity_tokens`, `graph_steps`, `graph_recorded`, `graph_passes`, `link_bytes`.
- A value is a series name, `{"series", "labels"}` to pick one labelled series, `{"json": route, "sum": [dotted
  fields]}` to read a JSON page instead of `/metrics`, or `null` for "this engine does not export it".
- `null` is honest: cells that need the counter become `untested` or `skip` with the reason, never a pass. If every
  entry is `null` (or a JSON page), `/metrics` is not fetched at all.
- Keys starting with `_` are comments; any other unknown key is refused by name.
- The preset series names for vLLM and llama.cpp come from those projects' documentation. Check them against your
  server's `/metrics` before trusting a run.

## 3. Check the map before a long run

```sh
curl -s http://127.0.0.1:8000/metrics | grep -E 'requests_running|kv'      # do the names exist?
gpu-lab contract run ... --only features decode --out runs/smoke         # short run, read the stderr cells
```

`gpu_lab/contract/engine/fake_server.py` is a reference implementation of everything the contract reads (including a
`--no-metrics` mode); compare its responses with your engine's when a cell behaves unexpectedly.

## 4. Speed floors

Pass `--config config.json --machine machine.json --compute-dtype bf16 [--tp N] [--bits ...]` and every speed cell is
judged against `sol-model`'s floor for that model on your calibrated machine. Without them the speed cells are
`skip` and the verdict is `incomplete`. A single-card server on a multi-card machine: add `--card PCI` so that card's
own calibration prices the floor.

## 5. KL divergence between engines

```sh
gpu-lab kld --backend openai --candidate-url http://127.0.0.1:8001 --reference-url http://127.0.0.1:8000 \
    --prompts prompts.txt --top-k 20 --save-logprobs runs/kld/candidate
```

This is a top-K approximation (labelled `topk_approx` in the output); both servers must tokenise identically, and the
comparison refuses otherwise. See `kld/README.md` for which engines return prompt logprobs.

## 6. Traces

`bin/trace-analyze --categories FILE` takes an ordered list of `[class, regex]` rules for your engine's kernel names;
start from `trace/categories/generic_hip.json` (rocBLAS/hipBLASLt/CK/Triton/RCCL) or `vllm.json`.

## A full adapter

`radiance/` is an example of a deeper, engine-specific adapter (release profiles, a GPU work queue, kernel-level
contract checks). It is optional and nothing outside it depends on it.
