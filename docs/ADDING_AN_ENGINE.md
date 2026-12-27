# Connect an inference engine

GPU Lab can test an existing server, a Python function, an executable or a
long-running process in any language. The interface can return text, labels,
vectors or structured JSON. You supply an adapter when the engine has a
different API or wire format. The core package imports no engine SDK.

| Existing interface | Choose | Starting point |
|---|---|---|
| A model already loaded in your Python application | `evaluate` | [In-process API](#in-process-api) |
| OpenAI-style chat or text completions | `openai` or `completions` | `gpu-lab init api --template openai` |
| Ollama generate API | `ollama` | `gpu-lab init api --template ollama` |
| Another JSON POST endpoint | `http` | `gpu-lab init api --template http` |
| A Python model, inference SDK, gRPC client or in-process library | `python` | `gpu-lab init local --template python` |
| A service or native binary that stays loaded | `stdio` | `gpu-lab init local --template engine` |
| A command that reads text and exits | `command` | [One process per request](#one-process-per-request) |

Each starter pairs an `engine.toml` profile with `cases.jsonl` and a
`gpu-lab.toml` workflow. The engine profile controls how to talk to the model.
The workflow controls what to measure and which limits to enforce. Only run
profiles you trust. Local adapters execute with your permissions and HTTP
adapters send case data and configured headers to the specified endpoint.

## Test the same inputs against multiple engines

Create two profiles and use a shared case file. This example runs locally
without downloading a model. The two starters normally use different inputs,
so the example uses two copies of the classifier until you plug in another engine.

```sh
gpu-lab init comparison --template engine
cd comparison
cp engine.toml candidate.toml
```

Use this `gpu-lab.toml` to run both. Replace `candidate.toml` with another
profile accepting the same inputs and outputs, and remove the synthetic label
when you switch to real workloads.

```toml
schema = 1
name = "Compare inference engines"
synthetic = true

[steps.baseline]
tool = "engine"
profile = "engine.toml"
cases = "cases.jsonl"
warmup = 1
repeat = 5

[steps.candidate]
tool = "engine"
profile = "candidate.toml"
cases = "cases.jsonl"
warmup = 1
repeat = 5
# Set thresholds from your own baseline.
# limits = { max_p95_ms = 300, min_requests_per_s = 2 }
```

```sh
gpu-lab run --dry-run
gpu-lab run --out runs/check
gpu-lab report runs/check --markdown
```

The browser report at `runs/check/report.html` shows both measurements.
The steps run in order and stop on the first failed check. Use the same
generation settings, concurrency and warm-up conditions for a comparison.
Each step measures end-to-end client behavior. Use [paired worker tests](FEEDBACK.md)
when you need a decision that accounts for timing variability.

For a paired comparison with persistent regression checks, try
`gpu-lab init lab --template comparison` and `gpu-lab run lab`. It times
two CPU classifiers and checks every answer. Replace `reference.toml` and
`candidate.toml` with profiles for the same workload, edit the cases and set
your conditions in `performance.toml`. See [live performance checks](PERFORMANCE.md#connect-a-running-engine-or-a-local-model)
for load levels, protected metrics and build identity.

## Reusable cases

Supply one JSON object per line. Each line requires `input`. Add either
`expected` for an exact answer or `contains` for a case-sensitive substring.
For nested numeric values, `atol` sets the absolute tolerance. Array order
and object keys must match. The following lines illustrate different input
types for different engines.

```jsonl
{"input":"Reply with the word green.","contains":"green"}
{"input":"Route my invoice.","expected":"billing"}
{"input":[1,2,3],"expected":[-1.5,5.0],"atol":0.00001}
{"input":{"ids":[3,7]},"expected":{"score":0.75},"atol":0.001}
```

Text completions, Ollama and one-shot commands accept strings. The OpenAI
chat preset also accepts a messages array as `input` for multi-turn cases.
For other structured inputs use a custom HTTP, Python or stdio profile.
A case without an assertion tests
that the request returns a nonempty response. It provides no quality verdict.
Malformed responses, incomplete streams and engine errors stop the run.

## In-process API

Install the wheel in your application environment. Pass your callback and a
JSON Lines path or an iterable of case dictionaries. This example can run as
written. Replace the function body with your existing inference call.

```python
from gpu_lab.engines import evaluate

def predict(request):
    return sum(request["input"])

result = evaluate(predict, [{"input": [1, 2, 3], "expected": 6}], warmup=1, repeat=10)
assert result["exit_code"] == 0
print(result["metrics"])
```

`evaluate` runs synchronously on the calling thread. It starts no process,
changes no device masks and writes no files. The application owns the model,
device, deadline and synchronization. If your SDK queues asynchronous work,
wait for it before returning a JSON value. The same tuple and generator
conventions described below apply. Use the CLI adapter for process isolation,
request timeouts or a guarded device.

## Python SDK

```sh
gpu-lab init my-model --template python
gpu-lab run my-model
```

Replace `predict.py` with a small wrapper around your own model. GPU Lab loads
the file once per run. The callable takes a request dictionary and returns a
JSON-compatible value. This example uses a CPU PyTorch layer and the starter's
numeric cases. It requires PyTorch only in the interpreter selected by your profile.

```python
import torch

layer = torch.nn.Linear(3, 2, bias=False, device="cpu")
layer.load_state_dict({"weight": torch.tensor([[1., -2., 0.5], [0., 1., 1.]])})
layer.eval()

@torch.inference_mode()
def predict(request):
    x = torch.tensor(request["input"], dtype=torch.float32)
    return layer(x).tolist()
```

```toml
schema = 1
protocol = "python"
interpreter = "/path/to/your/venv/bin/python"
script = "predict.py"
function = "predict"
```

Omit `interpreter` to use GPU Lab's Python. Paths are relative to `engine.toml`.
Use `request["input"]`, `request["max_tokens"]` and optionally `request.get("model")`.
For generation, return `(answer, output_token_count)` if you know the count.
For a text stream, yield nonempty strings from a generator and optionally
return the final count. For a two-element vector use a JSON list. A two-element
tuple denotes the output and its token count.

For trusted local adapters, `--device` enables the [GPU guard](HARDWARE.md).
A guarded adapter inherits `GPU_LAB_BACKEND`, `GPU_LAB_EXPECT_PCI` and the runtime
visibility mask. Use local device 0 and confirm the requested runtime before
allocating. Omit the device to run on CPU or use the engine's own placement.

```sh
gpu-lab engine --profile my-model/engine.toml --cases my-model/cases.jsonl \
  --backend nvidia --device 0 --expect-pci 0000:01:00.0 --dry-run
```

## HTTP presets

Point the client at a running service you control. It never starts a server
or changes the server's placement. For quick tests with public data, try a
single prompt. Use `--cases` for private inputs to keep them off the command line.

```sh
gpu-lab engine --protocol openai --url http://127.0.0.1:8000/v1 \
  --model MODEL_ID --prompt "Write one word." --stream --repeat 5 --warmup 1

gpu-lab engine --protocol ollama --url http://127.0.0.1:11434 \
  --model INSTALLED_MODEL --cases prompts.jsonl --max-tokens 48 --json
```

The [chat](https://developers.openai.com/api/reference/resources/chat) preset
sends a user message to `/v1/chat/completions`. Choose `completions` for
`/v1/completions`. If your service uses `max_completion_tokens`, set
`token_field = "max_completion_tokens"` in an `openai` profile. Set
`include_usage = false` when a streaming endpoint does not accept `stream_options`.
Streaming expects SSE with a final `[DONE]`.

The [Ollama preset](https://docs.ollama.com/api/generate) uses `/api/generate`,
`options.num_predict` and `eval_count`. For [NDJSON streaming](https://docs.ollama.com/api/streaming)
it expects `done = true`. Put additional generation parameters in `[options]`.
GPU Lab includes them at the top level for OpenAI-style requests and inside
`options` for Ollama.

```toml
schema = 1
protocol = "openai"
url = "http://127.0.0.1:8000/v1"
model = "served-model"
stream = true
# api_key_env = "INFERENCE_TOKEN"

[options]
temperature = 0.0
```

`api_key_env` names a variable holding a bearer token. For another scheme,
use `headers_env = { "X-API-Key" = "MY_ENGINE_KEY" }`. Use HTTPS over a
network. URLs with embedded credentials, query strings or fragments are
rejected. The client makes one POST per request and follows no redirects.

## Custom HTTP

Use `protocol = "http"` for another JSON POST API, including embeddings or
batched inputs. Set the exact endpoint and map the response fields. This
example uses a hypothetical service.

```toml
schema = 1
protocol = "http"
url = "http://127.0.0.1:8000/predict"
model = "encoder"
output = "results.0.embedding"
# tokens = "usage.output_tokens"

[request]
model_id = "$model"
inputs = ["$input"]
```

Set `request = "$input"` at the top level to send a complete JSON body
from each case instead of using a `[request]` table.
GPU Lab replaces the entire JSON values `"$input"`, `"$model"` and
`"$max_tokens"`, preserving their types. For example, `messages = "$input"`
passes an entire array of chat messages. No string interpolation or code
evaluation is involved. Field paths use dots and zero-based array indices.
Omit `output` for a whole JSON response. Omit `tokens` when there is no
generated token count.

For streams, set `framing = "sse"` or `"ndjson"` and point `output` to the
**incremental** text field. Set `done` to a boolean field path for NDJSON
or SSE APIs with an explicit completion flag. SSE defaults to `[DONE]`. The
last reported token count is treated as the total for the request.

## Persistent programs in any language

The `engine` starter uses `protocol = "stdio"`. Supply an argument vector for
a process that reads UTF-8 JSON Lines on stdin. It can load a model, use a
native library or bridge a different protocol such as gRPC. The working
directory is the folder containing the profile. The first argument `"$python"`
selects GPU Lab's interpreter. Other arguments are literal.

```toml
schema = 1
protocol = "stdio"
command = ["./my-adapter", "--model-dir", "models/example"]
model = "example"
```

The adapter receives one request at a time. `model` is included only if
configured. The positive integer ID includes warm-up requests.

```json
{"schema":1,"id":1,"input":"hello","model":"example","max_tokens":64}
```

Return a single line with the same ID, a nonempty output, and optionally
a nonnegative integer count of generated tokens.

```json
{"id":1,"output":"hello back","output_tokens":2}
```

Alternatively, stream text deltas and finish with one `done` event.

```jsonl
{"id":1,"delta":"hello"}
{"id":1,"delta":" back"}
{"id":1,"done":true,"output_tokens":2}
```

Flush stdout after each event. Use `{"id":1,"error":true}` on failure.
Keep logs off stdout. GPU Lab discards local adapter stderr to avoid
recording prompts or credentials. Test the process directly while debugging.
Release resources when stdin closes. A working
[standalone adapter](../examples/workflows/engine/adapter.py) shows the protocol.

## One process per request

```toml
schema = 1
protocol = "command"
command = ["./my-infer", "--quiet"]
```

The executable receives one text input followed by a newline on stdin, then
EOF. Write just the answer to stdout and exit successfully. GPU Lab removes
one trailing line ending. `GPU_LAB_MODEL` and `GPU_LAB_MAX_TOKENS` carry the
configured model name and generation budget. Each request includes process
startup and model load. Use a persistent adapter to amortize those costs.

## Read the evidence

- `--warmup N` sends unmeasured requests before `--repeat N` full passes.
  `--concurrency N` caps in-flight requests. Python and stdio adapters use one
  persistent process and require a concurrency of one. `peak_in_flight` is the
  largest number of overlapping measured client calls. Server-side batching
  requires separate instrumentation.
- Timings include client overhead. The first measured request includes any
  initial loading when warm-up is zero. A streaming measurement starts with
  the first nonempty text chunk. A chunk can carry several tokens.
- Latencies use nearest-rank percentiles. Throughput divides completed
  requests or reported output tokens by elapsed wall time. A missing count
  leaves the token rate absent. GPU Lab never estimates tokens from characters.
- `--timeout` defaults to 60 seconds per request. Profiles, case files, request
  bodies and responses each have a 16 MiB limit. Use up to 100,000 requests
  including warm-ups and up to 128 concurrent requests.
- `--out NEW_DIR` saves `result.json` with the profile and case-file hashes,
  anonymous request IDs, timings, counts and assertion results. Keep model
  versions and adapter source in version control alongside the workflow. A
  profile hash identifies its configuration. Track the remote model version separately.
- The client omits prompts, responses, header values and server URLs from
  engine results. Other tools and local guard logs may contain machine paths
  and identifiers. Review files before sharing them.

See the [workflow limit names](WORKFLOWS.md#engine) for CI checks.

## Advanced server contracts

Use `gpu-lab contract` for deeper serving behavior and `gpu-lab kld` for
log-probability comparisons. These commands have additional API requirements.
The basic `engine` adapters above do not need metrics, logprobs or a model-list endpoint.

### 1. What the server must expose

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

### 2. Write a metrics map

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

### 3. Check the map before a long run

```sh
curl -s http://127.0.0.1:8000/metrics | grep -E 'requests_running|kv'      # do the names exist?
gpu-lab contract run ... --only features decode --out runs/smoke         # short run, read the stderr cells
```

`gpu_lab/contract/engine/fake_server.py` is a reference implementation of everything the contract reads (including a
`--no-metrics` mode); compare its responses with your engine's when a cell behaves unexpectedly.

### 4. Speed floors

Pass `--config config.json --machine machine.json --compute-dtype bf16 [--tp N] [--bits ...]` and every speed cell is
judged against `sol-model`'s floor for that model on your calibrated machine. Without them the speed cells are
`skip` and the verdict is `incomplete`. A single-card server on a multi-card machine: add `--card PCI` so that card's
own calibration prices the floor.

### 5. KL divergence between engines

```sh
gpu-lab kld --backend openai --candidate-url http://127.0.0.1:8001 --reference-url http://127.0.0.1:8000 \
    --prompts prompts.txt --top-k 20 --save-logprobs runs/kld/candidate
```

This is a top-K approximation (labelled `topk_approx` in the output); both servers must tokenise identically, and the
comparison refuses otherwise. See `kld/README.md` for which engines return prompt logprobs.

### 6. Traces

`bin/trace-analyze --categories FILE` takes an ordered list of `[class, regex]` rules for your engine's kernel names;
start from `trace/categories/generic_hip.json` (rocBLAS/hipBLASLt/CK/Triton/RCCL) or `vllm.json`.

### A full adapter

`radiance/` is an example of a deeper, engine-specific adapter (release profiles, a GPU work queue, kernel-level
contract checks). It is optional and nothing outside it depends on it.
