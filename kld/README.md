# Quantization comparison (KLD)

`bin/kld-compare` measures how far a candidate model's next-token distributions are from a reference's. Three
backends, picked with `--backend`:

| Backend | Compares | Needs | Method |
| --- | --- | --- | --- |
| `exllamav3` (default) | two EXL3 model directories, via ExLlamaV3's `eval/model_diff.py` | exllamav3, a GPU | full vocabulary (model_diff's own) |
| `openai` | two running OpenAI-compatible servers, prompt logprobs | Python stdlib only | `topk_approx` |
| `saved` | two saved files from an earlier run or another tool | stdlib (JSONL); numpy (`.npz`) | `topk_approx` (JSONL) or `full_vocab` (`.npz`) |

The `openai` and `saved` backends print one JSON object (or write it with `--out-json`):

```json
{"method": "topk_approx", "direction": "KL(reference || candidate)", "kld_mean": 0.0123, "kld_p99": 0.21,
 "kld_max": 0.9, "top1_agreement": 0.94, "positions": 1840, "top_k": 20, "prompts": 6, "caveat": "...", ...}
```

`kld_mean` and `kld_p99` are over every scored position of every prompt (p99 interpolates between ranks, as numpy
does); `top1_agreement` is the share of positions where both sides' most likely token is the same.

## `--backend openai`

```sh
bin/kld-compare --backend openai \
    --reference-url http://127.0.0.1:8000 --candidate-url http://127.0.0.1:8001 \
    --prompts prompts.jsonl --top-k 20 --save-logprobs runs/q4-vs-bf16
```

Each prompt goes to both servers' `/v1/completions` with `echo: true`, `max_tokens: 0` and `logprobs: K`, and the
reply's `choices[0].logprobs` (`tokens`, `text_offset`, `top_logprobs`) gives the top-K distribution at every prompt
position. Only prompt positions are scored; the first token has no distribution and is skipped.

- `--prompts FILE`: `.jsonl` with one JSON string or `{"prompt": "..."}` (or `"text"`) per line; any other
  extension is one prompt per non-empty line. Without it, a small built-in set of six short prompts is used.
- `--candidate-model` / `--reference-model`: the `model` field to send. Default: the server's only model from
  `/v1/models`; a server listing several must be told which.
- `--api-key-env NAME`: send `Authorization: Bearer $NAME` to both servers. There is no flag that takes a key
  itself, so a key never lands in shell history or a process listing.
- `--max-tokens 1`: for a server that refuses `max_tokens: 0`; the generated token is not scored.
- `--timeout SECONDS` per request (default 120). Servers on `localhost`/`127.*`/`::1` are reached without any
  HTTP proxy from the environment.
- `--save-logprobs STEM` also writes `STEM.reference.jsonl` and `STEM.candidate.jsonl` (saved format below) so the
  run can be re-scored with `--backend saved` without the servers.

**Tokens must align.** Both servers must tokenise every prompt identically: the token strings and text offsets
are compared and a difference is refused (`prompt 3: the servers tokenise it differently ... first difference at
position 0`). Compare quantizations of one model, or models that share a tokenizer, not different families.

**A server without prompt logprobs is refused by name** (`candidate server (http://...) does not return prompt
logprobs for echo=true + logprobs ...`), when the reply has no `logprobs`, covers fewer tokens than the prompt, or
gives `null` for every prompt position.

### Engines

| Engine | Status |
| --- | --- |
| vLLM | The request shape implemented here is vLLM's: `echo` + `logprobs` returns prompt logprobs, and recent versions accept `max_tokens: 0` with `echo` (the same request lm-evaluation-harness sends). K is capped by the server's `--max-logprobs` (default 20). The tests use an in-process fake of this shape; no live vLLM run is recorded in this repo. |
| llama.cpp `llama-server` | Not supported: as of this writing its `/v1/completions` does not return prompt logprobs for `echo` (its own `/completion` has `n_probs`, for generated tokens). Refused with the message above. For llama.cpp, use its `llama-perplexity --kl-divergence` tool, or dump logits and use `--backend saved`. |
| Others (SGLang, TGI, ...) | Untested. Any server that returns the vLLM / legacy OpenAI `choices[0].logprobs` shape for echoed prompts works; one that does not is refused, not mis-scored. |

## The top-K approximation (`"method": "topk_approx"`)

A server returns only the K most likely tokens at each position, so full-vocabulary KLD cannot be computed. At
each position both top-K sets are put on their union; a token one side did not list gets that side's smallest
listed logprob there (the most it could have had and still be left out); each side is renormalised over the union;
then KL(reference || candidate) is summed over the union. Mass outside the union is ignored. This is **not**
full-vocabulary KLD: it is exact when both sides put nearly all their mass in the union, and otherwise tends to
understate the true value, most where the tails differ. Every result says so in `method`, `top_k` and `caveat`;
compare `topk_approx` numbers only with others of the same method and K. Larger K (up to the server's cap)
tightens it.

`top_logprobs` is keyed by decoded token string, so two token ids that decode to the same string (byte-fallback
pieces, for example) collapse into one entry, on both sides alike.

## `--backend saved`

```sh
bin/kld-compare --backend saved \
    --reference-logprobs runs/q4-vs-bf16.reference.jsonl --candidate-logprobs runs/q4-vs-bf16.candidate.jsonl
```

Both files must be the same format.

**JSONL (top-K, stdlib only)**: one record per scored position,

```json
{"prompt": 0, "pos": 5, "token": " cat", "top": {" cat": -0.21, " dog": -1.9, " mat": -3.4}}
```

`top` is the distribution for the token at `pos` given the tokens before it; logprobs are natural-log and at most 0.
Both files must have the same `(prompt, pos)` positions with the same `token`. Scored as `topk_approx` with K the
largest `top` seen.

**`.npz` (full vocabulary, needs numpy)**: per prompt `i`, an array `logits_<i>` of shape `[positions, vocab]`
(raw logits or logprobs; each row is softmaxed) and optionally an integer array `tokens_<i>` of the token id at each
row, which must match between the files when both have it. Scored as `"method": "full_vocab"`: exact KLD up to float
error. Without numpy an `.npz` is refused with a clear message; JSONL needs nothing beyond the standard library.

## `--backend exllamav3` (EXL3 model_diff)

`bin/kld-compare --candidate DIR --reference DIR --dry-run` (the default backend) compares two EXL3
models using ExLlamaV3's `eval/model_diff.py`. No reference is selected implicitly.
Both directories must have `config.json` and an EXL3 `quantization_config` mapping
inside it, or a separate `quantization_config.json`. Reference metadata comes
from those files; no architecture, bit rate or shard count is assumed.

Runtime paths are required through arguments or environment variables:

| Argument | Environment variable | Validation |
| --- | --- | --- |
| `--python` | `GPU_LAB_PYTHON` | executable on PATH or executable file |
| `--engine-dir` | `GPU_LAB_EXLLAMAV3_DIR` | contains `eval/model_diff.py` |
| `--rocm-lib` | `GPU_LAB_ROCM_LIB` | existing library directory |

Paths are checked even for `--dry-run`. `--parse-log` and `--generate-qbench`
need the reference configuration but do not need the evaluator or ROCm runtime.
Live execution additionally requires `GPU_LAB_ALLOW_KLD_GPU=1` and runs through
`gpu-guard`. Reported differences are relative to the chosen quantized reference.

### Building exllamav3 on a GCC 16 host

exllamav3 compiles its extension with PyTorch's JIT on first import. With GCC 16's libstdc++ the host compile fails in
`<format>` (`[[__gnu__::__noinline__]]` meets HIP's `__noinline__` macro); ROCm's clang does not hit it:
`export CC=$ROCM_PATH/lib/llvm/bin/clang CXX=$ROCM_PATH/lib/llvm/bin/clang++` before the first run (verified
2026-11-17 with torch 2.14.0+rocm10.1.0 and exllamav3 v1.6.7 + `patches/exllamav3-1.6.7-*`).
