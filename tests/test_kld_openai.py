# SPDX-License-Identifier: Apache-2.0
"""kld-compare --backend openai and --backend saved against an in-process fake OpenAI-compatible server.

The fake tokenises on spaces (each word after the first keeps its leading space) and gives every prompt position
after the first the same top-3 distribution, so hand-computed KLDs are exact:
  BASE      a 0.6, b 0.3, c 0.1
  PERTURBED a 0.5, b 0.4, c 0.1    KL(BASE || PERTURBED) = 0.6 ln(0.6/0.5) + 0.3 ln(0.3/0.4) = 0.023088312...
  SWAPPED   b 0.6, a 0.3, c 0.1    (top-1 differs)
"""
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from gpu_lab.kld.openai_backend import DEFAULT_PROMPTS, Server, compare_servers, load_prompts, saved_paths
from gpu_lab.kld.scoring import KLDError, percentile, read_jsonl, score_saved, topk_kld, write_jsonl

ROOT = Path(__file__).resolve().parent.parent
CLI = ROOT / "bin" / "kld-compare"

BASE = {"a": math.log(0.6), "b": math.log(0.3), "c": math.log(0.1)}
PERTURBED = {"a": math.log(0.5), "b": math.log(0.4), "c": math.log(0.1)}
SWAPPED = {"b": math.log(0.6), "a": math.log(0.3), "c": math.log(0.1)}
KL_BASE_PERTURBED = 0.6 * math.log(0.6 / 0.5) + 0.3 * math.log(0.3 / 0.4)  # 0.0230883123...
PROMPTS = ["one two three four", "alpha beta gamma"]  # 4 + 3 tokens -> 3 + 2 = 5 scored positions


def words(prompt: str) -> list[str]:
    parts = prompt.split(" ")
    return parts[:1] + [" " + p for p in parts[1:]]


def pairs(prompt: str) -> list[str]:
    return [prompt[k:k + 2] for k in range(0, len(prompt), 2)]


class Fake:
    """One server. dist(j) -> top logprobs at prompt position j >= 1."""

    def __init__(self, dist=lambda j: BASE, tokenize=words, prompt_logprobs=True, usage=True, api_key=None,
                 models=("fake-model",)):
        self.dist, self.tokenize, self.prompt_logprobs, self.usage = dist, tokenize, prompt_logprobs, usage
        self.api_key, self.models, self.requests = api_key, models, []
        fake = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def _send(self, code: int, body: dict):
                raw = json.dumps(body).encode()
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def _authorised(self) -> bool:
                if fake.api_key and self.headers.get("Authorization") != f"Bearer {fake.api_key}":
                    self._send(401, {"error": "unauthorised"})
                    return False
                return True

            def do_GET(self):
                if self._authorised():
                    self._send(200, {"data": [{"id": m} for m in fake.models]})

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                fake.requests.append(body)
                if self._authorised():
                    self._send(200, fake.reply(body))

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.httpd.server_address[1]}"
        self.thread = threading.Thread(target=self.httpd.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True)
        self.thread.start()

    def reply(self, body: dict) -> dict:
        prompt, k = body["prompt"], body["logprobs"]
        tokens = self.tokenize(prompt)
        offsets = [sum(len(t) for t in tokens[:j]) for j in range(len(tokens))]
        tops = [None] + [dict(sorted(self.dist(j).items(), key=lambda kv: -kv[1])[:k]) for j in range(1, len(tokens))]
        generated = ["<g>"] * body["max_tokens"]
        if self.prompt_logprobs:
            lp = {"tokens": tokens + generated, "text_offset": offsets + [len(prompt)] * len(generated),
                  "token_logprobs": [None] + [-1.0] * (len(tokens) - 1 + len(generated)),
                  "top_logprobs": tops + [BASE] * len(generated)}
        else:  # like a server that only scores what it generates
            lp = {"tokens": generated, "text_offset": [len(prompt)] * len(generated),
                  "token_logprobs": [-1.0] * len(generated), "top_logprobs": [BASE] * len(generated)}
        reply = {"choices": [{"text": prompt, "logprobs": lp}]}
        if self.usage:
            reply["usage"] = {"prompt_tokens": len(tokens), "completion_tokens": len(generated)}
        return reply

    def close(self):
        self.httpd.shutdown()
        self.httpd.server_close()


@pytest.fixture
def fakes():
    made = []

    def make(**kwargs) -> Fake:
        made.append(Fake(**kwargs))
        return made[-1]

    yield make
    for f in made:
        f.close()


def run(reference: Fake, candidate: Fake, prompts=PROMPTS, **kwargs) -> dict:
    return compare_servers(Server("reference", reference.url), Server("candidate", candidate.url), list(prompts),
                           **{"top_k": 20, **kwargs})


# --- scoring math ---

def test_topk_kld_same_support_is_plain_kld():
    assert topk_kld(BASE, PERTURBED) == pytest.approx(KL_BASE_PERTURBED, rel=1e-12)
    assert KL_BASE_PERTURBED == pytest.approx(0.02308831234, rel=1e-10)


def test_topk_kld_floors_missing_tokens_and_renormalises_over_the_union():
    # reference {a .6, b .3, c .1}, candidate {a .5, b .4, d .1}. Union {a, b, c, d}; the reference has no d and
    # gets its smallest logprob (ln .1), the candidate has no c and gets ln .1. Both sum to 1.1:
    # P = (.6, .3, .1, .1)/1.1, Q = (.5, .4, .1, .1)/1.1, KL = (.6 ln 1.2 + .3 ln .75)/1.1 = 0.0209893748...
    candidate = {"a": math.log(0.5), "b": math.log(0.4), "d": math.log(0.1)}
    assert topk_kld(BASE, candidate) == pytest.approx(KL_BASE_PERTURBED / 1.1, rel=1e-12)


def test_percentile_interpolates_like_numpy():
    # sorted [0, 0, x]: rank 2 * 0.99 = 1.98 -> 0.98 x
    assert percentile([0.0, 0.5, 0.0], 99) == pytest.approx(0.49, rel=1e-12)


# --- openai backend ---

def test_identical_servers_score_zero(fakes):
    result = run(fakes(), fakes())
    assert result["method"] == "topk_approx" and result["top_k"] == 20 and "not full-vocabulary" in result["caveat"]
    assert result["kld_mean"] == 0.0 and result["kld_p99"] == 0.0
    assert result["top1_agreement"] == 1.0
    assert result["positions"] == 5 and result["prompts"] == 2
    assert result["servers"]["candidate"]["model"] == "fake-model"


def test_perturbed_server_scores_the_hand_computed_kld(fakes):
    result = run(fakes(), fakes(dist=lambda j: PERTURBED))
    assert result["kld_mean"] == pytest.approx(KL_BASE_PERTURBED, rel=1e-12)
    assert result["kld_p99"] == pytest.approx(KL_BASE_PERTURBED, rel=1e-12)
    assert result["top1_agreement"] == 1.0


def test_one_perturbed_position_moves_mean_and_p99_differently(fakes):
    # one prompt of 4 tokens; only position 1 differs: KLDs [x, 0, 0] -> mean x/3, p99 0.98 x
    result = run(fakes(), fakes(dist=lambda j: PERTURBED if j == 1 else BASE), prompts=PROMPTS[:1])
    assert result["positions"] == 3
    assert result["kld_mean"] == pytest.approx(KL_BASE_PERTURBED / 3, rel=1e-12)
    assert result["kld_p99"] == pytest.approx(0.98 * KL_BASE_PERTURBED, rel=1e-12)


def test_top1_disagreement(fakes):
    assert run(fakes(), fakes(dist=lambda j: SWAPPED))["top1_agreement"] == 0.0


def test_request_shape(fakes):
    reference = fakes()
    run(reference, fakes(), top_k=7, max_tokens=1)
    body = reference.requests[0]
    assert body["echo"] is True and body["logprobs"] == 7 and body["max_tokens"] == 1
    assert body["model"] == "fake-model" and body["temperature"] == 0.0


def test_generated_token_is_not_scored(fakes):
    # max_tokens=1 appends a generated token; only the 5 prompt positions count
    assert run(fakes(), fakes(), max_tokens=1)["positions"] == 5


def test_prompt_count_from_text_offsets_without_usage(fakes):
    assert run(fakes(usage=False), fakes(usage=False), max_tokens=1)["positions"] == 5


def test_tokenisation_mismatch_is_refused(fakes):
    with pytest.raises(KLDError, match="tokenise it differently.*position 0.*same tokenizer"):
        run(fakes(), fakes(tokenize=pairs))


def test_missing_prompt_logprobs_is_refused_naming_the_server(fakes):
    candidate = fakes(prompt_logprobs=False)
    with pytest.raises(KLDError, match=rf"candidate server \({candidate.url}\) does not return prompt logprobs"):
        run(fakes(), candidate, max_tokens=1)


def test_null_logprobs_is_refused_naming_the_server(fakes):
    candidate = fakes()
    candidate.reply = lambda body: {"choices": [{"text": "", "logprobs": None}], "usage": {"prompt_tokens": 4}}
    with pytest.raises(KLDError, match=rf"candidate server \({candidate.url}\) does not return prompt logprobs"):
        run(fakes(), candidate)


def test_several_models_need_a_name(fakes):
    with pytest.raises(KLDError, match="lists 2 models; name one with --reference-model"):
        run(fakes(models=("x", "y")), fakes())


def test_unreachable_server_is_named(fakes):
    gone = fakes()
    gone.close()
    with pytest.raises(KLDError, match=rf"reference server \({gone.url}\): cannot reach"):
        run(gone, fakes())


def test_bad_url_is_refused():
    with pytest.raises(KLDError, match="--candidate-url"):
        Server("candidate", "127.0.0.1:8000")


def test_prompt_files(tmp_path):
    (tmp_path / "p.jsonl").write_text('"plain"\n{"prompt": "object"}\n\n{"text": "text key"}\n')
    (tmp_path / "p.txt").write_text("first line\n\nsecond line\n")
    assert load_prompts(tmp_path / "p.jsonl") == ["plain", "object", "text key"]
    assert load_prompts(tmp_path / "p.txt") == ["first line", "second line"]
    assert load_prompts(None) == list(DEFAULT_PROMPTS)
    (tmp_path / "bad.jsonl").write_text('{"other": 1}\n')
    with pytest.raises(KLDError, match="bad.jsonl:1"):
        load_prompts(tmp_path / "bad.jsonl")


# --- saved backend ---

def test_save_and_replay_round_trip(fakes, tmp_path):
    live = run(fakes(), fakes(dist=lambda j: PERTURBED), save_stem=tmp_path / "run.jsonl")
    paths = saved_paths(tmp_path / "run")
    assert live["saved"] == paths
    first = json.loads(Path(paths["reference"]).read_text().splitlines()[0])
    assert first == {"prompt": 0, "pos": 1, "token": " two", "top": BASE}
    replay = score_saved(paths["reference"], paths["candidate"])
    assert replay["backend"] == "saved" and replay["method"] == "topk_approx" and replay["top_k"] == 3
    for key in ("kld_mean", "kld_p99", "top1_agreement", "positions"):
        assert replay[key] == pytest.approx(live[key], rel=1e-12)


def test_saved_token_mismatch_is_refused(tmp_path):
    write_jsonl(tmp_path / "r.jsonl", {(0, 1): (" x", BASE)})
    write_jsonl(tmp_path / "c.jsonl", {(0, 1): (" y", BASE)})
    with pytest.raises(KLDError, match="tokens differ"):
        score_saved(tmp_path / "r.jsonl", tmp_path / "c.jsonl")


def test_saved_position_on_one_side_only_is_refused(tmp_path):
    write_jsonl(tmp_path / "r.jsonl", {(0, 1): (" x", BASE), (0, 2): (" z", BASE)})
    write_jsonl(tmp_path / "c.jsonl", {(0, 1): (" x", BASE)})
    with pytest.raises(KLDError, match="prompt 0 position 2 has a distribution on one side only"):
        score_saved(tmp_path / "r.jsonl", tmp_path / "c.jsonl")


def test_saved_bad_record_is_refused(tmp_path):
    (tmp_path / "r.jsonl").write_text('{"prompt": 0, "pos": 1, "token": "x", "top": {"a": 0.5}}\n')
    with pytest.raises(KLDError, match="r.jsonl:1: logprob"):
        read_jsonl(tmp_path / "r.jsonl")


def test_saved_formats_must_match(tmp_path):
    with pytest.raises(KLDError, match="same format"):
        score_saved(tmp_path / "r.npz", tmp_path / "c.jsonl")


def test_npz_without_numpy_is_a_clear_error(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "numpy", None)  # import numpy now raises ImportError
    with pytest.raises(KLDError, match="needs numpy.*JSONL"):
        score_saved(tmp_path / "r.npz", tmp_path / "c.npz")


def test_npz_full_vocab_is_exact(tmp_path):
    np = pytest.importorskip("numpy")
    ref = np.log(np.array([[0.6, 0.3, 0.1], [0.2, 0.3, 0.5]]))
    cand = np.log(np.array([[0.5, 0.4, 0.1], [0.2, 0.3, 0.5]])) + 7.0  # logits: any offset, softmax undoes it
    np.savez(tmp_path / "r.npz", logits_0=ref, tokens_0=np.array([1, 2]))
    np.savez(tmp_path / "c.npz", logits_0=cand, tokens_0=np.array([1, 2]))
    result = score_saved(tmp_path / "r.npz", tmp_path / "c.npz")
    assert result["method"] == "full_vocab" and result["vocab"] == 3 and "caveat" not in result
    assert result["kld_mean"] == pytest.approx(KL_BASE_PERTURBED / 2, rel=1e-9)
    assert result["top1_agreement"] == 1.0 and result["positions"] == 2
    np.savez(tmp_path / "c.npz", logits_0=cand, tokens_0=np.array([1, 3]))
    with pytest.raises(KLDError, match="token ids differ at position 1"):
        score_saved(tmp_path / "r.npz", tmp_path / "c.npz")


# --- CLI ---

def test_cli_openai_with_key_from_env_then_saved_replay(fakes, tmp_path):
    reference, candidate = fakes(api_key="sekrit"), fakes(dist=lambda j: PERTURBED, api_key="sekrit")
    prompts = tmp_path / "prompts.txt"
    prompts.write_text("\n".join(PROMPTS) + "\n")
    env = {**os.environ, "FAKE_KEY": "sekrit", "GPU_LAB_PYTHON": sys.executable}
    live = subprocess.run([str(CLI), "--backend", "openai", "--reference-url", reference.url, "--candidate-url",
                           candidate.url + "/v1/", "--api-key-env", "FAKE_KEY", "--prompts", str(prompts),
                           "--save-logprobs", str(tmp_path / "run")], capture_output=True, text=True, env=env,
                          timeout=30)
    assert live.returncode == 0, live.stderr
    assert json.loads(live.stdout)["kld_mean"] == pytest.approx(KL_BASE_PERTURBED, rel=1e-12)
    replay = subprocess.run([str(CLI), "--backend", "saved", "--reference-logprobs",
                             str(tmp_path / "run.reference.jsonl"), "--candidate-logprobs",
                             str(tmp_path / "run.candidate.jsonl")], capture_output=True, text=True, env=env,
                            timeout=30)
    assert replay.returncode == 0, replay.stderr
    assert json.loads(replay.stdout)["kld_mean"] == pytest.approx(KL_BASE_PERTURBED, rel=1e-12)


def test_cli_openai_errors_exit_2_without_traceback(fakes):
    env = {**os.environ, "GPU_LAB_PYTHON": sys.executable}
    env.pop("UNSET_KEY_VAR", None)
    done = subprocess.run([str(CLI), "--backend", "openai", "--reference-url", fakes().url, "--candidate-url",
                           fakes().url, "--api-key-env", "UNSET_KEY_VAR"], capture_output=True, text=True, env=env,
                          timeout=30)
    assert done.returncode == 2 and "UNSET_KEY_VAR" in done.stderr and "Traceback" not in done.stderr
    missing = subprocess.run([str(CLI), "--backend", "openai", "--reference-url", "http://127.0.0.1:1"],
                             capture_output=True, text=True, env=env, timeout=30)
    assert missing.returncode == 2 and "--candidate-url is required" in missing.stderr


def test_npz_rejects_invalid_logits_and_token_vectors(tmp_path):
    np = pytest.importorskip("numpy")
    for i, (logits, tokens, message) in enumerate([
        (np.array([[np.inf, 0.0]]), [0], "finite logits"),
        (np.array([[0.0, np.nan]]), [0], "finite logits"),
        (np.empty((1, 0)), [0], "nonempty"),
        (np.empty((0, 2)), [], "nonempty"),
        (np.array([[1.0]]), [0, 0], "one integer token"),
        (np.array([[1.0]]), [0.0], "one integer token"),
        (np.array([["oops"]]), [1], "real numbers"),
    ]):
        path = tmp_path / f"broken-{i}.npz"
        np.savez(path, logits_0=logits, tokens_0=tokens)
        with pytest.raises(KLDError, match=message):
            score_saved(path, path)
