# SPDX-License-Identifier: Apache-2.0
"""SOL beyond the original fixtures: fractional and mixed bits, speculative verify, a single-card machine without a
link ceiling, and a machine whose calibration has no fp8 (RDNA 3 has no fp8 WMMA).

Oracles reuse the Llama-3.1-8B numbers of test_sol_model.py: 6,979,584,000 layer params (32 * (attention
41,943,040 + MLP 176,160,768 + norms 8,192)), logits 128,256 * 4,096 = 525,336,576 params, 2 bytes per element.
"""
import json
import math
from pathlib import Path

import pytest

from gpu_lab.modelshape import load_shape
from gpu_lab.sol import CeilingError, Workload, WorkloadError, load_ceilings, parse_calibration, sol
from gpu_lab.sol.ceilings import card_ceilings
from gpu_lab.sol.cli import main
from gpu_lab.sol.model import CLASSES, bits_per_class

ROOT = Path(__file__).resolve().parent.parent
CONFIGS = ROOT / "tests" / "fixtures" / "configs"
MACHINES = ROOT / "tests" / "fixtures" / "machine"
CEILINGS = load_ceilings(MACHINES / "machine.json")
APU = MACHINES / "rdna3-apu.json"
LLAMA = "llama-3.1-8b.json"


def floors(config: str = LLAMA, bits: dict | None = None, ceilings=CEILINGS, **workload):
    w = Workload(**{"phase": "decode", "batch": 1, "context": 4096, "compute_dtype": "fp16", **workload})
    return sol(load_shape(CONFIGS / config), bits or {}, ceilings, w)


def cli(*extra: str, machine: Path = MACHINES / "machine.json", config: str = LLAMA) -> list[str]:
    return ["--config", str(CONFIGS / config), "--machine", str(machine), "--phase", "decode", "--batch", "1",
            "--context", "4096", *extra]


# --- fractional and mixed bits ---

def test_fractional_expert_bits_scale_expert_bytes():
    # Mixtral B=1, L=1: 2 experts * 3 * 4,096 * 14,336 * 32 layers = 11,274,289,152 params * 3.15 / 8 bytes
    f = floors("mixtral-8x7b.json", bits={"experts": 3.15}, context=1)
    assert f.weight_bytes["experts"] == pytest.approx(11_274_289_152 * 3.15 / 8, rel=1e-12)


def test_cli_accepts_comma_separated_mixed_bits(capsys):
    args = cli("--compute-dtype", "fp16", "--json", "--bits", "experts=3.15,attention=8,ngram=8,kv=8,state=32")
    assert main(args) == 0
    bits = json.loads(capsys.readouterr().out)["bits"]
    assert bits["experts"] == 3.15 and bits["attention"] == 8 and bits["kv"] == 8 and bits["state"] == 32
    assert bits["head"] == 16  # untouched classes keep the default


def test_cli_keeps_space_separated_integer_bits(capsys):
    assert main(cli("--compute-dtype", "fp16", "--json", "--bits", "experts=4", "kv=8", "--bits", "head=6")) == 0
    bits = json.loads(capsys.readouterr().out)["bits"]
    assert (bits["experts"], bits["kv"], bits["head"]) == (4, 8, 6)


@pytest.mark.parametrize("word,message", [
    ("mlp=4", "unknown tensor class 'mlp'"),
    ("experts=0", "finite positive"),
    ("experts=-3", "finite positive"),
    ("experts=nan", "finite positive"),
    ("experts=inf", "finite positive"),
    ("experts", "expected class=N"),
    ("experts=4,kv", "expected class=N"),
])
def test_cli_refuses_bad_bits(word, message, capsys):
    with pytest.raises(SystemExit) as exc:
        main(cli("--compute-dtype", "fp16", "--bits", word))
    assert exc.value.code == 2
    assert message in capsys.readouterr().err


def test_cli_refuses_a_class_given_twice(capsys):
    assert main(cli("--compute-dtype", "fp16", "--bits", "experts=4,experts=3")) == 2
    assert "--bits gives experts twice" in capsys.readouterr().err


@pytest.mark.parametrize("value", [math.inf, math.nan, 0, -1, True])
def test_model_refuses_non_finite_or_non_positive_bits(value):
    with pytest.raises(WorkloadError, match="finite positive"):
        bits_per_class({"kv": value})


def test_bits_classes_are_the_model_classes():
    assert set(bits_per_class({})) == set(CLASSES)


# --- speculative verify ---

def test_spec_verify_multiplies_matmul_rows_and_logits():
    # plain decode: 2 * (6,979,584,000 + 525,336,576) = 15,009,841,152. Depth 3: every one of the 4 rows per
    # sequence goes through the layers and the head: 4 * 15,009,841,152 = 60,039,364,608
    plain, spec = floors(), floors(spec_depth=3, chunk=4)
    assert plain.matmul_flops == 15_009_841_152
    assert spec.matmul_flops == 60_039_364_608


def test_spec_verify_differs_from_a_prefill_chunk_by_the_logits():
    # a 4-token prefill chunk computes logits for the last token only: 2 * (4 * 6,979,584,000 + 525,336,576)
    assert floors(phase="prefill", chunk=4).matmul_flops == 56_887_345_152


def test_spec_verify_reads_almost_the_same_bytes():
    # weights: 3 more embedding rows, 3 * 4,096 * 2 = 24,576 bytes; KV: the same 536,870,912 bytes of context
    plain, spec = floors(), floors(spec_depth=3, chunk=4)
    assert sum(spec.weight_bytes.values()) - sum(plain.weight_bytes.values()) == 24_576
    assert spec.cache_bytes == plain.cache_bytes


def test_spec_verify_attention_flops_cover_every_verified_query():
    # positions 4,093..4,096 see 16,378 keys: 4 * 32 heads * 128 * 16,378 * 32 layers = 8,586,788,864
    assert floors(spec_depth=3, chunk=4).attention_flops == 8_586_788_864


def test_spec_verify_is_stated_as_an_assumption():
    spec = floors(spec_depth=3, chunk=4).assumptions
    assert any(a.startswith("speculative verify") for a in spec)
    assert "logits only for each sequence's last token" not in spec
    assert "logits only for each sequence's last token" in floors().assumptions


@pytest.mark.parametrize("workload,message", [
    ({"spec_depth": 3}, r"spec_depth \+ 1 = 4 tokens per sequence, not chunk 1"),
    ({"spec_depth": -1}, "must not be negative"),
    ({"spec_depth": 2, "phase": "prefill", "chunk": 3}, "a prefill chunk has no drafts"),
])
def test_spec_verify_workload_checks(workload, message):
    with pytest.raises(WorkloadError, match=message):
        floors(**workload)


def test_cli_spec_depth_sets_the_chunk_and_changes_the_floor(capsys):
    assert main(cli("--compute-dtype", "fp16", "--json")) == 0
    plain = json.loads(capsys.readouterr().out)
    assert main(cli("--compute-dtype", "fp16", "--json", "--spec-depth", "3")) == 0
    spec = json.loads(capsys.readouterr().out)
    assert (plain["workload"]["chunk"], spec["workload"]["chunk"]) == (1, 4)
    assert spec["workload"]["spec_depth"] == 3
    assert spec["floors"]["matmul_flops"] == 4 * plain["floors"]["matmul_flops"]
    assert spec["floors"]["compute_ms"] > plain["floors"]["compute_ms"]


def test_cli_text_report_names_the_verify(capsys):
    assert main(cli("--compute-dtype", "fp16", "--spec-depth", "3")) == 0
    assert "speculative verify of 3 drafts (4 rows)" in capsys.readouterr().out


def test_cli_default_is_plain_decode(capsys):
    assert main(cli("--compute-dtype", "fp16")) == 0
    out = capsys.readouterr().out
    assert "floor 31.093 ms, memory-bound" in out and "speculative" not in out


# --- a single-card machine: no link_gbps, no fp8 ---

def test_apu_fixture_is_labelled_illustrative():
    machine = json.loads(APU.read_text(encoding="utf-8"))
    assert "illustrative" in machine["_comment"].lower()
    assert "link_gbps" not in machine["calibration"]
    assert "fp8" not in machine["calibration"]["matrix_tflops"]


def test_apu_tp1_runs_without_a_link_ceiling(capsys):
    assert main(cli("--compute-dtype", "fp16", machine=APU)) == 0
    out = capsys.readouterr().out
    assert "memory-bound" in out and "link_gbps" not in out


def test_apu_tp2_names_the_missing_link_key(capsys):
    assert main(cli("--compute-dtype", "fp16", "--tp", "2", machine=APU)) == 2
    err = capsys.readouterr().err
    assert "link_gbps not in calibration" in err and "tp 2" in err
    assert "Traceback" not in err and "KeyError" not in err


def test_apu_fp8_is_refused_with_calibrates_reason_and_the_calibrated_dtypes(capsys):
    assert main(cli("--compute-dtype", "fp8", machine=APU)) == 2
    err = capsys.readouterr().err
    assert ("fp8 not calibrated on this machine (skipped: unsupported_on_gfx11); available: iu8, bf16, fp16"
            in err)


def test_apu_fp8_refusal_from_the_model():
    with pytest.raises(CeilingError, match=r"fp8 not calibrated on this machine \(skipped: unsupported_on_gfx11\); "
                                           "available: iu8, bf16, fp16"):
        floors(ceilings=load_ceilings(APU), compute_dtype="fp8")


def test_missing_dtype_without_a_skip_record_lists_what_is_available():
    machine = json.loads(APU.read_text(encoding="utf-8"))
    del machine["calibration"]["skipped"]
    with pytest.raises(CeilingError, match="fp8 not calibrated on this machine; available: iu8, bf16, fp16 "
                                           r"\(matrix_tflops\.fp8 not in calibration; run calibrate"):
        floors(ceilings=parse_calibration(machine), compute_dtype="fp8")


def test_apu_iu8_compute_uses_its_own_ceiling():
    f = floors(ceilings=load_ceilings(APU), compute_dtype="iu8")
    assert f.ceilings["matrix_tflops.iu8"].value == 50.0
    # 15,009,841,152 FLOPs / 50e12 = 0.30019682304 ms
    assert f.matmul_ms == pytest.approx(0.30019682304, rel=1e-12)


# --- calibration.skipped: metrics calibrate could not measure, with its reason ---

def apu_with(**calibration) -> dict:
    machine = json.loads(APU.read_text(encoding="utf-8"))
    machine["calibration"].update(calibration)
    return machine


def test_skipped_is_read_and_kept():
    assert load_ceilings(APU).skipped == {"matrix_tflops.fp8": "unsupported_on_gfx11"}


def test_need_carries_the_skip_reason():
    with pytest.raises(CeilingError, match=r"matrix_tflops\.fp8 not in calibration: calibrate skipped it "
                                           r"\(unsupported_on_gfx11\)"):
        load_ceilings(APU).need("matrix_tflops.fp8")


def test_skipped_scalar_reason_reaches_the_tp_refusal():
    ceilings = parse_calibration(apu_with(skipped={"link_gbps": "one_card"}))
    with pytest.raises(CeilingError, match=r"link_gbps not in calibration: calibrate skipped it \(one_card\); tp 2"):
        floors(ceilings=ceilings, tp=2)


@pytest.mark.parametrize("skipped,message", [
    (["matrix_tflops.fp8"], "must map each metric name to a reason string"),
    ({"matrix_tflops.fp8": 3}, "reason must be a non-empty string"),
    ({"matrix_tflops.fp8": ""}, "reason must be a non-empty string"),
    ({"stream_gb": "typo"}, "'stream_gb' is not a metric name"),
    ({"matrix_tflops.fp16": "measured too"}, "matrix_tflops.fp16 both measured and skipped"),
])
def test_bad_skipped_is_refused(skipped, message):
    with pytest.raises(CeilingError, match=message):
        parse_calibration(apu_with(skipped=skipped))


def test_other_unknown_calibration_keys_are_still_refused():
    with pytest.raises(CeilingError, match="calibration key 'skip' is not known"):
        parse_calibration(apu_with(skip={}))


def test_skipped_in_a_card_entry_is_read():
    machine = {"calibration_cards": {"cards": {"0000:03:00.0": apu_with()["calibration"]}}}
    assert card_ceilings(machine, "0000:03:00.0").skipped == {"matrix_tflops.fp8": "unsupported_on_gfx11"}
