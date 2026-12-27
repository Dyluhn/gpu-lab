"""SOL: per-rank bytes, FLOPs and time floors for one step, from a fixture config.json and a fixture machine.

The fixture machine's ceilings are invented round numbers (stream 500 GB/s, fp16 100 TFLOP/s, link 25 GB/s,
host to device 20 GB/s, dispatch 5 us, graph replay 2 us); its datasheet block holds different numbers that must
never show up.
Oracles are hand-computed from the config values; the arithmetic is in each comment. Bits default to 16, so a
weight or cache element is 2 bytes unless a test says otherwise.
"""
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from gpu_lab.modelshape import Indexer, load_shape
from gpu_lab.sol import (CeilingError, Workload, WorkloadError, blocks_scored, indexed_keys_seen, keys_seen, load_ceilings,
                 parse_calibration, sol)
from gpu_lab.sol.cli import main

ROOT = Path(__file__).resolve().parent.parent
CONFIGS = ROOT / "tests" / "fixtures" / "configs"
MACHINES = ROOT / "tests" / "fixtures" / "machine"
CEILINGS = load_ceilings(MACHINES / "machine.json")
FLASH_NEXT = "qwen3.8-flash-next.json"


def floors(config: str, bits: dict | None = None, ceilings=CEILINGS, **workload):
    w = Workload(**{"phase": "decode", "batch": 1, "context": 4096, "compute_dtype": "fp16", **workload})
    return sol(load_shape(CONFIGS / config), bits or {}, ceilings, w)


def machine_without(name: str) -> dict:
    machine = json.loads((MACHINES / "machine.json").read_text(encoding="utf-8"))
    del machine["calibration"][name]
    return machine


# --- R5: ceilings are measured, with provenance, and never the datasheet ---

def test_ceiling_refused_when_only_a_datasheet_exists():
    with pytest.raises(CeilingError, match="stream_gbps not in calibration; run calibrate"):
        floors("llama-3.1-8b.json", ceilings=load_ceilings(MACHINES / "datasheet-only.json"))


def test_ceiling_stream_comes_from_calibration_not_datasheet():
    # 15,009,857,536 weight bytes (see the dense oracle) / 500e9 B/s = 30.019715072 ms; the datasheet's
    # 640 GB/s would give 23.45 ms
    assert floors("llama-3.1-8b.json").weights_ms == pytest.approx(30.019715072, rel=1e-12)


def test_ceiling_without_provenance_is_refused():
    machine = json.loads((MACHINES / "machine.json").read_text(encoding="utf-8"))
    del machine["calibration"]["stream_gbps"]["commit"]
    with pytest.raises(CeilingError, match="stream_gbps has no 'commit'"):
        parse_calibration(machine)


def test_ceiling_for_missing_compute_dtype_refused_by_name():
    with pytest.raises(CeilingError, match=r"matrix_tflops\.bf16 not in calibration; run calibrate"):
        floors("llama-3.1-8b.json", compute_dtype="bf16")


def test_ceiling_link_refused_by_name_under_tensor_parallel():
    with pytest.raises(CeilingError, match="link_gbps not in calibration; run calibrate"):
        floors("llama-3.1-8b.json", ceilings=parse_calibration(machine_without("link_gbps")), tp=2)


def test_ceiling_link_not_needed_on_one_rank():
    assert floors("llama-3.1-8b.json", ceilings=parse_calibration(machine_without("link_gbps"))).link_ms == 0.0


def test_ceiling_dispatch_refused_by_name_when_dispatches_given():
    with pytest.raises(CeilingError, match="dispatch_us not in calibration; run calibrate"):
        floors("llama-3.1-8b.json", ceilings=parse_calibration(machine_without("dispatch_us")), dispatches=10)


def test_ceiling_unknown_calibration_key_refused():
    with pytest.raises(CeilingError, match="calibration key 'stream_gb' is not known"):
        parse_calibration({"calibration": {"stream_gb": {}}})


def test_ceiling_host_to_device_refused_by_name_when_the_model_gathers_from_host():
    with pytest.raises(CeilingError, match="host_to_device_gbps not in calibration; run calibrate"):
        floors(FLASH_NEXT, ceilings=parse_calibration(machine_without("host_to_device_gbps")))


def test_ceiling_host_to_device_not_needed_without_a_host_side_component():
    llama = floors("llama-3.1-8b.json", ceilings=parse_calibration(machine_without("host_to_device_gbps")))
    assert llama.host_ms == 0.0


def test_ceiling_result_reports_provenance_of_values_used():
    assert floors("llama-3.1-8b.json").ceilings["stream_gbps"].method == "fixture: invented"


# --- R6: hand-computed oracles ---

def test_oracle_dense_decode_b1_bytes_are_all_weights_plus_kv():
    # Llama-3.1-8B, B=1, L=4096. Every weight except the embedding table, which a token reads one row of:
    # 8,030,261,248 - 128,256 * 4,096 = 7,504,924,672, + 4,096 (the row) = 7,504,928,768 params * 2 bytes
    # = 15,009,857,536. KV: 2 (K, V) * 8 kv heads * 128 head_dim * 4,096 tokens * 32 layers * 2 bytes
    # = 536,870,912. Total 15,546,728,448.
    f = floors("llama-3.1-8b.json")
    assert sum(f.weight_bytes.values()) + sum(f.cache_bytes.values()) == 15_546_728_448


def test_oracle_moe_decode_b1_reads_active_weights():
    # Mixtral-8x7B, B=1, L=1: one token touches k=2 of 8 experts. Per layer: attention 2 * 4,096 * 4,096
    # + 2 * 4,096 * 1,024 = 41,943,040, norms 2 * 4,096 = 8,192, router 8 * 4,096 = 32,768, 2 experts
    # * 3 * 4,096 * 14,336 = 352,321,536 -> 394,305,536 * 32 layers = 12,617,777,152. Head 32,000 * 4,096
    # + final norm 4,096 = 131,076,096. Embedding row 4,096. 12,748,857,344 params * 2 = 25,497,714,688 bytes.
    f = floors("mixtral-8x7b.json", context=1)
    assert sum(f.weight_bytes.values()) == 25_497_714_688


def test_oracle_moe_batch_reads_distinct_expert_formula():
    # Mixtral B=4: 8 * (1 - (6/8)^4) = 8 * (1 - 0.31640625) = 5.46875 experts per layer;
    # 5.46875 * 3 * 4,096 * 14,336 = 963,379,200 params * 32 layers * 2 bytes = 61,656,268,800
    assert floors("mixtral-8x7b.json", batch=4, context=1).weight_bytes["experts"] == pytest.approx(
        61_656_268_800, rel=1e-12)


def test_oracle_moe_large_batch_approaches_all_expert_bytes():
    # Qwen3-30B-A3B B=1024: 128 * (1 - (120/128)^1024), and 0.9375^1024 ~ 2e-29, so every expert:
    # 48 layers * 128 experts * 3 * 2,048 * 768 = 28,991,029,248 params * 2 bytes = 57,982,058,496
    assert floors("qwen3-30b-a3b.json", batch=1024, context=1).weight_bytes["experts"] == pytest.approx(
        57_982_058_496, rel=1e-12)


def test_oracle_sliding_window_kv_stops_growing_past_the_window():
    # Gemma-3 27B at L=32,768: the 52 sliding layers hold only the 1,024-token window:
    # 2 * 16 kv heads * 128 * 1,024 * 52 * 2 bytes = 436,207,616
    assert floors("gemma-3-27b-it.json", context=32768).cache_bytes["sliding"] == 436_207_616


def test_oracle_full_attention_kv_grows_with_context():
    # the same model's 10 full layers at L=32,768: 2 * 16 * 128 * 32,768 * 10 * 2 bytes = 2,684,354,560
    assert floors("gemma-3-27b-it.json", context=32768).cache_bytes["full"] == 2_684_354_560


def test_oracle_mla_kv_is_latent_plus_rope_key_per_token():
    # DeepSeek-V3 L=4,096: (kv_lora_rank 512 + qk_rope_head_dim 64) * 4,096 * 61 layers * 2 bytes = 287,834,112
    assert floors("deepseek-v3.json").cache_bytes["mla"] == 287_834_112


def test_oracle_linear_attention_state_does_not_grow_with_context():
    # Qwen3.8-27B at L=1,000,000: each of 48 linear layers keeps 48 value heads * 128 * 128 = 786,432 state
    # elements + conv tail (2 * 16 * 128 + 48 * 128) * (4 - 1) = 30,720 -> 817,152, read and written back:
    # 2 * 817,152 * 48 layers * 2 bytes = 156,893,184
    assert floors("qwen3.8-27b.json", context=1_000_000).cache_bytes["linear"] == 156_893_184


def test_oracle_doubling_tp_halves_per_rank_weight_bytes():
    # 15,009,857,536 / 2
    assert sum(floors("llama-3.1-8b.json", tp=2).weight_bytes.values()) == 7_504_928_768


def test_oracle_tp_allreduce_link_bytes():
    # Llama TP=2, one token: 32 layers * 2 allreduces * 2 * (2 - 1) / 2 * (4,096 * 2 bytes) = 524,288
    assert floors("llama-3.1-8b.json", tp=2).link_bytes == 524_288


def test_oracle_decode_attention_flops():
    # Llama L=4,096: 4 * 32 heads * 128 head_dim * 4,096 keys * 32 layers = 2,147,483,648
    assert floors("llama-3.1-8b.json").attention_flops == 2_147_483_648


def test_oracle_causal_keys_seen_by_a_prefill_chunk():
    # positions 1..10 see 1 + 2 + ... + 10 = 55 keys
    assert keys_seen(context=10, chunk=10, window=None) == 55


def test_oracle_windowed_keys_seen_by_a_prefill_chunk():
    # window 4, positions 1..10: 1 + 2 + 3 + 4 + 6 * 4 = 34
    assert keys_seen(context=10, chunk=10, window=4) == 34


def test_oracle_dispatch_floor_is_count_times_fixed_cost():
    # 1,000 * 5 us = 5 ms
    assert floors("llama-3.1-8b.json", dispatches=1000).dispatch_ms == 5.0


def test_oracle_graph_replay_uses_its_own_dispatch_cost():
    # 1,000 * 2 us = 2 ms
    assert floors("llama-3.1-8b.json", dispatches=1000, graph=True).dispatch_ms == 2.0


def test_oracle_floor_over_measured_step():
    # floor = memory: (15,009,857,536 + 536,870,912) / 500e9 = 31.093456896 ms; / 40 ms = 0.7773364224
    assert floors("llama-3.1-8b.json", step_ms=40.0).floor_over_measured == pytest.approx(0.7773364224, rel=1e-12)


# --- R6 for Qwen3.8-Flash-Next: hyper-connections, indexer, n-gram table (hand-computed from its config) ---

def test_oracle_hyper_hybrid_decode_b1_reads_every_card_weight_but_the_unrouted_experts():
    # B=1, L=4,096, per class in params. attention: 36 linear layers * 57,958,624 (fused qkv 2,560 * 10,240,
    # gate 2,560 * 6,144, decay and strength 2 * 2,560 * 48, conv 10,240 * 4, 96 + 128 constants and norm, out
    # 6,144 * 2,560) + 12 full * 49,807,872 (q 2,560 * 12,288, k and v 2 * 2,560 * 512, o 6,144 * 2,560, norms
    # 512) = 2,684,204,928. dense_mlp: 48 shared experts * 3 * 2,560 * 640 = 235,929,600. router: 48 *
    # (512 * 2,560 + shared gate 2,560) = 63,037,440. experts: 48 * 10 * 4,915,200 = 2,359,296,000. embedding row
    # 2,560. head 248,320 * 2,560 = 635,699,200 (no final norm). hyper_connections: 96 * 6,604,800 + mixer
    # 6,563,840 = 640,624,640. indexer: 12 * 1,638,656 = 19,663,872. ple: 10,240 * 2,560 + 2,560 * 2,560
    # + 3 * 10,240 + 10,240 * 4 = 32,839,680. Sum 6,671,297,920 params * 2 bytes = 13,342,595,840
    assert sum(floors(FLASH_NEXT).weight_bytes.values()) == 13_342_595_840


def test_oracle_doubling_tp_halves_only_the_sharded_classes():
    # of the 6,671,297,920 params above, router + hyper_connections + indexer + ple = 756,165,632 stay whole:
    # (5,915,132,288 / 2 + 756,165,632) * 2 bytes = 7,427,463,552
    assert sum(floors(FLASH_NEXT, tp=2).weight_bytes.values()) == 7_427_463_552


def test_oracle_hyper_connection_bytes_per_rank_at_tp1():
    # 640,624,640 params * 2 bytes
    assert floors(FLASH_NEXT).weight_bytes["hyper_connections"] == 1_281_249_280


def test_oracle_hyper_connection_bytes_per_rank_are_the_same_at_tp2():
    assert floors(FLASH_NEXT, tp=2).weight_bytes["hyper_connections"] == 1_281_249_280


def test_oracle_router_bytes_are_not_split_by_tp():
    # Mixtral TP=2: 32 layers * 8 experts * 4,096 * 2 bytes = 2,097,152 on each rank
    assert floors("mixtral-8x7b.json", tp=2).weight_bytes["router"] == 2_097_152


def test_oracle_indexed_kv_is_dense_up_to_2051_tokens():
    # budget 2,048 + compress ratio 4 - 1 = 2,051 keys all read: 2 (K, V) * 2 kv heads * 256 * 2,051 * 12 full
    # layers * 2 bytes = 50,405,376
    assert floors(FLASH_NEXT, context=2051).cache_bytes["full"] == 50_405_376


def test_oracle_indexed_kv_stops_growing_past_2051_tokens():
    # L=1,000,000: the best 512 blocks of 4 and no tail (1,000,000 % 4 = 0) = 2,048 keys:
    # 2 * 2 * 256 * 2,048 * 12 * 2 bytes = 50,331,648
    assert floors(FLASH_NEXT, context=1_000_000).cache_bytes["full"] == 50_331_648


def test_oracle_block_key_bytes_keep_growing_with_context():
    # L=1,000,000: 250,000 block keys * 128 * 2 bytes (16-bit whatever the KV bits) * 12 layers = 768,000,000
    assert floors(FLASH_NEXT, context=1_000_000).cache_bytes["block_keys"] == 768_000_000


def test_oracle_block_keys_are_whole_on_every_rank():
    # the same 768,000,000 at TP=2
    assert floors(FLASH_NEXT, context=1_000_000, tp=2).cache_bytes["block_keys"] == 768_000_000


def test_oracle_indexed_prefill_chunk_reads_the_last_querys_selection():
    # prefill of 4,096 tokens: the stated lower bound is the last query's 2,048 keys, as at decode: 50,331,648
    assert floors(FLASH_NEXT, phase="prefill", chunk=4096).cache_bytes["full"] == 50_331_648


def test_oracle_indexer_scoring_flops_at_decode():
    # L=4,096: 1,024 complete blocks * 2 * 4 heads * 128 * 12 layers = 12,582,912
    assert floors(FLASH_NEXT).indexer_flops == 12_582_912


def test_oracle_indexed_attention_flops_stop_growing_past_the_bound():
    # L=1,000,000: full 4 * 24 heads * 256 * 2,048 keys * 12 = 603,979,776; linear 6 * 48 * 128 * 128 * 36
    # = 169,869,312. Total 773,849,088
    assert floors(FLASH_NEXT, context=1_000_000).attention_flops == 773_849_088


def test_oracle_indexed_keys_seen_by_a_prefill_chunk():
    # budget 8, ratio 4, so dense up to 11 keys: positions 1..11 see 66; 12, 13, 14 see 8 + their tails
    # 0, 1, 2 -> 66 + 27 = 93
    assert indexed_keys_seen(context=14, chunk=14, indexer=Indexer(1, 1, 1, budget=8, compress_ratio=4)) == 93


def test_oracle_blocks_scored_by_a_prefill_chunk():
    # ratio 4, positions 1..10 score 0, 0, 0, 1, 1, 1, 1, 2, 2, 2 complete blocks = 10
    assert blocks_scored(context=10, chunk=10, ratio=4) == 10


def test_oracle_ngram_host_bytes_per_token():
    # 16 rows of 2,560 / 16 = 160 elements * 2 bytes = 5,120
    assert floors(FLASH_NEXT).host_bytes == 5_120


def test_oracle_ngram_host_floor_uses_host_to_device_ceiling():
    # 5,120 bytes / 20e9 B/s = 0.000256 ms
    assert floors(FLASH_NEXT).host_ms == pytest.approx(0.000256, rel=1e-12)


# --- positive and negative controls on the bits input ---

def test_control_expert_bits_change_moe_bytes():
    # Mixtral B=1 experts at 4 bits: 2 * 3 * 4,096 * 14,336 * 32 layers * 0.5 bytes = 5,637,144,576
    assert floors("mixtral-8x7b.json", bits={"experts": 4}, context=1).weight_bytes["experts"] == 5_637_144_576


def test_control_ngram_bits_change_host_bytes():
    # 16 * 160 * 1 byte
    assert floors(FLASH_NEXT, bits={"ngram": 8}).host_bytes == 2_560


def test_control_expert_bits_do_not_change_dense_bytes():
    # Llama has no routed experts: the dense oracle's 15,009,857,536 either way
    assert sum(floors("llama-3.1-8b.json", bits={"experts": 4}).weight_bytes.values()) == 15_009_857_536


# --- bound and workload checks ---

def test_decode_one_sequence_is_memory_bound():
    assert floors("llama-3.1-8b.json").bound == "memory"


def test_prefill_long_chunk_is_compute_bound():
    assert floors("llama-3.1-8b.json", phase="prefill", chunk=4096).bound == "compute"


def test_uniform_routing_is_stated_as_an_assumption():
    assert any("uniform" in a for a in floors("mixtral-8x7b.json").assumptions)


def test_decode_with_more_than_one_new_token_refused():
    with pytest.raises(WorkloadError, match="decode takes one new token per sequence"):
        floors("llama-3.1-8b.json", chunk=2)


def test_unknown_tensor_class_in_bits_refused():
    with pytest.raises(WorkloadError, match="unknown tensor class 'mlp'"):
        floors("llama-3.1-8b.json", bits={"mlp": 4})


# --- CLI and wrapper ---

def cli_args(*extra: str) -> list[str]:
    return ["--config", str(CONFIGS / "llama-3.1-8b.json"), "--machine", str(MACHINES / "machine.json"),
            "--phase", "decode", "--batch", "1", "--context", "4096", "--compute-dtype", "fp16", *extra]


def test_cli_prints_floor_and_bound(capsys):
    assert main(cli_args()) == 0
    assert "floor 31.093 ms, memory-bound" in capsys.readouterr().out


def test_cli_prints_the_hyper_connection_indexer_and_host_components(capsys):
    args = cli_args()
    args[1] = str(CONFIGS / FLASH_NEXT)
    assert main(args) == 0
    out = capsys.readouterr().out
    assert "hyper_connections 1.281 GB" in out and "block_keys 3.146 MB" in out
    assert "12.583 MFLOP" in out and "5.120 kB" in out


def test_cli_json_carries_floors(capsys):
    main(cli_args("--json"))
    assert json.loads(capsys.readouterr().out)["floors"]["bound"] == "memory"


def test_cli_has_no_model_default():
    with pytest.raises(SystemExit):
        main(["--machine", str(MACHINES / "machine.json"), "--phase", "decode", "--batch", "1",
              "--context", "1", "--compute-dtype", "fp16"])


def test_cli_has_no_machine_default():
    with pytest.raises(SystemExit):
        main(["--config", str(CONFIGS / "llama-3.1-8b.json"), "--phase", "decode", "--batch", "1",
              "--context", "1", "--compute-dtype", "fp16"])


def test_cli_refusal_exits_nonzero_naming_the_missing_ceiling(capsys):
    args = cli_args()
    args[3] = str(MACHINES / "datasheet-only.json")
    assert main(args) == 2
    assert "stream_gbps not in calibration" in capsys.readouterr().err


def test_wrapper_runs_the_cli_with_gpu_lab_python():
    env = {**os.environ, "GPU_LAB_PYTHON": sys.executable}
    done = subprocess.run([str(ROOT / "bin" / "sol-model"), *cli_args()], env=env, capture_output=True, text=True,
                          timeout=60, cwd=CONFIGS)
    assert "memory-bound" in done.stdout
