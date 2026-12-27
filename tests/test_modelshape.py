"""modelshape: config.json -> ModelShape for every fixture family, and refusal of what it does not understand.

Fixtures are the real public config.json files, byte-identical to upstream (git blob ids in sol/NOTES.md), and
qwen4exp-mini.json, the config of radiance's local 8-layer test checkpoint.
Exact parameter counts come from the Hugging Face model API (https://huggingface.co/api/models/<id>, field
safetensors.parameters, read 2026-11-17) unless a comment says otherwise. R3 allows 0.5%; every family here is
exact, so the tests assert equality and any counting-rule change has to be deliberate.
"""
import json
from pathlib import Path

import pytest

from gpu_lab.modelshape import (DenseMLP, MoE, ShapeError, active_params, embedding_params, hyper_params, indexer_params,
                        load_shape, mtp_params, parse_config, total_params)

CONFIGS = Path(__file__).resolve().parent / "fixtures" / "configs"


def config(name: str) -> dict:
    return json.loads((CONFIGS / name).read_text(encoding="utf-8"))


def shape(name: str):
    return load_shape(CONFIGS / name)


# --- R3: parameter counts against exact published numbers ---

def test_llama_3_1_8b_param_count_matches_hf_api():
    # meta-llama/Llama-3.1-8B (gated; config from NousResearch/Meta-Llama-3.1-8B, same blob): BF16 8,030,261,248
    assert total_params(shape("llama-3.1-8b.json")) == 8_030_261_248


def test_mixtral_8x7b_param_count_matches_hf_api():
    # mistralai/Mixtral-8x7B-v0.1: BF16 46,702,792,704
    assert total_params(shape("mixtral-8x7b.json")) == 46_702_792_704


def test_deepseek_v3_param_count_with_mtp_matches_hf_api():
    # deepseek-ai/DeepSeek-V3: BF16 3,918,786,560 + F8_E4M3 680,571,043,840 + F32 15,104 = 684,489,845,504.
    # The API leaves out the F32 weight_scale_inv block scales (its F32 total is exactly the 59 x 256 routing
    # biases), so no scale adjustment. The checkpoint's MTP layer 61 stores its own copies of embed_tokens and
    # shared_head.head, which the model shares: 684,489,845,504 - 2 * 129,280 * 7,168 = 682,636,487,424.
    s = shape("deepseek-v3.json")
    assert total_params(s) + mtp_params(s) == 682_636_487_424


def test_deepseek_v3_main_model_matches_published_671b():
    # README_WEIGHTS.md in deepseek-ai/DeepSeek-V3: "Total parameters: 671B" for the main model, MTP excluded
    assert total_params(shape("deepseek-v3.json")) == pytest.approx(671e9, rel=0.005)


def test_qwen3_30b_a3b_param_count_matches_hf_api():
    # Qwen/Qwen3-30B-A3B: BF16 30,532,122,624
    assert total_params(shape("qwen3-30b-a3b.json")) == 30_532_122_624


def test_gemma_3_27b_text_param_count_matches_hf_api_minus_vision():
    # google/gemma-3-27b-it (gated; config from context-labs/google-gemma-3-27b-it, same blob): BF16
    # 27,432,406,640. Minus vision_tower.* 416,866,032 and multi_modal_projector.* 6,194,304, summed from the
    # checkpoint's 12 safetensors headers: 27,432,406,640 - 423,060,336 = 27,009,346,304
    assert total_params(shape("gemma-3-27b-it.json")) == 27_009_346_304


def test_qwen3_8_27b_hybrid_param_count_with_mtp_matches_checkpoint():
    # Qwen/Qwen3.8-27B: BF16 27,781,427,952, equal to a local model.safetensors.index.json total_size of
    # 55,562,855,904 bytes / 2 bytes per BF16 param. Minus model.visual.* 460,730,096 from the safetensors
    # headers: 27,781,427,952 - 460,730,096 = 27,320,697,856
    s = shape("qwen3.8-27b.json")
    assert total_params(s) + mtp_params(s) == 27_320_697_856


def test_qwen3_5_35b_a3b_moe_hybrid_param_count_with_mtp_matches_hf_api():
    # Qwen/Qwen3.5-35B-A3B: BF16 35,951,817,904 + F32 4,800 = 35,951,822,704. Minus model.visual.* 446,571,248
    # from the 14 safetensors headers: 35,951,822,704 - 446,571,248 = 35,505,251,456
    s = shape("qwen3.5-35b-a3b.json")
    assert total_params(s) + mtp_params(s) == 35_505_251_456


def test_qwen4exp_mini_param_count_with_mtp_matches_its_checkpoint():
    # radiance's 8-layer test checkpoint (models/rad/test/mini-qwen4exp/ckpt; its config.json is the fixture,
    # byte for byte): the model.safetensors header sums to 272,136,256 BF16 values plus 35 I64 n-gram hash
    # constants (3 multipliers, 16 head offsets, 16 head vocabulary sizes), which are not weights
    s = shape("qwen4exp-mini.json")
    assert total_params(s) + mtp_params(s) == 272_136_256


def test_qwen3_8_flash_next_param_count_with_mtp_matches_hf_api_minus_vision():
    # Qwen/Qwen3.8-Flash-Next (revision 812d96e1): BF16 179,999,981,424 + I64 35 (the n-gram hash constants, not
    # weights). Minus model.visual.* 448,931,056 summed from its 131 safetensors headers: 179,551,050,368. The
    # local EXL3 headers give the same text count; sol/NOTES.md explains why their vision tower is larger
    s = shape("qwen3.8-flash-next.json")
    assert total_params(s) + mtp_params(s) == 179_551_050_368


# --- MTP is counted separately ---

def test_qwen3_8_27b_mtp_params_match_checkpoint_mtp_tensors():
    # sum of the mtp.* tensor shapes in the Qwen3.8-27B safetensors headers
    assert mtp_params(shape("qwen3.8-27b.json")) == 424_699_392


def test_qwen3_8_flash_next_mtp_params_match_checkpoint_mtp_tensors():
    # sum of the mtp.* tensor shapes in the Qwen3.8-Flash-Next safetensors headers (the EXL3 ones agree):
    # layer 51,446,528 attention + indexer, 2,522,810,880 MoE, 13,209,600 two connections; glue fc_hidden and
    # fc_embedding 2 * 2,560^2, norms 10,240 + 2,560, mixer 6,563,840
    assert mtp_params(shape("qwen3.8-flash-next.json")) == 2_607_150_848


def test_deepseek_v3_mtp_params_exclude_shared_embedding_and_head():
    # layer 61: MLA 187,107,328 + 2 norms 14,336 + MoE 11,320,164,608; plus eh_proj 2 * 7,168 * 7,168
    # = 102,760,448 and enorm, hnorm, shared_head.norm 3 * 7,168 = 21,504 -> 11,610,068,224
    assert mtp_params(shape("deepseek-v3.json")) == 11_610_068_224


# --- active parameters where a published number exists ---

def test_deepseek_v3_active_params_match_published_36_6b():
    # README_WEIGHTS.md: "Activation parameters: 36.6B (including 0.9B for the output Head)": the input
    # embedding is out, the head is in, which is how active_params counts
    assert active_params(shape("deepseek-v3.json")) == pytest.approx(36.6e9, rel=0.005)


def test_qwen3_30b_a3b_active_params_agree_with_published_3_3b_as_truncated():
    # The model card says "3.3B activated" and counts the embedding table (without it the count is 3.04B).
    # Ours is 3,353,032,704: "3.3B" only if Qwen truncates to two digits (it would round to 3.4B), so the
    # 0.5% check cannot apply to this figure; this asserts the truncation interval instead.
    s = shape("qwen3-30b-a3b.json")
    assert 3.3e9 <= active_params(s) + embedding_params(s) < 3.4e9


# --- layer structure ---

def test_gemma_3_has_five_sliding_layers_per_full_one():
    kinds = [layer.attention.kind for layer in shape("gemma-3-27b-it.json").layers]
    assert kinds[:12] == ["sliding"] * 5 + ["full"] + ["sliding"] * 5 + ["full"]


def test_gemma_3_sliding_window_is_1024():
    assert shape("gemma-3-27b-it.json").layers[0].attention.window == 1024


def test_gemma_3_records_family_defaults_it_filled_in():
    assert shape("gemma-3-27b-it.json").assumed == (
        "vocab_size=262208 (absent from config.json; the gemma3_text config class default)",
        "tie_word_embeddings=True (absent from config.json; the gemma3_text config class default)",
        "attention_bias=False (absent from config.json; the gemma3_text config class default)",
        "sliding_window_pattern=6 (absent from config.json; the gemma3_text config class default)",
    )


def test_multimodal_wrapper_marks_vision_tower_as_not_counted():
    assert shape("gemma-3-27b-it.json").vision_tower is True


def test_deepseek_v3_first_three_layers_are_dense():
    mlps = [type(layer.mlp) for layer in shape("deepseek-v3.json").layers[:4]]
    assert mlps == [DenseMLP, DenseMLP, DenseMLP, MoE]


def test_deepseek_v3_shared_expert_and_router_bias():
    moe = shape("deepseek-v3.json").layers[3].mlp
    assert (moe.n_experts, moe.top_k, moe.shared_intermediate, moe.router_bias) == (256, 8, 2048, True)


def test_deepseek_v3_attention_is_mla_with_published_ranks():
    a = shape("deepseek-v3.json").layers[0].attention
    assert (a.kind, a.q_lora_rank, a.kv_lora_rank, a.qk_rope_head_dim) == ("mla", 1536, 512, 64)


def test_qwen3_8_hybrid_has_three_linear_layers_per_full_one():
    kinds = [layer.attention.kind for layer in shape("qwen3.8-27b.json").layers[:8]]
    assert kinds == ["linear", "linear", "linear", "full"] * 2


def test_flash_next_layer_hyper_connections_match_checkpoint_tensors():
    # attn_ and mlp_hyper_connection of layer 0 in the headers: 2 * (hc_norm 10,240 + input_mix_weight_down and
    # _up 2 * 320 * 10,240 + block_inject 4 * 10,240) = 13,209,600
    s = shape("qwen3.8-flash-next.json")
    assert hyper_params(s.layers[0], s.hidden_size) == 13_209_600


def test_flash_next_indexer_matches_checkpoint_tensors():
    # layer 3's self_attn.indexer in the headers: index_qk_proj 640 * 2,560 + q_ and k_layernorm 2 * 128
    s = shape("qwen3.8-flash-next.json")
    assert indexer_params(s.layers[3].indexer, s.hidden_size) == 1_638_656


def test_flash_next_indexer_sits_on_full_attention_layers_only():
    flags = [layer.indexer is not None for layer in shape("qwen3.8-flash-next.json").layers[:8]]
    assert flags == [False, False, False, True] * 2


def test_flash_next_ngram_embedding_sits_on_one_indexed_layer_2():
    assert [i for i, layer in enumerate(shape("qwen3.8-flash-next.json").layers) if layer.ngram] == [1]


def test_flash_next_ngram_table_rows_match_checkpoint_shards():
    # 128 shards of 2,500,012 rows in the headers; the 16 primes from 20,000,000 up, padded to a multiple of 128
    assert shape("qwen3.8-flash-next.json").layers[1].ngram.table_rows == 320_001_536


def test_qwen4exp_mini_ngram_table_rows_match_checkpoint_shards():
    # 128 shards of 132 rows; the primes 1,009 .. 1,097 sum to 16,826, padded to 16,896
    assert shape("qwen4exp-mini.json").layers[1].ngram.table_rows == 16_896


def test_flash_next_records_the_output_gate_it_assumed():
    assert shape("qwen3.8-flash-next.json").assumed == (
        "attn_output_gate=True (absent from config.json; the checkpoint's q_proj is "
        "2 * num_attention_heads * head_dim rows)",)


def test_mixtral_every_layer_routes_top_2_of_8():
    mlps = {(layer.mlp.n_experts, layer.mlp.top_k) for layer in shape("mixtral-8x7b.json").layers}
    assert mlps == {(8, 2)}


def test_llama_head_dim_derived_from_hidden_and_heads_is_recorded():
    assert shape("llama-3.1-8b.json").assumed == (
        "head_dim=128 (absent from config.json; the config class derives hidden_size // num_attention_heads)",)


# --- R4: refusals name what they refuse ---

def test_refuse_unknown_key_naming_key_and_model_type():
    c = config("llama-3.1-8b.json")
    c["hc_count"] = 4
    with pytest.raises(ShapeError, match=r"config key 'hc_count' \(model_type llama\) is not understood"):
        parse_config(c)


def test_refuse_unknown_key_inside_text_config():
    c = config("qwen3.8-27b.json")
    c["text_config"]["ple_layer_ids"] = [2]
    with pytest.raises(ShapeError, match=r"'ple_layer_ids' \(model_type qwen3_5_text\)"):
        parse_config(c)


def test_refuse_unknown_wrapper_key():
    c = config("gemma-3-27b-it.json")
    c["audio_config"] = {}
    with pytest.raises(ShapeError, match=r"'audio_config' \(model_type gemma3\)"):
        parse_config(c)


def test_refuse_unsupported_architecture_naming_model_type():
    c = config("llama-3.1-8b.json")
    c["model_type"] = "made_up_arch"
    with pytest.raises(ShapeError, match="unsupported architecture: model_type 'made_up_arch'"):
        parse_config(c)


def test_refuse_unknown_key_in_qwen4_exp_text():
    c = config("qwen3.8-flash-next.json")
    c["text_config"]["hc_dynamic"] = True
    with pytest.raises(ShapeError, match=r"'hc_dynamic' \(model_type qwen4_exp_text\)"):
        parse_config(c)


def test_refuse_unknown_key_inside_the_mtp_block():
    c = config("qwen3.8-flash-next.json")
    c["text_config"]["mtp"]["fc_bias"] = True
    with pytest.raises(ShapeError, match=r"'fc_bias' \(model_type qwen4_exp_text mtp\)"):
        parse_config(c)


def test_refuse_mtp_block_that_disagrees_with_mtp_num_hidden_layers():
    c = config("qwen3.8-flash-next.json")
    c["text_config"]["mtp"]["num_hidden_layers"] = 2
    with pytest.raises(ShapeError, match="only an mtp block of 1 full_attention layers"):
        parse_config(c)


def test_refuse_missing_indexer_key_naming_it():
    c = config("qwen3.8-flash-next.json")
    del c["text_config"]["indexer_budget"]
    with pytest.raises(ShapeError, match="qwen4_exp_text: config.json has no 'indexer_budget'"):
        parse_config(c)


def test_refuse_indexer_kv_heads_other_than_one():
    c = config("qwen3.8-flash-next.json")
    c["text_config"]["indexer_kv_heads"] = 2
    with pytest.raises(ShapeError, match="indexer_kv_heads = 2 is not implemented"):
        parse_config(c)


def test_refuse_indexer_budget_that_is_not_whole_blocks():
    c = config("qwen3.8-flash-next.json")
    c["text_config"]["indexer_budget"] = 2050
    with pytest.raises(ShapeError, match="indexer_budget 2050 is not a whole number"):
        parse_config(c)


def test_refuse_more_than_one_ple_layer():
    c = config("qwen3.8-flash-next.json")
    c["text_config"]["ple_layer_ids"] = [2, 3]
    with pytest.raises(ShapeError, match=r"ple_layer_ids = \[2, 3\] is not implemented"):
        parse_config(c)


def test_refuse_missing_shape_key_naming_it():
    c = config("llama-3.1-8b.json")
    del c["vocab_size"]
    with pytest.raises(ShapeError, match="llama: config.json has no 'vocab_size'"):
        parse_config(c)


def test_refuse_unimplemented_switch_naming_it():
    c = config("llama-3.1-8b.json")
    c["attention_bias"] = True
    with pytest.raises(ShapeError, match="'attention_bias' = true is not implemented"):
        parse_config(c)


def test_refuse_non_language_model_head():
    c = config("llama-3.1-8b.json")
    c["architectures"] = ["LlamaForSequenceClassification"]
    with pytest.raises(ShapeError, match="only a language-model head is implemented"):
        parse_config(c)


def test_refuse_layer_types_that_disagree_with_full_attention_interval():
    c = config("qwen3.8-27b.json")
    c["text_config"]["layer_types"][0] = "full_attention"
    with pytest.raises(ShapeError, match="layer_types disagrees with full_attention_interval 4"):
        parse_config(c)


def test_refuse_tied_embeddings_that_differ_between_wrapper_and_text_config():
    c = config("qwen3.8-27b.json")
    c["tie_word_embeddings"] = True
    with pytest.raises(ShapeError, match="tie_word_embeddings differs"):
        parse_config(c)


# --- families added 2026-12: Mistral, Gemma 4, Qwen4 MoE, Ling (bailing_moe) ---
# Fixtures are the repos' config.json at the revision noted, byte for byte. Counts are safetensors.parameters from
# https://huggingface.co/api/models/<id>?expand[]=safetensors (read 2026-12-07); every one was also checked against
# the sum of the checkpoint's safetensors header shapes, which agree. "Text only" subtracts the named non-language
# tensors, summed from the same headers.

def test_mistral_7b_v0_3_param_count_matches_hf_api():
    # mistralai/Mistral-7B-v0.3 (caa1feb0): BF16 7,248,023,552; embedding and untied lm_head included
    assert total_params(shape("mistral-7b-v0.3.json")) == 7_248_023_552


def test_mistral_sliding_window_applies_to_every_layer():
    # Mistral-7B-v0.1 sets sliding_window 4096; v0.3 sets null (full attention)
    c = config("mistral-7b-v0.3.json")
    assert {layer.attention.window for layer in parse_config(c).layers} == {None}
    c["sliding_window"] = 4096
    assert {layer.attention.window for layer in parse_config(c).layers} == {4096}


def test_mistral_refuses_a_bias_switch_its_config_class_does_not_have():
    c = config("mistral-7b-v0.3.json")
    c["attention_bias"] = False
    with pytest.raises(ShapeError, match=r"'attention_bias' \(model_type mistral\)"):
        parse_config(c)


def test_gemma_4_31b_text_param_count_matches_hf_api_minus_vision():
    # google/gemma-4-31B-it (842da379): BF16 31,273,088,876. Minus model.vision_tower.* 569,550,384 and
    # model.embed_vision.* 6,193,152: 30,697,345,340 (the model card's "30.7B"). Embedding included, head tied.
    # Each of the 60 layers stores a 1-element layer_scalar, which is counted.
    assert total_params(shape("gemma-4-31b-it.json")) == 30_697_345_340


def test_gemma_4_26b_a4b_text_param_count_matches_hf_api_minus_vision():
    # google/gemma-4-26B-A4B-it (4d7ae498): BF16 25,805,936,206. Minus model.vision_tower.* 569,550,384 and
    # model.embed_vision.* 3,244,032: 25,233,141,790 (the model card's "25.2B")
    assert total_params(shape("gemma-4-26b-a4b-it.json")) == 25_233_141_790


def test_gemma_4_26b_a4b_active_params_round_to_published_3_8b():
    # model card: "Active Parameters 3.8B"; ours counts the (tied) head once and is 3,822,530,590, which is 3.8B
    # to the card's one decimal but 0.6% off, so this asserts the rounding interval
    assert 3.75e9 <= active_params(shape("gemma-4-26b-a4b-it.json")) < 3.85e9


def test_gemma_4_full_layers_read_values_from_k_proj_with_global_heads():
    # layer 5 of the 31B headers: q_proj 16,384 x 5,376 (32 x 512), k_proj 2,048 x 5,376 (4 x 512), no v_proj
    s = shape("gemma-4-31b-it.json")
    sliding, full = s.layers[0].attention, s.layers[5].attention
    assert (sliding.kind, sliding.window, sliding.n_kv_heads, sliding.head_dim, sliding.k_eq_v) == (
        "sliding", 1024, 16, 256, False)
    assert (full.kind, full.n_kv_heads, full.head_dim, full.k_eq_v) == ("full", 4, 512, True)
    assert [layer.attention.kind for layer in s.layers[:12]] == (["sliding"] * 5 + ["full"]) * 2


def test_gemma_4_moe_runs_beside_the_dense_mlp_with_a_scaled_router():
    # layer 0 of the 26B-A4B headers: mlp.* 2,112 wide, experts 128 x 704, router proj + scale + per_expert_scale,
    # seven hidden-sized norms
    layer = shape("gemma-4-26b-a4b-it.json").layers[0]
    moe = layer.mlp
    assert (moe.n_experts, moe.top_k, moe.expert_intermediate, moe.shared_intermediate, moe.router_scales,
            layer.n_norms, layer.scalars) == (128, 8, 704, 2112, True, 7, 1)


def test_gemma_4_refuses_per_layer_inputs():
    # the E2B / E4B layout (per-layer embeddings, kv-shared layers) is not implemented
    c = config("gemma-4-31b-it.json")
    c["text_config"]["hidden_size_per_layer_input"] = 256
    with pytest.raises(ShapeError, match="per-layer inputs"):
        parse_config(c)


def test_gemma_4_refuses_an_audio_tower_but_not_a_null_one():
    c = config("gemma-4-31b-it.json")
    assert c["audio_config"] is None and parse_config(c).vision_tower is True
    c["audio_config"] = {"model_type": "gemma4_audio"}
    with pytest.raises(ShapeError, match=r"'audio_config' \(model_type gemma4\)"):
        parse_config(c)


def test_gemma_4_dense_refuses_an_moe_size_without_enable_moe_block():
    c = config("gemma-4-31b-it.json")
    c["text_config"]["num_experts"] = 128
    with pytest.raises(ShapeError, match=r"'num_experts' = 128 is not implemented \(only null\)"):
        parse_config(c)


def test_qwen4_35b_a3b_param_count_with_mtp_matches_hf_api_minus_vision():
    # Qwen/Qwen4-35B-A3B (e45bb952), model_type qwen4_moe: BF16 56,823,261,808 + I64 35 (n-gram hash constants,
    # not weights). Minus model.visual.* 446,571,248: 56,376,690,560
    s = shape("qwen4-35b-a3b.json")
    assert s.model_type == "qwen4_moe_text"
    assert total_params(s) + mtp_params(s) == 56_376_690_560


def test_qwen4_35b_a3b_mtp_params_match_checkpoint_mtp_tensors():
    # mtp.* in the headers: layers 846,023,424, fc_hidden and fc_embedding 2 * 4,194,304, mixer 4,202,496,
    # pre_fc_norm_hidden 8,192 and _embedding 2,048
    assert mtp_params(shape("qwen4-35b-a3b.json")) == 858_624_768


def test_qwen4_moe_parses_like_qwen4_exp():
    # the same layout under its release name: renaming the mini checkpoint's model_types changes nothing
    c = config("qwen4exp-mini.json")
    c["model_type"], c["text_config"]["model_type"] = "qwen4_moe", "qwen4_moe_text"
    s = parse_config(c)
    assert s.model_type == "qwen4_moe_text"
    assert total_params(s) + mtp_params(s) == 272_136_256


def test_refuse_unknown_key_in_qwen4_moe_text():
    c = config("qwen4-35b-a3b.json")
    c["text_config"]["hc_dynamic"] = True
    with pytest.raises(ShapeError, match=r"'hc_dynamic' \(model_type qwen4_moe_text\)"):
        parse_config(c)


def test_ling_mini_2_0_param_count_matches_hf_api():
    # inclusionAI/Ling-mini-2.0 (a810f641), BailingMoeV2: BF16 16,255,638,528 + F32 4,864 (the 19 MoE layers'
    # 256-entry expert_bias) = 16,255,643,392; embedding and untied lm_head included
    assert total_params(shape("ling-mini-2.0.json")) == 16_255_643_392


def test_ling_mini_2_0_non_embedding_active_params_match_published_789m():
    # model card: "1.4B are activated per input token (non-embedding 789M)": active less the head matrix
    s = shape("ling-mini-2.0.json")
    non_embedding = active_params(s) - embedding_params(s)
    assert non_embedding == pytest.approx(789e6, rel=0.005)
    assert active_params(s) + embedding_params(s) == pytest.approx(1.4e9, rel=0.05)


def test_ling_lite_1_5_param_count_matches_hf_api():
    # inclusionAI/Ling-lite-1.5-2507 (6656efdc), BailingMoe (V1): BF16 16,801,974,272
    assert total_params(shape("ling-lite-1.5-2507.json")) == 16_801_974_272


def test_ling_layouts_differ_in_qk_norm_router_bias_and_first_dense_layer():
    v2, v1 = shape("ling-mini-2.0.json").layers, shape("ling-lite-1.5-2507.json").layers
    assert (type(v2[0].mlp), v2[1].attention.qk_norm, v2[1].mlp.router_bias) == (DenseMLP, True, True)
    assert (type(v1[0].mlp), v1[0].attention.qk_norm, v1[0].mlp.router_bias) == (MoE, False, False)
    assert v1[0].mlp.shared_intermediate == 2 * 1408  # num_shared_experts * moe_intermediate_size


def test_bailing_moe_refuses_an_unverified_layout():
    c = config("ling-mini-2.0.json")
    c["architectures"] = ["BailingMoeV9ForCausalLM"]
    with pytest.raises(ShapeError, match="not one of the verified layouts"):
        parse_config(c)


def test_bailing_moe_refuses_an_ambiguous_shared_expert_size():
    c = config("ling-mini-2.0.json")
    c["moe_shared_expert_intermediate_size"] = 1024
    with pytest.raises(ShapeError, match="moe_shared_expert_intermediate_size 1024 differs"):
        parse_config(c)


def test_bailing_moe_v1_refuses_v2_keys():
    c = config("ling-lite-1.5-2507.json")
    c["use_qk_norm"] = True
    with pytest.raises(ShapeError, match=r"'use_qk_norm' \(model_type bailing_moe\)"):
        parse_config(c)
