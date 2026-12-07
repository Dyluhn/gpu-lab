# Kernel-name fixtures

These are small classification fixtures: kernel names are recorded names, while
timestamps are synthetic equal-duration intervals. Each includes a short unknown
kernel so coverage is measured by duration rather than by a count of names.

The radiance fixture includes the audit's `r4d_gemm_fp8a8_kernel` and r4d GEMM and
all-reduce symbols recorded in the author's
[production kernel breakdown](https://github.com/davetha/r9700-lru-expert-cache#per-step-kernel-breakdown-baseline-vs-final).
The same breakdown records `wvSplitK_hf_sml_` and the full hipBLASLt `Cijk` name
used in the vLLM/ROCm fixture. Other vLLM names cover Triton, paged attention,
MoE routing, RCCL and memory transfer operations.

The llama.cpp HIP fixture uses the shared CUDA/HIP kernel names (`mul_mat_q`,
`flash_attn_ext`, `rms_norm_f32`) from
[ggml's CUDA backend](https://github.com/ggml-org/llama.cpp/tree/master/ggml/src/ggml-cuda).
The category patterns use operation names, without treating an engine prefix as
sufficient evidence of an operation class.
