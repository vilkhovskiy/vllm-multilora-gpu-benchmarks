#!/usr/bin/env bash
# Reference commands to reproduce the Multi-LoRA GPU benchmark suite on
# NVIDIA RTX PRO 6000 Blackwell 96 GB (sm_120) or compatible GPUs.
#
# This file is a documented reference recipe (not meant to be executed blindly
# end-to-end without local model/adapter paths).

set -euo pipefail

# Pinned container images used on 2026-12-20:
VLLM_DENSE_IMG="vllm/vllm-openai:v0.35.0@sha256:626d4b152473e627bf5e90e91e4e37a654e9e3701c27926e89acec55a6cc3c56"
VLLM_MOE_IMG="vllm/vllm-openai@sha256:edd92a635129b3a31b1594a7a29f607dd15dd2714e1b1af6061ccfdd2e4ff662"
SGLANG_IMG="lmsysorg/sglang:v1.0.1"

# ---------------------------------------------------------------------------
# 0. Preflight LoRA audit (pure Python, zero external dependencies)
# ---------------------------------------------------------------------------
# audit-lora-safetensors /path/to/lora_dir/adapter_model.safetensors

# ---------------------------------------------------------------------------
# 1. Exp 1: Dense Multi-LoRA Amdahl law (Qwen3.5-9B / Qwen3.8-27B, cold prefill)
# ---------------------------------------------------------------------------
# Start vLLM server (example: Qwen3.8-27B FP8 + FP8 KV + LoRA r=8):
# vllm serve Qwen/Qwen3.8-27B \
#   --dtype bfloat16 \
#   --quantization fp8 \
#   --kv-cache-dtype fp8 \
#   --gpu-memory-utilization 0.88 \
#   --max-model-len 4096 \
#   --max-num-seqs 128 \
#   --no-enable-prefix-caching \
#   --enable-lora --max-loras 4 --max-lora-rank 16 \
#   --lora-modules lora_trackD=/path/to/lora_trackD
#
# Live A/B first-token logprobs gate (confirms adapter is not a silent no-op):
# multilora-bench-worker logprobs_ab \
#   --base-url http://127.0.0.1:8000 \
#   --base-model Qwen/Qwen3.8-27B \
#   --lora-model lora_trackD \
#   --out ab_logprobs.json
#
# Throughput sweep (1024 input / 128 output tokens, cold prefill, --ignore-eos):
# vllm bench serve --backend openai --base-url http://127.0.0.1:8000 \
#   --model lora_trackD --tokenizer Qwen/Qwen3.8-27B \
#   --dataset-name random --random-input-len 1024 --random-output-len 128 \
#   --num-prompts 64 --max-concurrency 16 --ignore-eos --seed 42 \
#   --save-result --result-filename exp1_q27b_fp8_lora_c16.json

# ---------------------------------------------------------------------------
# 2. Exp 1B: Sparse MoE Qwen4-35B-A3B (ModelOpt NVFP4 vs FP8, CUDA Graphs vs eager)
# ---------------------------------------------------------------------------
# Start server inside $VLLM_MOE_IMG:
# vllm serve nvidia/Qwen4-35B-A3B-NVFP4 \
#   --dtype bfloat16 \
#   --kv-cache-dtype fp8 \
#   --gpu-memory-utilization 0.88 \
#   --max-model-len 4096 \
#   --max-num-seqs 128 \
#   --no-enable-prefix-caching
#
# Compare against Qwen/Qwen4-35B-A3B-FP8 with the same vllm bench serve command
# at C=1, C=16, and C=64 (add --enforce-eager to measure the eager baseline).

# ---------------------------------------------------------------------------
# 3. Exp 2: 4-Agent Packing (1x Multi-LoRA FP8 vs hardware MIG slices)
# ---------------------------------------------------------------------------
# Enable MIG on RTX PRO 6000 Server Edition:
# sudo nvidia-smi -mig 1
# sudo nvidia-smi mig -cgi 14,14,14,14 -C   # 4x 1g.24gb (23.62 GiB each) for 9B
# sudo nvidia-smi mig -cgi 5,5 -C           # 2x 2g.48gb (47.38 GiB each) for 27B
#
# Run balanced 4-agent client with per-port Prometheus metrics:
# multilora-bench-worker exp2_clean \
#   --mode multi_lora --label q9b_1x_fp8 --ports 8000 \
#   --model Qwen/Qwen3.5-9B --use-loras \
#   --concurrencies 1,4,8,16,32,64 --context-tokens 2048 \
#   --shared-prefix-tokens 1024 --num-episodes 64 --max-tokens 512 \
#   --hourly-usd 4.50 --out exp2_q9b_1x_fp8.json

# ---------------------------------------------------------------------------
# 4. Exp 3: Gated DeltaNet Prefix-Cache Isolation (same_adapter vs cross_adapter)
# ---------------------------------------------------------------------------
# multilora-bench-worker exp3_clean \
#   --label q9b_fp8_fp8kv --port 8000 --model Qwen/Qwen3.5-9B \
#   --kv-cache-dtype fp8 --lora-names lora_trackD,lora_trackC,lora_trackF,lora_trackG \
#   --contexts 4096,8192,16384,32768 --num-episodes 8 --concurrency 4 \
#   --out exp3_q9b_fp8.json

# ---------------------------------------------------------------------------
# 5. Exp 4: 32-Adapter Rotation & SGLang 1.0.1 in_proj_z Compatibility Check
# ---------------------------------------------------------------------------
# Benchmark 32-adapter rotation against a running vLLM 0.35.0 server:
# multilora-bench-worker exp4_clean \
#   --base-url http://127.0.0.1:8000 --engine vllm --label q9b_vllm_fp8_ml32 \
#   --max-loras 32 --models lora_0,lora_1,...,lora_31 \
#   --num-requests 128 --concurrency 16 --max-tokens 128 --hourly-usd 4.50 \
#   --out exp4_q9b_vllm_fp8_ml32.json
#
# Verify SGLang 1.0.1 startup failure on Qwen3.5 LoRAs targeting in_proj_z:
# python3 -m sglang.launch_server \
#   --model-path Qwen/Qwen3.5-9B \
#   --enable-lora --lora-backend csgmv \
#   --lora-paths lora_0=/path/to/q9b_lora_with_in_proj_z
# (Expected on SGLang 1.0.1: NotImplementedError: get_hidden_dim not implemented for in_proj_z)

# ---------------------------------------------------------------------------
# 6. Exp 5: Merged BF16 Control (enable_lora=False) for 5x temp=0 Determinism
# ---------------------------------------------------------------------------
# multilora-merge-lora --base Qwen/Qwen3.5-9B --adapter /path/to/lora_trackF --out /tmp/merged_trackF
# multilora-bench-worker exp5_clean \
#   --model /tmp/merged_trackF --dtype bfloat16 --quantization none --kv-cache-dtype auto \
#   --disable-lora --det-repeats 5 --det-n 24 --eval-pack /path/to/eval_pack.json \
#   --out exp5_merged_trackF.json

echo "See comments in scripts/reproduce_commands.sh for per-experiment reproduction commands."
