"""Qwen4 and Qwen4Exp: per-layer n-gram embedding tables, looked up from host memory."""

import re

from hf_mem._families._family import Family

FAMILY = Family(
    gguf=("qwen4exp",),
    model_types=("qwen4_moe", "qwen4_moe_text", "qwen4_exp", "qwen4_exp_text"),
    llama_cpp_host=re.compile(r"^per_layer_token_embd\."),
    # vLLM pins them in host memory (`EngramConfig.cpu_offload`, on by default)
    vllm_host=re.compile(r"\.ngram_embedding\.shard_\d+\.weight$"),
)
