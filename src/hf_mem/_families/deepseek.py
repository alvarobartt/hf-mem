"""DeepSeek-V4.1: Engram embedding tables, looked up from host memory."""

import re

from hf_mem._families._family import Family

FAMILY = Family(
    gguf=("deepseek41",),
    model_types=("deepseek_v41", "deepseek_v41_text"),
    llama_cpp_host=re.compile(r"^per_layer_token_embd\."),
    # vLLM pins them in host memory (`EngramConfig.cpu_offload`, on by default)
    vllm_host=re.compile(
        r"(?:\.engram\.embed\.(?:weight|scale)|engram_tables\.\d+\.(?:weight|weight_scale_inv))$"
    ),
)
