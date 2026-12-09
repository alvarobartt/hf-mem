"""BitNet: the LM head reads `token_embd` in place, without a GPU copy."""

from hf_mem._families._family import Family

FAMILY = Family(gguf=("bitnet",), llama_cpp_head_copy=False)
