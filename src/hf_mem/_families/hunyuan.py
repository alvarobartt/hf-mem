"""Hunyuan V4 Flash: per-layer token embeddings, in host memory."""

import re

from hf_mem._families._family import Family

FAMILY = Family(gguf=("hy_v4_flash",), llama_cpp_host=re.compile(r"^per_layer_token_embd\."))
