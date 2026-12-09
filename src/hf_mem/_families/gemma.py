"""Gemma 3n and Gemma 4: per-layer token embeddings (PLE) and the assistant's masked embeddings, in host memory."""

import re

from hf_mem._families._family import Family

FAMILY = Family(
    gguf=("gemma3n", "gemma4", "gemma4-assistant"),
    llama_cpp_host=re.compile(r"^(?:per_layer_token_embd|masked_embd_centroids|masked_embd_ordering)\."),
)
