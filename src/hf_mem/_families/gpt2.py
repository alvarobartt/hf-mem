"""GPT-2 and the models with its learned absolute positions (MPT, StarCoder): position embeddings in host memory."""

import re

from hf_mem._families._family import Family

FAMILY = Family(gguf=("gpt2", "mpt", "starcoder"), llama_cpp_host=re.compile(r"^position_embd\."))
