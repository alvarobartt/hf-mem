"""BERT-style encoders: position and token type embeddings in host memory, and no LM head."""

import re

from hf_mem._families._family import Family

FAMILY = Family(
    gguf=(
        "bert",
        "jina-bert-v2",
        "jina-bert-v3",
        "nomic-bert",
        "nomic-bert-moe",
        "neo-bert",
        "eurobert",
        "modern-bert",
    ),
    llama_cpp_host=re.compile(r"^(?:position_embd|token_types)\."),
    llama_cpp_head_copy=False,
)
