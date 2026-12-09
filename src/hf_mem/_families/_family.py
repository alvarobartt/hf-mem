import re
from dataclasses import dataclass


@dataclass(frozen=True)
class Family:
    """Where the inference engines keep the parameters of a model family.

    `gguf` lists the llama.cpp `general.architecture` names and `model_types` the Transformers `model_type` names of
    the family. `llama_cpp_host` and `vllm_host` match the tensors each engine keeps in host memory, besides the
    ones every model keeps there. Without `output.weight`, llama.cpp copies `token_embd` to the GPU as the LM head,
    unless `llama_cpp_head_copy` is false.
    """

    gguf: tuple[str, ...] = ()
    model_types: tuple[str, ...] = ()
    llama_cpp_host: re.Pattern[str] | None = None
    vllm_host: re.Pattern[str] | None = None
    llama_cpp_head_copy: bool = True
