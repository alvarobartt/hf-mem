from typing import Any

from hf_mem._families import bert, bitnet, deepseek, gemma, gpt2, hunyuan, qwen4
from hf_mem._families._family import Family

DEFAULT = Family()
_FAMILIES = (
    bert.FAMILY,
    bitnet.FAMILY,
    deepseek.FAMILY,
    gemma.FAMILY,
    gpt2.FAMILY,
    hunyuan.FAMILY,
    qwen4.FAMILY,
)
_GGUF = {arch: family for family in _FAMILIES for arch in family.gguf}
_MODEL_TYPES = {model_type: family for family in _FAMILIES for model_type in family.model_types}


def gguf(arch: Any) -> Family:
    return _GGUF.get(arch, DEFAULT)


def transformers(*model_types: Any) -> Family:
    return next((_MODEL_TYPES[t] for t in model_types if t in _MODEL_TYPES), DEFAULT)


__all__ = ["DEFAULT", "Family", "gguf", "transformers"]
