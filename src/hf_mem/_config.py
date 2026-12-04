from math import ceil, lcm
from typing import Any

from hf_mem._weights import Weights

KV_CACHE_DTYPES = [
    "auto",
    "bfloat16",
    "float16",
    "fp8",
    "fp8_ds_mla",
    "fp8_e4m3",
    "fp8_e5m2",
    "fp8_inc",
    "nvfp4",
]
MAX_NUM_BATCHED_TOKENS = 8192
BLOCK_SIZE = 16
_BYTES = {"F64": 8, "F32": 4, "F16": 2, "BF16": 2, "F8_E4M3": 1, "F8_E5M2": 1, "FP8_DS_MLA": 1, "I8": 1}
_TORCH = {
    "float32": "F32",
    "float": "F32",
    "float16": "F16",
    "half": "F16",
    "bfloat16": "BF16",
    "float8_e4m3": "F8_E4M3",
    "float8_e4m3fn": "F8_E4M3",
    "float8_e5m2": "F8_E5M2",
}
_ALIASES = {
    "num_hidden_layers": ("num_hidden_layers", "n_layers", "num_layers", "n_layer"),
    "num_attention_heads": ("num_attention_heads", "n_heads", "n_head", "num_heads"),
    "num_key_value_heads": ("num_key_value_heads", "n_kv_heads", "num_kv_heads", "multi_query_group_num"),
    "hidden_size": ("hidden_size", "d_model", "n_embd", "dim"),
    "max_position_embeddings": (
        "max_position_embeddings",
        "model_max_length",
        "n_positions",
        "max_seq_len",
        "seq_length",
    ),
    "sliding_window": ("sliding_window", "sliding_window_size", "attention_window_size"),
    "hc_mult": ("hc_mult", "hc_count"),
}
_DEFAULTS: dict[str, dict[str, Any]] = {
    "gemma2": {
        "head_dim": 256,
        "sliding_window": 4096,
        "sliding_window_pattern": 2,
        "max_position_embeddings": 8192,
        "vocab_size": 256000,
    },
    "gemma3_text": {
        "head_dim": 256,
        "sliding_window": 4096,
        "sliding_window_pattern": 6,
        "max_position_embeddings": 131072,
        "num_attention_heads": 8,
        "num_key_value_heads": 4,
        "vocab_size": 262208,
    },
    "qwen2": {
        "hidden_size": 4096,
        "num_hidden_layers": 32,
        "num_attention_heads": 32,
        "num_key_value_heads": 32,
        "max_position_embeddings": 32768,
        "vocab_size": 151936,
    },
}
_TEXT_KEYS = ("text_config", "language_config", "llm_config", "lfm", "thinker_config", "talker_config")
_NON_TEXT = ("vision", "audio", "encoder", "codec", "depth", "speech", "image", "video", "visual", "detr")
_ENCODER_ARCHS = (
    "ForMaskedLM",
    "ForSequenceClassification",
    "ForTokenClassification",
    "ForQuestionAnswering",
    "ForImageClassification",
    "ForMaskGeneration",
    "ForTextEncoding",
    "Embedding",
)
_GENERATIVE_ARCHS = ("ForCausalLM", "ForConditionalGeneration", "LMHeadModel")
_TEXT_HEADS = (
    "ForMaskedLM",
    "ForSequenceClassification",
    "ForTokenClassification",
    "ForQuestionAnswering",
    "ForMultipleChoice",
)
_STATE = ("linear", "conv", "mamba", "ssm", "recurrent", "delta", "rwkv", "lightning")
_NO_CACHE = ("mlp", "moe", "dummy")
_SLIDING = ("sliding", "local", "chunked", "swa")


def normalize(config: dict[str, Any]) -> dict[str, Any]:
    config = {k: v for k, v in config.items() if v is not None}
    for key, aliases in _ALIASES.items():
        if config.get(key) is None:
            value = next((config[a] for a in aliases if isinstance(config.get(a), int)), None)
            config[key] = (
                value if value is not None else _DEFAULTS.get(str(config.get("model_type")), {}).get(key)
            )
    config = {**_DEFAULTS.get(str(config.get("model_type")), {}), **config}
    if isinstance(linear := config.get("linear_attn_config"), dict):
        full, heads, head_dim = (
            set(linear.get("full_attn_layers") or []),
            linear.get("num_heads"),
            linear.get("head_dim"),
        )
        if config.get("layer_types") is None:
            config["layer_types"] = [
                "full_attention" if i + 1 in full else "linear_attention"
                for i in range(config["num_hidden_layers"] or 0)
            ]
        for key, value in (
            ("linear_num_value_heads", heads),
            ("linear_num_key_heads", heads),
            ("linear_key_head_dim", head_dim),
            ("linear_value_head_dim", head_dim),
            ("linear_conv_kernel_dim", linear.get("short_conv_kernel_size")),
            ("mamba_ssm_dtype", "float32"),
        ):
            config.setdefault(key, value)
    if isinstance(dsa := config.get("dsa_config"), dict) and config.get("index_head_dim") is None:
        indexed = set(dsa.get("dsa_layers") or [])
        config["index_head_dim"] = dsa.get("index_head_dim")
        config["indexer_types"] = [
            "full" if i + 1 in indexed else "none" for i in range(config["num_hidden_layers"] or 0)
        ]
    if config["num_hidden_layers"] is None:
        layers = (
            config.get("layer_types")
            or config.get("layers_block_type")
            or config.get("hybrid_override_pattern")
        )
        config["num_hidden_layers"] = len(layers) if layers else None
    return config


def _is_text(config: Any) -> bool:
    if not isinstance(config, dict):
        return False
    config = normalize(config)
    return isinstance(config["num_hidden_layers"], int) and isinstance(config["num_attention_heads"], int)


def _nested(config: dict[str, Any], path: str = "") -> list[tuple[str, dict[str, Any]]]:
    found = []
    for key, value in config.items():
        if isinstance(value, dict):
            child = f"{path}.{key}"
            if _is_text(value):
                found.append((child, value))
            found.extend(_nested(value, child))
    return found


def is_generative(config: dict[str, Any], files: dict[str, int]) -> bool:
    architectures = config.get("architectures") or []
    return "generation_config.json" in files or any(a.endswith(_GENERATIVE_ARCHS) for a in architectures)


def is_text_encoder(config: dict[str, Any], files: dict[str, int]) -> bool:
    if (
        config.get("is_encoder_decoder")
        or any(
            hint in str(config.get("model_type") or "").lower()
            for hint in ("vision", "audio", "wav2vec", "dinov", "vit", "clip")
        )
        or "preprocessor_config.json" in files
        or any(isinstance(config.get(k), dict) for k in ("vision_config", "audio_config", *_TEXT_KEYS))
        or not _is_text(config)
    ):
        return False
    architectures = [str(a) for a in config.get("architectures") or []]
    return (
        "config_sentence_transformers.json" in files
        or any(a.endswith(_TEXT_HEADS) for a in architectures)
        or (not is_generative(config, files) and any(a.endswith("Model") for a in architectures))
    )


def text_config(config: dict[str, Any]) -> dict[str, Any] | None:
    if any(hint in arch for arch in config.get("architectures") or [] for hint in _ENCODER_ARCHS):
        return None

    found = None
    for key in _TEXT_KEYS:
        if isinstance(config.get(key), dict):
            found = text_config(config[key]) or (config[key] if _is_text(config[key]) else None)
            if found is not None:
                break
    if found is None and _is_text(config):
        found = config
    if found is None:
        candidates = [c for p, c in _nested(config) if not any(h in p.lower() for h in _NON_TEXT)]
        if candidates:
            found = max(candidates, key=lambda c: normalize(c)["hidden_size"] or 0)
    if found is None:
        return None

    found = normalize(found)
    if found.get("dtype") is None and found.get("torch_dtype") is None:
        for key in ("dtype", "torch_dtype"):
            if config.get(key) is not None:
                found[key] = config[key]
    if found.get("quantization_config") is None and config.get("quantization_config") is not None:
        found["quantization_config"] = config["quantization_config"]
    return found


def kv_dtype(config: dict[str, Any], requested: str, weights: Weights, warnings: list[str]) -> str:
    if requested == "nvfp4":
        if config.get("kv_lora_rank") or config.get("compress_ratios"):
            raise RuntimeError("NVFP4 latent-attention cache layouts are not supported.")
        return "NVFP4"
    if requested in {"fp8_e5m2", "fp8_e4m3"}:
        return requested.upper().replace("FP8", "F8")
    if requested == "fp8_ds_mla" or (requested == "auto" and isinstance(config.get("dsa_config"), dict)):
        # vLLM's sparse MLA cache outside Blackwell: FP8 latent with a 4 B scale per 128 values and a BF16 RoPE key
        return "FP8_DS_MLA" if config.get("kv_lora_rank") else "F8_E4M3"
    if requested in {"fp8", "fp8_inc"}:
        return "F8_E4M3"
    if requested in {"bfloat16", "float16"}:
        return _TORCH[requested]
    if requested != "auto":
        raise RuntimeError(
            f"`--kv-cache-dtype={requested}` is not a vLLM KV cache dtype, use one of {', '.join(KV_CACHE_DTYPES)}."
        )

    if config.get("compress_ratios"):
        return "F8_E4M3"
    quantization = config.get("quantization_config") or {}
    if quantization.get("kv_cache_quant_algo") == "NVFP4":
        return kv_dtype(config, "nvfp4", weights, warnings)
    scheme = quantization.get("kv_cache_scheme") or {}
    if scheme.get("num_bits") == 8 or quantization.get("kv_cache_quant_algo") == "FP8":
        return "F8_E4M3"
    dtype = config.get("dtype") or config.get("torch_dtype")
    if isinstance(dtype, str):
        return _downcast_f32(_TORCH.get(dtype.removeprefix("torch."), "F16"))

    counts = {d: w.params for d, w in weights.dtypes.items() if d in {"BF16", "F16", "F32"}}
    dtype = _downcast_f32(max(counts, key=counts.__getitem__) if counts else "BF16")
    warnings.append(
        f"The KV cache dtype could not be inferred from `config.json`, so it defaults to {dtype}, set "
        "`--kv-cache-dtype` to override it."
    )
    return dtype


def _downcast_f32(dtype: str) -> str:
    return "F16" if dtype == "F32" else dtype


def layer_kinds(config: dict[str, Any], include_shared: bool = False) -> list[str]:
    layers: int = config["num_hidden_layers"]
    types = config.get("layer_types") or config.get("layers_block_type")
    if isinstance(types, list) and types:
        kinds = []
        for layer in map(str.lower, map(str, types)):
            if any(h in layer for h in _SLIDING):
                kinds.append("sliding")
            elif any(h in layer for h in _STATE):
                kinds.append("state")
            elif any(h in layer for h in _NO_CACHE):
                kinds.append("none")
            else:
                kinds.append("full")
    elif isinstance(local := config.get("local_layer_ids"), list):
        selected = set(local) if all(type(i) is int and 0 <= i < layers for i in local) else set()
        kinds = ["sliding" if i in selected else "full" for i in range(layers)]
    elif isinstance(pattern := config.get("sliding_window_pattern"), int) and pattern > 0:
        kinds = ["full" if (i + 1) % pattern == 0 else "sliding" for i in range(layers)]
    elif isinstance(pattern := config.get("hybrid_override_pattern"), str):
        kinds = ["full" if c == "*" else ("state" if c == "M" else "none") for c in pattern]
    else:
        kinds = [
            "sliding"
            if (layer.get("sliding_window") or layer.get("attention_chunk_size"))
            and layer.get("use_sliding_window") is not False
            else "full"
            for layer in _layer_configs(config)
        ]
    if include_shared:
        return kinds
    modes = config.get("kv_sharing_modes")
    if modes is None and isinstance(sources := config.get("kv_source_layers"), list):
        modes = [None if i == source else "reuse" for i, source in enumerate(sources)]
    modes = modes or []
    shared = config.get("num_kv_shared_layers") or 0
    return [
        "none"
        if (i < len(modes) and modes[i] in ("reuse", "reuse_but_indexer")) or (shared and i >= layers - shared)
        else kind
        for i, kind in enumerate(kinds)
    ]


def cache_config(config: dict[str, Any]) -> dict[str, Any]:
    config = normalize(config)
    loop = config.pop("loop_config", None)
    if not isinstance(loop, dict):
        return config
    start, end, passes = (loop.get(key) for key in ("core_start", "core_end", "num_passes"))
    layers = config["num_hidden_layers"]
    if not (
        all(type(value) is int for value in (start, end, passes, layers))
        and 0 <= start < end <= layers
        and passes >= 1
    ):
        raise RuntimeError("Repeated layers require valid `core_start`, `core_end` and `num_passes`.")
    indices = list(range(layers)) + list(range(start, end)) * (passes - 1)
    kinds = layer_kinds(config, include_shared=True)
    names = {
        "full": "full_attention",
        "sliding": "sliding_attention",
        "state": "linear_attention",
        "none": "dummy",
    }
    config["layer_types"] = [names[kinds[i]] for i in indices]
    modes = config.get("kv_sharing_modes")
    if modes is None and isinstance(sources := config.get("kv_source_layers"), list):
        modes = [None if i == source else "reuse" for i, source in enumerate(sources)]
    if shared := config.pop("num_kv_shared_layers", 0):
        modes = [
            "reuse" if i >= layers - shared else (modes[i] if modes and i < len(modes) else None)
            for i in range(layers)
        ]
    if modes is not None:
        config["kv_sharing_modes"] = [modes[i] if i < len(modes) else None for i in indices]
        config.pop("kv_source_layers", None)
    for key in ("indexer_types", "no_rope_layers"):
        if isinstance(values := config.get(key), list) and len(values) == layers:
            config[key] = [values[i] for i in indices]
    if overrides := config.get("per_layer_config"):
        overrides = {int(i): value for i, value in overrides.items()}
        config["per_layer_config"] = {
            i: overrides[layer] for i, layer in enumerate(indices) if layer in overrides
        }
    config["num_hidden_layers"] = len(indices)
    return config


def _layer_configs(config: dict[str, Any]) -> list[dict[str, Any]]:
    # Transformers serializes a sparse mapping with integer or zero-padded string indices.
    overrides = config.get("per_layer_config") or {}
    overrides = {int(i): value for i, value in overrides.items()}
    layers = [normalize({**config, **overrides.get(i, {})}) for i in range(config["num_hidden_layers"])]
    if config.get("kv_lora_rank") and isinstance(rope := config.get("no_rope_layers"), list):
        for layer, uses_rope in zip(layers, rope):
            if not uses_rope:
                layer["qk_rope_head_dim"] = 0
    return layers


def _cdiv(a: int, b: int) -> int:
    return -(-a // b)


def _state(config: dict[str, Any], dtype_bytes: float) -> tuple[int, int]:
    precision = config.get("dtype") or config.get("torch_dtype")
    dtype_bytes = max(2, _BYTES.get(_downcast_f32(_TORCH.get(str(precision), "")), dtype_bytes))
    speculative = config.get("num_speculative_tokens") or 0
    hidden = config.get("hidden_size") or 0
    ssm_bytes = (
        4
        if config.get("mamba_ssm_dtype") == "float32" or config.get("model_type") == "nemotron_h"
        else dtype_bytes
    )
    if heads := config.get("linear_num_value_heads"):
        key_heads = config.get("linear_num_key_heads") or heads
        key_dim, value_dim = config.get("linear_key_head_dim") or 0, config.get("linear_value_head_dim") or 0
        conv = (2 * key_heads * key_dim + heads * value_dim) * (
            (config.get("linear_conv_kernel_dim") or 4) - 1 + speculative
        )
        return int(conv * dtype_bytes + heads * key_dim * value_dim * ssm_bytes), (
            3 if config.get("linear_attn_config") else 2
        )
    if state := config.get("mamba_d_state") or config.get("ssm_state_size") or config.get("state_size"):
        heads = config.get("mamba_num_heads") or config.get("mamba_n_heads") or 0
        head_dim = config.get("mamba_head_dim") or config.get("mamba_d_head") or 0
        inner = heads * head_dim or (config.get("mamba_expand") or config.get("expand") or 2) * hidden
        groups = config.get("n_groups") or config.get("mamba_n_groups") or 1
        kernel = config.get("conv_kernel") or config.get("mamba_d_conv") or config.get("d_conv") or 4
        return int((inner + 2 * groups * state) * (kernel - 1) * dtype_bytes + inner * state * ssm_bytes), 3
    if cache := config.get("conv_L_cache"):
        return int(hidden * (cache - 1) * dtype_bytes), 2
    return 0, 2


def mtp_config(config: dict[str, Any], speculative: dict[str, Any]) -> dict[str, Any]:
    declared = config.get("mtp")
    if not isinstance(declared, dict):
        raise RuntimeError(
            "MTP estimation requires an explicit `mtp` layer configuration in checkpoint metadata."
        )
    draft = normalize({**config, **declared})
    layers, types = declared.get("num_hidden_layers"), declared.get("layer_types")
    if type(layers) is not int or layers < 1 or not isinstance(types, list) or len(types) != layers:
        raise RuntimeError("MTP estimation requires `mtp.num_hidden_layers` and matching `mtp.layer_types`.")
    for key in (
        "mtp",
        "loop_config",
        "per_layer_config",
        "num_kv_shared_layers",
        "kv_sharing_modes",
        "kv_source_layers",
        "indexer_types",
        "local_layer_ids",
        "no_rope_layers",
    ):
        draft.pop(key, None)
    draft["num_speculative_tokens"] = speculative["num_speculative_tokens"]
    return cache_config(draft)


def _compressed_indexer(config: dict[str, Any], length: int) -> int:
    ratio = config["indexer_compress_ratio"]
    dimension = config.get("indexer_head_dim") or config.get("index_head_dim")
    if type(ratio) is not int or ratio < 1 or type(dimension) is not int or dimension < 1:
        raise RuntimeError(
            "Compressed indexers require positive integer compression ratios and head dimensions."
        )
    dtype = config.get("indexer_kv_dtype", "auto")
    if dtype not in {"auto", "bf16", "fp8"}:
        raise RuntimeError("Compressed indexer cache dtype must be auto, bf16 or fp8.")
    width = 1 if dtype == "fp8" else 2
    heads = config.get("indexer_kv_heads") or 1
    if type(heads) is not int or heads < 1:
        raise RuntimeError("Compressed indexers require a positive integer KV head count.")
    raw = 2 * _cdiv(dimension, 4) * 4
    rope = config.get("rope_parameters") or config.get("rope_scaling") or {}
    if isinstance(rope, dict) and rope.get("mrope_section"):
        raw += 3 * 8
    retained = _cdiv(ratio + (config.get("num_speculative_tokens") or 0), ratio) * ratio
    indexed = sum(kind in {"full", "sliding"} for kind in layer_kinds(config))
    return indexed * heads * (_cdiv(length, ratio) * dimension * width + retained * raw)


def kv_heads(config: dict[str, Any]) -> int:
    config = normalize(config)
    if config.get("kv_lora_rank"):
        return 1
    if config.get("per_layer_config"):
        return max(kv_heads({**layer, "per_layer_config": None}) for layer in _layer_configs(config))
    return (
        config.get("num_global_key_value_heads")
        or config["num_key_value_heads"]
        or config["num_attention_heads"]
    )


def _index_width(dimension: int) -> int:
    return dimension + _cdiv(dimension, 128) * _BYTES["F32"]


def _compressed_width(config: dict[str, Any], dtype: str) -> int:
    rope = config.get("qk_rope_head_dim") or 0
    dimension = (
        config.get("head_dim")
        or ((config["kv_lora_rank"] + rope) if config.get("kv_lora_rank") else 0)
        or config["hidden_size"] // config["num_attention_heads"]
    )
    size = _BYTES.get(dtype, 2)
    if size == 1:
        return dimension + rope + _cdiv(_cdiv(dimension - rope, 64), 8) * 8
    return int(dimension * size)


def _compressed(
    config: dict[str, Any], max_model_len: int, batched_tokens: int, dtype: str, full_cache: bool
) -> tuple[int, dict[str, int]]:
    ratios: list[int] = config["compress_ratios"][: config.get("num_hidden_layers")]
    sources: list[int] | None = config.get("kv_source_layer_ids")
    window = config.get("sliding_window") or 128
    sliding = max_model_len if full_cache else min(window - 1 + 2 * batched_tokens, max_model_len)
    shared = sources is not None
    sources = (
        [i for i in sources if 0 <= i < len(ratios) and ratios[i] > 0]
        if sources is not None
        else [i for i, ratio in enumerate(ratios) if ratio > 1]
    )
    width = _compressed_width(config, dtype)
    dimension = _compressed_width(config, "BF16") // 2
    size = len(ratios) * _cdiv(sliding, 32) * 32 * width
    indexed = config.get("index_source_layer_ids")
    if indexed is None:
        indexed = [i for i in sources if (shared or ratios[i] == 4) and config.get("index_head_dim")]
    index = config.get("index_head_dim") or 0
    for i in sources:
        ratio = ratios[i]
        compressed = _cdiv(_cdiv(max_model_len, ratio), BLOCK_SIZE) * BLOCK_SIZE
        size += compressed * width
        if i in indexed:
            size += compressed * _index_width(index)
        if shared:
            continue
        overlap = 1 + (ratio == 4)
        retained = max_model_len if full_cache else min(overlap * ratio - 1 + 2 * batched_tokens, max_model_len)
        states = _cdiv(retained, BLOCK_SIZE) * BLOCK_SIZE * 2 * overlap * 4
        size += states * dimension
        if i in indexed:
            size += states * index
    return int(size), {"compressed": len(sources), "sliding": len(ratios), "full": 0, "state": 0, "none": 0}


def _packed_mla(
    config: dict[str, Any], dtype: str, length: int, batch_size: int, tensor_parallel_size: int
) -> tuple[int, dict[str, int]] | None:
    if not (config.get("dsa_config") and config.get("linear_attn_config") and config.get("kv_lora_rank")):
        return None
    kinds = layer_kinds(config)
    full, state = kinds.count("full"), kinds.count("state")
    if (
        not full
        or not state
        or kinds.count("sliding")
        or (config.get("indexer_types") or []).count("full") != full
    ):
        return None
    # vLLM's Kimi K3.1 cache: a block row holds every MLA and indexer page. State groups share the same
    # pool, so every checkpoint reserves an entire row, including its padding. MLA is replicated across
    # tensor-parallel ranks; KDA states shard, changing the block size on each rank.
    rank, rope = config["kv_lora_rank"], config.get("qk_rope_head_dim") or 0
    token = (
        (rank + _cdiv(rank, 128) * 4 + 2 * rope)
        if dtype == "FP8_DS_MLA"
        else (rank + rope) * _BYTES.get(dtype, 2)
    )
    row_token = full * (token + _index_width(config["index_head_dim"]))
    state_bytes, pages = _state(config, 2)
    state_bytes = _cdiv(state_bytes, tensor_parallel_size)
    groups = _cdiv(state, full)
    states_per_row = _cdiv(state, groups)
    # Sparse MLA and indexer kernels use 64-token blocks; vLLM rounds the manager block to a power of two.
    units = max(1, _cdiv(states_per_row * state_bytes, 64 * row_token))
    block = 64 * (1 << (units - 1).bit_length())
    row = block * row_token
    if block > 64:
        # Both cache views must split into whole 64-token kernel pages within the shared row.
        alignment = lcm(64 * token, 64 * _index_width(config["index_head_dim"]))
        row = _cdiv(row, alignment) * alignment
    size = row * (_cdiv(length, block) + groups * pages)
    layers = {"full": full, "sliding": 0, "state": state, "none": len(kinds) - full - state}
    return size * tensor_parallel_size * batch_size, layers


def _short_conv(config: dict[str, Any], dtype_bytes: float, ranks: int = 1) -> int:
    kernel = config.get("sconv_kernel_size") or 0
    if kernel < 2:
        return 0
    heads = _cdiv(config.get("num_key_value_heads") or config["num_attention_heads"], ranks)
    sliding_heads = _cdiv(
        config.get("swa_num_key_value_heads")
        or config.get("num_key_value_heads")
        or config["num_attention_heads"],
        ranks,
    )
    width = heads * config["head_dim"]
    sliding_width = sliding_heads * (config.get("swa_head_dim") or config["head_dim"])
    return int(
        config["num_hidden_layers"]
        * (kernel - 1)
        * (2 * width + 2 * sliding_width + 2 * config["hidden_size"])
        * max(2, dtype_bytes)
        * ranks
    )


def kv_cache(
    config: dict[str, Any],
    dtype: str,
    max_model_len: int,
    batch_size: int,
    batched_tokens: int = MAX_NUM_BATCHED_TOKENS,
    tensor_parallel_size: int = 1,
    full_sliding_window_cache: bool = False,
) -> tuple[int, dict[str, int]]:
    config = cache_config(config)
    if draft := config.pop("_mtp_cache", None):
        size, counts = kv_cache(
            config,
            dtype,
            max_model_len,
            batch_size,
            batched_tokens,
            tensor_parallel_size,
            full_sliding_window_cache,
        )
        extra, layers = kv_cache(
            draft,
            dtype,
            max_model_len,
            batch_size,
            batched_tokens,
            tensor_parallel_size,
            full_sliding_window_cache,
        )
        return size + extra, {
            kind: counts.get(kind, 0) + layers.get(kind, 0) for kind in dict.fromkeys((*counts, *layers))
        }
    if config.get("indexer_compress_ratio"):
        indexer = _compressed_indexer(config, max_model_len) * batch_size * tensor_parallel_size
        config.pop("indexer_compress_ratio")
        config.pop("index_head_dim", None)
        size, layers = kv_cache(
            config,
            dtype,
            max_model_len,
            batch_size,
            batched_tokens,
            tensor_parallel_size,
            full_sliding_window_cache,
        )
        return size + indexer, layers
    if dtype == "NVFP4" and (config.get("kv_lora_rank") or config.get("compress_ratios")):
        raise RuntimeError("NVFP4 latent-attention cache layouts are not supported.")
    if packed := _packed_mla(config, dtype, max_model_len, batch_size, tensor_parallel_size):
        return packed
    if (
        config.get("per_layer_config") or (config.get("kv_lora_rank") and config.get("no_rope_layers"))
    ) and "state" not in (kinds := layer_kinds(config)):
        size, counts = 0, dict.fromkeys(("full", "sliding", "state", "none"), 0)
        for i, (layer, kind) in enumerate(zip(_layer_configs(config), kinds)):
            counts[kind] += 1
            # Explicit per-layer dimensions supersede the legacy global-attention overrides.
            for key in (
                "per_layer_config",
                "num_kv_shared_layers",
                "kv_sharing_modes",
                "kv_source_layers",
                "no_rope_layers",
                "global_head_dim",
                "num_global_key_value_heads",
            ):
                layer.pop(key, None)
            layer.update(num_hidden_layers=1, layer_types=["dummy" if kind == "none" else f"{kind}_attention"])
            if isinstance(indexer_types := config.get("indexer_types"), list):
                layer["indexer_types"] = indexer_types[i : i + 1]
            size += kv_cache(
                layer,
                dtype,
                max_model_len,
                batch_size,
                batched_tokens,
                tensor_parallel_size,
                full_sliding_window_cache,
            )[0]
        return size, counts
    if tensor_parallel_size > 1:
        if "state" not in layer_kinds(config):
            sharded = {
                **config,
                "num_key_value_heads": _cdiv(
                    config.get("num_key_value_heads") or config["num_attention_heads"], tensor_parallel_size
                ),
            }
            for name in ("num_global_key_value_heads", "swa_num_key_value_heads"):
                if config.get(name):
                    sharded[name] = _cdiv(config[name], tensor_parallel_size)
            size, layers = kv_cache(
                sharded,
                dtype,
                max_model_len,
                batch_size,
                batched_tokens,
                full_sliding_window_cache=full_sliding_window_cache,
            )
            return size * tensor_parallel_size, layers
        if config.get("linear_attn_config"):
            sharded = {
                **config,
                "linear_num_value_heads": _cdiv(config["linear_num_value_heads"], tensor_parallel_size),
                "linear_num_key_heads": _cdiv(config["linear_num_key_heads"], tensor_parallel_size),
            }
            size, layers = kv_cache(
                sharded,
                dtype,
                max_model_len,
                batch_size,
                batched_tokens,
                full_sliding_window_cache=full_sliding_window_cache,
            )
            return size * tensor_parallel_size, layers
        size, layers = kv_cache(
            config,
            dtype,
            max_model_len,
            batch_size,
            batched_tokens,
            full_sliding_window_cache=full_sliding_window_cache,
        )
        state = _short_conv(config, _BYTES.get(dtype, 2)) * batch_size
        attention = (size - state) * max(1.0, tensor_parallel_size / kv_heads(config))
        return int(attention) + _short_conv(
            config, _BYTES.get(dtype, 2), tensor_parallel_size
        ) * batch_size, layers
    if config.get("compress_ratios"):
        size, counts = _compressed(config, max_model_len, batched_tokens, dtype, full_sliding_window_cache)
        return size * batch_size, counts
    heads: int = config["num_attention_heads"]
    cache_heads: int = config["num_key_value_heads"] or heads
    head_dim: int = config.get("head_dim") or (config["hidden_size"] or 0) // heads
    if rank := config.get("kv_lora_rank"):
        rope = config.get("qk_rope_head_dim") or 0
        width = full_width = rank + _cdiv(rank, 128) * 4 + 2 * rope if dtype == "FP8_DS_MLA" else rank + rope
    else:
        width = (
            2
            * (config.get("swa_num_key_value_heads") or cache_heads)
            * (config.get("swa_head_dim") or head_dim)
        )
        full_width = (
            2
            * (config.get("num_global_key_value_heads") or cache_heads)
            * (config.get("global_head_dim") or head_dim)
        )

    indexer = 0
    if index := config.get("index_head_dim"):
        types = config.get("indexer_types")
        indexed = types.count("full") if isinstance(types, list) else len(layer_kinds(config))
        indexer = indexed * _cdiv(max_model_len, BLOCK_SIZE) * BLOCK_SIZE * _index_width(index) * batch_size
    kinds = layer_kinds(config)
    full, sliding, state = kinds.count("full"), kinds.count("sliding"), kinds.count("state")
    layers = {"full": full, "sliding": sliding, "state": state, "none": len(kinds) - full - sliding - state}
    window = config.get("sliding_window") or config.get("attention_chunk_size") or max_model_len
    sliding_tokens = (
        max_model_len if full_sliding_window_cache else min(window - 1 + 2 * batched_tokens, max_model_len)
    )
    sliding_pages = _cdiv(sliding_tokens, BLOCK_SIZE) + (sliding_tokens < max_model_len)
    dtype_bytes = _BYTES.get(dtype, 2)
    token, full_token = int(width * dtype_bytes), int(full_width * dtype_bytes)
    if dtype == "NVFP4":
        dimensions = (
            config.get("swa_head_dim") or head_dim,
            config.get("global_head_dim") or head_dim,
        )
        if any(dimension % 16 for dimension in dimensions):
            raise RuntimeError("NVFP4 cache head dimensions must be divisible by 16.")
        token, full_token = width * 9 // 16, full_width * 9 // 16
    if not state:
        size = full * _cdiv(max_model_len, BLOCK_SIZE) * full_token + sliding * sliding_pages * token
        return (size * BLOCK_SIZE + _short_conv(config, dtype_bytes)) * batch_size + indexer, layers

    state_bytes, state_pages = _state(config, 2 if config.get("linear_attn_config") else dtype_bytes)
    if not full + sliding:
        return state * state_pages * state_bytes * batch_size + indexer, layers
    alignment = 128 if config.get("linear_attn_config") else BLOCK_SIZE
    block = max(alignment, _cdiv(_cdiv(state_bytes, token), alignment) * alignment)
    group = min(n for n in (full, sliding, state) if n)
    size = _cdiv(full, group) * _cdiv(max_model_len, block) * full_token
    size += _cdiv(sliding, group) * (_cdiv(sliding_tokens, block) + (sliding_tokens < max_model_len)) * token
    size += _cdiv(state, group) * state_pages * token
    return group * size * block * batch_size + indexer, layers


def partitioned_kv_cache(
    config: dict[str, Any],
    dtype: str,
    max_model_len: int,
    batch_size: int,
    batched_tokens: int,
    tensor_parallel_size: int,
    ratio: float,
) -> tuple[int, dict[str, int]]:
    config = cache_config(config)
    kinds = layer_kinds(config, include_shared=True)
    layers = {kind: kinds.count(kind) for kind in ("full", "sliding", "state", "none")}
    if not layers["full"] or not layers["sliding"] or layers["state"]:
        return kv_cache(config, dtype, max_model_len, batch_size, batched_tokens, tensor_parallel_size)
    for key in ("num_kv_shared_layers", "kv_sharing_modes", "kv_source_layers"):
        config.pop(key, None)
    window = config.get("sliding_window") or config.get("attention_chunk_size") or max_model_len
    live = min(window - 1 + 2 * batched_tokens, max_model_len)
    sliding = (_cdiv(live, BLOCK_SIZE) + (live < max_model_len)) * BLOCK_SIZE * batch_size
    full = max(_cdiv(max_model_len, BLOCK_SIZE) * BLOCK_SIZE * batch_size, ceil(sliding / ratio))
    size = 0
    for kind, tokens in (("full", full), ("sliding", ceil(full * ratio))):
        selected = {
            **config,
            "layer_types": [f"{kind}_attention" if item == kind else "mlp" for item in kinds],
        }
        if isinstance(indexer_types := config.get("indexer_types"), list):
            selected["indexer_types"] = [
                index if item == kind else "none" for index, item in zip(indexer_types, kinds)
            ]
        size += kv_cache(selected, dtype, tokens, 1, batched_tokens, tensor_parallel_size, True)[0]
    return size, layers


def sglang_kv_cache(
    config: dict[str, Any],
    dtype: str,
    max_model_len: int,
    batch_size: int,
    batched_tokens: int,
    tensor_parallel_size: int = 1,
    full_sliding_window_cache: bool = False,
    state_capacity: int = 1,
) -> tuple[int, dict[str, int]]:
    config = cache_config(config)
    kinds = layer_kinds(config)
    if not config.get("linear_num_value_heads") or "state" not in kinds:
        return kv_cache(
            config,
            dtype,
            max_model_len,
            batch_size,
            batched_tokens,
            tensor_parallel_size,
            full_sliding_window_cache,
        )
    attention_config = {
        **config,
        "layer_types": ["mlp" if kind in {"state", "none"} else kind for kind in kinds],
    }
    attention, layers = kv_cache(
        attention_config,
        dtype,
        max_model_len,
        batch_size,
        batched_tokens,
        tensor_parallel_size,
        full_sliding_window_cache,
    )
    sharded = {
        **config,
        "linear_num_value_heads": _cdiv(config["linear_num_value_heads"], tensor_parallel_size),
        "linear_num_key_heads": _cdiv(
            config.get("linear_num_key_heads") or config["linear_num_value_heads"], tensor_parallel_size
        ),
    }
    state_bytes, _ = _state(sharded, _BYTES.get(dtype, 2))
    states = kinds.count("state")
    layers["state"], layers["none"] = states, kinds.count("none")
    return attention + states * state_bytes * tensor_parallel_size * (state_capacity + 1), layers
