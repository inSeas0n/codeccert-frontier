"""CodecCert v1.0.0 — Proof-Carrying Composable Quantization Codec Compiler."""

from codeccert.algebra import (
    ALL_CODECS,
    CODEC_SPECS,
    CodecId,
    CodecSpec,
    FusionPlan,
    FusionStrategy,
    all_codec_pairs_36,
    plan_fusion,
    select_fusion,
    total_tile_bytes,
)
from codeccert.codecs import decode_vector, dequant_dot_python, encode_vector, fused_dot_python
from codeccert.shim import (
    CodecKVCache,
    CodecLinear,
    GGUFBlockHeader,
    QuantizedTensor,
    approximate_by,
    encode_gguf_block_header,
    parse_gguf_block_header,
)

__version__ = "1.0.0"

__all__ = [
    "ALL_CODECS",
    "CODEC_SPECS",
    "CodecId",
    "CodecKVCache",
    "CodecLinear",
    "CodecSpec",
    "FusionPlan",
    "FusionStrategy",
    "GGUFBlockHeader",
    "QuantizedTensor",
    "__version__",
    "all_codec_pairs_36",
    "approximate_by",
    "decode_vector",
    "dequant_dot_python",
    "encode_gguf_block_header",
    "encode_vector",
    "fused_dot_python",
    "parse_gguf_block_header",
    "plan_fusion",
    "select_fusion",
    "total_tile_bytes",
]
