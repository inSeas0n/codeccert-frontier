"""Drop-In Python/NumPy/(Optional PyTorch) & GGUF Shims (`approximate_by`, `CodecLinear`, `CodecKVCache`).

Directly addresses `arXiv:2611.17526` (`approximate_by` composable codec scheduling)
and Law 5A1 implementation economics by wrapping the formally verified C11 / AVX-512F/VNNI
fused kernels in zero-friction drop-in APIs. Strictly CPU-only (0 B GPU).
"""

from __future__ import annotations

import importlib
import struct
from dataclasses import dataclass
from typing import Any, Final

import numpy as np
from numpy.typing import NDArray

from codeccert.algebra import CODEC_SPECS, CodecId, FusionPlan, plan_fusion, total_tile_bytes
from codeccert.codecs import decode_vector, encode_vector, fused_dot_python
from codeccert.codegen_c import NativeKernelLibrary, load_native_library

# GGUF v3 header constants & GGML type IDs (plus CodecCert geometric extension IDs 200..202)
GGUF_MAGIC: Final[bytes] = b"GGUF"
GGUF_VERSION: Final[int] = 3

GGML_TYPE_IDS: Final[dict[CodecId, int]] = {
    CodecId.Q4_0: 2,
    CodecId.Q8_0: 8,
    CodecId.Q4_K_M: 12,
    CodecId.EZ_LATTICE_E8: 200,
    CodecId.SPHERELUT_K4: 201,
    CodecId.FIBER_SAFEKV_CONE: 202,
}
INT_TO_GGML_CODEC: Final[dict[int, CodecId]] = {v: k for k, v in GGML_TYPE_IDS.items()}


def _maybe_import_torch() -> Any | None:
    try:
        return importlib.import_module("torch")
    except ImportError:
        return None


def _to_numpy_f32(x: Any) -> tuple[NDArray[np.float32], bool]:
    """Convert NumPy array or optional CPU PyTorch tensor to contiguous float32 ndarray."""
    torch_mod = _maybe_import_torch()
    if torch_mod is not None and isinstance(x, torch_mod.Tensor):
        arr = x.detach().to("cpu").numpy().astype(np.float32, copy=False)
        return np.ascontiguousarray(arr), True
    return np.ascontiguousarray(np.asarray(x, dtype=np.float32)), False


def _maybe_wrap_torch(arr: NDArray[np.floating], was_torch: bool) -> Any:
    if not was_torch:
        return arr
    torch_mod = _maybe_import_torch()
    if torch_mod is None:
        return arr
    return torch_mod.from_numpy(np.asarray(arr, dtype=np.float32))


@dataclass(frozen=True)
class GGUFBlockHeader:
    magic: bytes
    version: int
    ggml_type_id: int
    codec: CodecId
    rows: int
    cols: int
    row_bytes: int
    payload_bytes: int


def encode_gguf_block_header(codec: CodecId, rows: int, cols: int) -> bytes:
    """Encode a compact 28-byte GGUF-compatible tensor block header with exact byte accounting."""
    if rows < 0 or cols < 0:
        raise ValueError("rows and cols must be non-negative")
    row_bytes = total_tile_bytes(cols, codec)
    payload_bytes = rows * row_bytes
    return struct.pack(
        "<4sIIIIII",
        GGUF_MAGIC,
        GGUF_VERSION,
        GGML_TYPE_IDS[codec],
        rows,
        cols,
        row_bytes,
        payload_bytes,
    )


def parse_gguf_block_header(buf: bytes | bytearray | memoryview) -> GGUFBlockHeader:
    if len(buf) < 28:
        raise ValueError(f"GGUF block header truncated: got {len(buf)} bytes, need 28")
    magic, version, type_id, rows, cols, row_bytes, payload_bytes = struct.unpack_from("<4sIIIIII", buf, 0)
    if magic != GGUF_MAGIC:
        raise ValueError(f"Invalid GGUF magic: {magic!r}")
    if version != GGUF_VERSION:
        raise ValueError(f"Unsupported GGUF version: {version}")
    if type_id not in INT_TO_GGML_CODEC:
        raise ValueError(f"Unknown GGML/CodecCert type_id: {type_id}")
    codec = INT_TO_GGML_CODEC[type_id]
    expected_row = total_tile_bytes(cols, codec)
    if row_bytes != expected_row or payload_bytes != rows * expected_row:
        raise ValueError(
            f"GGUF header byte-budget mismatch for {codec.value} ({rows}x{cols}): "
            f"got row={row_bytes}, payload={payload_bytes}, expected row={expected_row}"
        )
    return GGUFBlockHeader(
        magic=magic,
        version=version,
        ggml_type_id=type_id,
        codec=codec,
        rows=rows,
        cols=cols,
        row_bytes=row_bytes,
        payload_bytes=payload_bytes,
    )


@dataclass
class QuantizedTensor:
    """Row-packed quantized 1D or 2D tensor produced by `approximate_by()`."""

    codec: CodecId
    shape: tuple[int, ...]
    row_bytes: int
    data: NDArray[np.uint8]

    @property
    def nbytes(self) -> int:
        return int(self.data.nbytes)

    def dequantize(self, lib: NativeKernelLibrary | None = None) -> NDArray[np.float32]:
        if len(self.shape) == 1:
            k = self.shape[0]
            if lib is not None:
                return lib.decode(self.codec, self.data, k, backend="avx512")
            return decode_vector(self.codec, self.data.tobytes(), k)
        m, k = self.shape
        out = np.zeros((m, k), dtype=np.float32)
        for r in range(m):
            row_slice = self.data[r * self.row_bytes : (r + 1) * self.row_bytes]
            if lib is not None:
                out[r] = lib.decode(self.codec, row_slice, k, backend="avx512")
            else:
                out[r] = decode_vector(self.codec, row_slice.tobytes(), k)
        return out

    def to_gguf_blob(self) -> bytes:
        rows = 1 if len(self.shape) == 1 else self.shape[0]
        cols = self.shape[-1]
        return encode_gguf_block_header(self.codec, rows, cols) + self.data.tobytes()


def approximate_by(tensor: Any, codec: CodecId | str) -> QuantizedTensor:
    """Halide-style composable quantization approximation (`approximate_by`).

    Quantizes a 1D vector `(K,)` or 2D row-major matrix `(M, K)` under any of the 6
    formally verified CodecCert formats (`Q4_0`, `Q4_K_M`, `Q8_0`, `EZ_LATTICE_E8`,
    `SPHERELUT_K4`, `FIBER_SAFEKV_CONE`).
    """
    cid = CodecId(codec) if isinstance(codec, str) else codec
    arr, _ = _to_numpy_f32(tensor)
    if arr.ndim == 1:
        raw = encode_vector(cid, arr)
        buf = np.frombuffer(raw, dtype=np.uint8).copy()
        return QuantizedTensor(codec=cid, shape=(arr.shape[0],), row_bytes=len(raw), data=buf)
    if arr.ndim == 2:
        m, k = arr.shape
        row_bytes = total_tile_bytes(k, cid)
        buf = np.empty(m * row_bytes, dtype=np.uint8)
        for r in range(m):
            raw = encode_vector(cid, arr[r])
            buf[r * row_bytes : (r + 1) * row_bytes] = np.frombuffer(raw, dtype=np.uint8)
        return QuantizedTensor(codec=cid, shape=(m, k), row_bytes=row_bytes, data=buf)
    raise ValueError(f"approximate_by supports 1D or 2D tensors, got shape {arr.shape}")


class CodecLinear:
    """Drop-in proof-carrying quantized Linear layer (`y = x @ W^T + b`).

    Supports all `6 x 6 = 36` `(weight_codec, act_codec)` combinations over compiled
    native AVX-512F/VNNI kernels (with deterministic Python fallback).
    """

    def __init__(
        self,
        weight: Any,
        weight_codec: CodecId | str = CodecId.Q4_0,
        act_codec: CodecId | str = CodecId.Q8_0,
        bias: Any | None = None,
        use_native: bool = True,
    ) -> None:
        self.weight_codec = CodecId(weight_codec)
        self.act_codec = CodecId(act_codec)
        self.fusion_plan: FusionPlan = plan_fusion(self.weight_codec, self.act_codec)
        w_np, _ = _to_numpy_f32(weight)
        if w_np.ndim != 2:
            raise ValueError(f"CodecLinear weight must be 2D (out_features, in_features), got {w_np.shape}")
        self.out_features, self.in_features = w_np.shape
        self.qweight: QuantizedTensor = approximate_by(w_np, self.weight_codec)
        self.bias: NDArray[np.float32] | None = None
        if bias is not None:
            b_np, _ = _to_numpy_f32(bias)
            if b_np.shape != (self.out_features,):
                raise ValueError(f"bias shape {b_np.shape} != ({self.out_features},)")
            self.bias = b_np
        self._lib: NativeKernelLibrary | None = load_native_library() if use_native else None

    def forward(self, x: Any) -> Any:
        x_np, was_torch = _to_numpy_f32(x)
        squeeze_1d = x_np.ndim == 1
        if squeeze_1d:
            x_2d = x_np[None, :]
        elif x_np.ndim == 2:
            x_2d = x_np
        else:
            raise ValueError(f"CodecLinear expects 1D or 2D input, got shape {x_np.shape}")

        if x_2d.shape[1] != self.in_features:
            raise ValueError(f"Input feature dim {x_2d.shape[1]} != in_features {self.in_features}")

        batch = x_2d.shape[0]
        out = np.zeros((batch, self.out_features), dtype=np.float32)
        for b_idx in range(batch):
            qa = approximate_by(x_2d[b_idx], self.act_codec)
            if self._lib is not None:
                y64 = self._lib.gemv(
                    self.weight_codec,
                    self.qweight.data,
                    self.qweight.row_bytes,
                    self.act_codec,
                    qa.data,
                    self.out_features,
                    self.in_features,
                    fused=True,
                )
                out[b_idx] = y64.astype(np.float32)
            else:
                a_bytes = qa.data.tobytes()
                for r in range(self.out_features):
                    w_row = self.qweight.data[
                        r * self.qweight.row_bytes : (r + 1) * self.qweight.row_bytes
                    ].tobytes()
                    out[b_idx, r] = np.float32(
                        fused_dot_python(self.weight_codec, w_row, self.act_codec, a_bytes, self.in_features)
                    )
        if self.bias is not None:
            out += self.bias[None, :]
        result = out[0] if squeeze_1d else out
        return _maybe_wrap_torch(result, was_torch)

    def __call__(self, x: Any) -> Any:
        return self.forward(x)

    def weight_compression_ratio(self) -> float:
        fp32_bytes = self.out_features * self.in_features * 4
        return float(fp32_bytes) / max(1, self.qweight.nbytes)


class CodecKVCache:
    """Drop-in proof-carrying quantized KV-Cache supporting `FIBER_SAFEKV_CONE` & all 6 codecs."""

    def __init__(
        self,
        head_dim: int,
        key_codec: CodecId | str = CodecId.FIBER_SAFEKV_CONE,
        val_codec: CodecId | str = CodecId.FIBER_SAFEKV_CONE,
        query_codec: CodecId | str = CodecId.Q8_0,
        use_native: bool = True,
    ) -> None:
        if head_dim <= 0:
            raise ValueError("head_dim must be positive")
        self.head_dim = head_dim
        self.key_codec = CodecId(key_codec)
        self.val_codec = CodecId(val_codec)
        self.query_codec = CodecId(query_codec)
        self.key_row_bytes = total_tile_bytes(head_dim, self.key_codec)
        self.val_row_bytes = total_tile_bytes(head_dim, self.val_codec)
        self._keys: list[bytes] = []
        self._vals: list[bytes] = []
        self._lib: NativeKernelLibrary | None = load_native_library() if use_native else None

    def __len__(self) -> int:
        return len(self._keys)

    def append(self, key: Any, value: Any) -> None:
        k_np, _ = _to_numpy_f32(key)
        v_np, _ = _to_numpy_f32(value)
        if k_np.reshape(-1).shape[0] != self.head_dim or v_np.reshape(-1).shape[0] != self.head_dim:
            raise ValueError(f"Expected vectors of length {self.head_dim}")
        self._keys.append(encode_vector(self.key_codec, k_np))
        self._vals.append(encode_vector(self.val_codec, v_np))

    def attention_scores(self, query: Any) -> NDArray[np.float32]:
        """Compute fused scaled dot-product attention logits `q · k_t / sqrt(d)` directly on cache."""
        q_np, was_torch = _to_numpy_f32(query)
        q_vec = q_np.reshape(-1)
        if q_vec.shape[0] != self.head_dim:
            raise ValueError(f"Query dim {q_vec.shape[0]} != head_dim {self.head_dim}")
        seq_len = len(self._keys)
        if seq_len == 0:
            return _maybe_wrap_torch(np.zeros(0, dtype=np.float32), was_torch)

        q_encoded = approximate_by(q_vec, self.query_codec)
        inv_sqrt_d = np.float64(1.0 / np.sqrt(float(self.head_dim)))
        if self._lib is not None:
            k_blob = np.frombuffer(b"".join(self._keys), dtype=np.uint8).copy()
            scores64 = self._lib.gemv(
                self.key_codec,
                k_blob,
                self.key_row_bytes,
                self.query_codec,
                q_encoded.data,
                seq_len,
                self.head_dim,
                fused=True,
            )
            scores = (scores64 * inv_sqrt_d).astype(np.float32)
        else:
            q_bytes = q_encoded.data.tobytes()
            scores = np.empty(seq_len, dtype=np.float32)
            for t, k_bytes in enumerate(self._keys):
                dot = fused_dot_python(self.key_codec, k_bytes, self.query_codec, q_bytes, self.head_dim)
                scores[t] = np.float32(dot * inv_sqrt_d)
        return _maybe_wrap_torch(scores, was_torch)

    def memory_bytes(self) -> int:
        return len(self._keys) * (self.key_row_bytes + self.val_row_bytes)

    def bits_per_dim_payload(self) -> tuple[float, float]:
        return (
            CODEC_SPECS[self.key_codec].bits_per_dim_payload,
            CODEC_SPECS[self.val_codec].bits_per_dim_payload,
        )
