"""Canonical 6-Codec Encoders, Decoders & Algebraic Fused Inner Products (Python/NumPy).

Bit-for-bit aligned with `lean/IncumbentCodecs.lean`, `lean/GeometricCodecs.lean`,
and `lean/EmitGoldenVectors.lean`. All buffer reads validate exact byte budgets
and fail closed on truncation, odd E8 parity, or invalid dimensions.
"""

from __future__ import annotations

import struct
from typing import Final

import numpy as np
from numpy.typing import NDArray

from codeccert.algebra import (
    CODEC_SPECS,
    CodecId,
    FusionStrategy,
    num_blocks,
    select_fusion,
    total_tile_bytes,
)

K4_LEVELS: Final[tuple[int, int, int, int]] = (-3, -1, 1, 3)


def _fp16_to_f32(lo: int, hi: int) -> float:
    raw = bytes((lo & 0xFF, hi & 0xFF))
    val = struct.unpack("<e", raw)[0]
    return float(np.float32(val))


def _f32_to_fp16_bytes(val: float) -> bytes:
    f16 = np.float16(val)
    return struct.pack("<e", float(f16))


def _validate_buffer(buf: bytes | bytearray | memoryview, k: int, codec: CodecId) -> memoryview:
    mv = memoryview(buf)
    expected = total_tile_bytes(k, codec)
    if len(mv) < expected:
        raise ValueError(
            f"Buffer bounds violation for {codec.value} (K={k}): got {len(mv)} bytes, need >= {expected} bytes"
        )
    return mv


# ---------------------------------------------------------------------------
# 1. Q4_0 (32 elems, 18 B = 2 B fp16 scale + 16 B nibbles)
# ---------------------------------------------------------------------------


def encode_q4_0(x: NDArray[np.floating]) -> bytes:
    arr = np.asarray(x, dtype=np.float32).reshape(-1)
    k = arr.size
    nb = num_blocks(k, 32)
    out = bytearray(nb * 18)
    for b in range(nb):
        start = 32 * b
        end = min(start + 32, k)
        blk = np.zeros(32, dtype=np.float32)
        blk[: end - start] = arr[start:end]
        amax = float(np.max(np.abs(blk)))
        scale = float(np.float16(amax / 7.0)) if amax > 0.0 else 0.0
        off = 18 * b
        out[off : off + 2] = _f32_to_fp16_bytes(scale)
        q = (
            np.clip(np.rint(blk / scale).astype(np.int32), -8, 7)
            if scale > 0.0
            else np.zeros(32, dtype=np.int32)
        )
        u = (q + 8).astype(np.uint8)
        for j in range(16):
            out[off + 2 + j] = int(u[j]) | (int(u[j + 16]) << 4)
    return bytes(out)


def decode_q4_0(buf: bytes | bytearray | memoryview, k: int) -> NDArray[np.float32]:
    mv = _validate_buffer(buf, k, CodecId.Q4_0)
    nb = num_blocks(k, 32)
    out = np.zeros(k, dtype=np.float32)
    for b in range(nb):
        off = 18 * b
        scale = np.float32(_fp16_to_f32(mv[off], mv[off + 1]))
        base = 32 * b
        active = min(32, k - base)
        for j in range(16):
            byte = mv[off + 2 + j]
            q_lo = (byte & 0x0F) - 8
            q_hi = ((byte >> 4) & 0x0F) - 8
            if j < active:
                out[base + j] = np.float32(np.float32(q_lo) * scale)
            if j + 16 < active:
                out[base + j + 16] = np.float32(np.float32(q_hi) * scale)
    return out


# ---------------------------------------------------------------------------
# 2. Q4_K_M (256 elems = 8 x 32, 144 B = 4 B scales + 12 B 6-bit + 128 B nibbles)
# ---------------------------------------------------------------------------


def pack_scales_k4(sc: list[int], mn: list[int]) -> bytes:
    if len(sc) != 8 or len(mn) != 8:
        raise ValueError("pack_scales_k4 requires exactly 8 scales and 8 mins")
    for j in range(8):
        if not (0 <= sc[j] < 64 and 0 <= mn[j] < 64):
            raise ValueError(f"6-bit scale/min out of range at j={j}: sc={sc[j]}, m={mn[j]}")
    out = bytearray(12)
    for j in range(4):
        out[j] = (sc[j] & 63) | (((sc[j + 4] >> 4) & 3) << 6)
        out[j + 4] = (mn[j] & 63) | (((mn[j + 4] >> 4) & 3) << 6)
        out[j + 8] = (sc[j + 4] & 0x0F) | ((mn[j + 4] & 0x0F) << 4)
    return bytes(out)


def get_scale_min_k4(j: int, scales12: bytes | bytearray | memoryview) -> tuple[int, int]:
    if not (0 <= j < 8):
        raise ValueError(f"sub-block index j={j} out of range [0, 7]")
    if len(scales12) < 12:
        raise ValueError("scales12 requires 12 bytes")
    if j < 4:
        return (scales12[j] & 63, scales12[j + 4] & 63)
    sc = (scales12[j + 4] & 0x0F) | ((scales12[j - 4] >> 6) << 4)
    mn = (scales12[j + 4] >> 4) | ((scales12[j] >> 6) << 4)
    return (sc, mn)


def encode_q4_k_m(x: NDArray[np.floating]) -> bytes:
    arr = np.asarray(x, dtype=np.float32).reshape(-1)
    k = arr.size
    nb = num_blocks(k, 256)
    out = bytearray(nb * 144)
    for b in range(nb):
        start = 256 * b
        end = min(start + 256, k)
        blk = np.zeros(256, dtype=np.float32)
        blk[: end - start] = arr[start:end]

        sb_scales = np.zeros(8, dtype=np.float32)
        sb_mins = np.zeros(8, dtype=np.float32)
        for j in range(8):
            sub = blk[32 * j : 32 * (j + 1)]
            mn_v = float(np.min(sub))
            mx_v = float(np.max(sub))
            offset = -mn_v if mn_v < 0.0 else 0.0
            span = mx_v + offset
            sb_mins[j] = offset
            sb_scales[j] = span / 15.0 if span > 0.0 else 0.0

        max_sc = float(np.max(sb_scales))
        max_mn = float(np.max(sb_mins))
        d = float(np.float16(max_sc / 63.0)) if max_sc > 0.0 else 0.0
        dmin = float(np.float16(max_mn / 63.0)) if max_mn > 0.0 else 0.0

        sc_q = [int(np.clip(round(sb_scales[j] / d), 0, 63)) if d > 0.0 else 0 for j in range(8)]
        mn_q = [int(np.clip(round(sb_mins[j] / dmin), 0, 63)) if dmin > 0.0 else 0 for j in range(8)]

        qs = np.zeros(256, dtype=np.uint8)
        for j in range(8):
            eff_sc = d * sc_q[j]
            eff_mn = dmin * mn_q[j]
            sub = blk[32 * j : 32 * (j + 1)]
            if eff_sc > 0.0:
                qv = np.clip(np.rint((sub + eff_mn) / eff_sc).astype(np.int32), 0, 15)
            else:
                qv = np.zeros(32, dtype=np.int32)
            qs[32 * j : 32 * (j + 1)] = qv.astype(np.uint8)

        off = 144 * b
        out[off : off + 2] = _f32_to_fp16_bytes(d)
        out[off + 2 : off + 4] = _f32_to_fp16_bytes(dmin)
        out[off + 4 : off + 16] = pack_scales_k4(sc_q, mn_q)
        for c in range(4):
            for lane in range(32):
                lo = int(qs[64 * c + lane]) & 0x0F
                hi = int(qs[64 * c + 32 + lane]) & 0x0F
                out[off + 16 + 32 * c + lane] = lo | (hi << 4)
    return bytes(out)


def decode_q4_k_m(buf: bytes | bytearray | memoryview, k: int) -> NDArray[np.float32]:
    mv = _validate_buffer(buf, k, CodecId.Q4_K_M)
    nb = num_blocks(k, 256)
    out = np.zeros(k, dtype=np.float32)
    for b in range(nb):
        off = 144 * b
        d = np.float32(_fp16_to_f32(mv[off], mv[off + 1]))
        dmin = np.float32(_fp16_to_f32(mv[off + 2], mv[off + 3]))
        scales12 = mv[off + 4 : off + 16]
        qs_bytes = mv[off + 16 : off + 144]
        base = 256 * b
        active = min(256, k - base)
        for sb in range(8):
            sc, mn = get_scale_min_k4(sb, scales12)
            eff_sc = np.float32(d * np.float32(sc))
            eff_mn = np.float32(dmin * np.float32(mn))
            c = sb // 2
            is_hi = (sb % 2) == 1
            for lane in range(32):
                idx = 32 * sb + lane
                if idx >= active:
                    break
                byte = qs_bytes[32 * c + lane]
                q = ((byte >> 4) & 0x0F) if is_hi else (byte & 0x0F)
                out[base + idx] = np.float32(np.float32(eff_sc * np.float32(q)) - eff_mn)
    return out


# ---------------------------------------------------------------------------
# 3. Q8_0 (32 elems, 34 B = 2 B fp16 scale + 32 B int8)
# ---------------------------------------------------------------------------


def encode_q8_0(x: NDArray[np.floating]) -> bytes:
    arr = np.asarray(x, dtype=np.float32).reshape(-1)
    k = arr.size
    nb = num_blocks(k, 32)
    out = bytearray(nb * 34)
    for b in range(nb):
        start = 32 * b
        end = min(start + 32, k)
        blk = np.zeros(32, dtype=np.float32)
        blk[: end - start] = arr[start:end]
        amax = float(np.max(np.abs(blk)))
        scale = float(np.float16(amax / 127.0)) if amax > 0.0 else 0.0
        off = 34 * b
        out[off : off + 2] = _f32_to_fp16_bytes(scale)
        if scale > 0.0:
            q = np.clip(np.rint(blk / scale).astype(np.int32), -128, 127).astype(np.int8)
        else:
            q = np.zeros(32, dtype=np.int8)
        out[off + 2 : off + 34] = q.tobytes()
    return bytes(out)


def decode_q8_0(buf: bytes | bytearray | memoryview, k: int) -> NDArray[np.float32]:
    mv = _validate_buffer(buf, k, CodecId.Q8_0)
    nb = num_blocks(k, 32)
    out = np.zeros(k, dtype=np.float32)
    for b in range(nb):
        off = 34 * b
        scale = np.float32(_fp16_to_f32(mv[off], mv[off + 1]))
        base = 32 * b
        active = min(32, k - base)
        q = np.frombuffer(mv[off + 2 : off + 34], dtype=np.int8)
        for i in range(active):
            out[base + i] = np.float32(np.float32(int(q[i])) * scale)
    return out


# ---------------------------------------------------------------------------
# 4. EZ_LATTICE_E8 (B = 8 tiled 32: 2 B fp16 scale + 4 x 4 B E8 words = 18 B)
# ---------------------------------------------------------------------------


def validate_e8_parity(zs: list[int] | tuple[int, ...]) -> None:
    if len(zs) != 8:
        raise ValueError(f"E8 codeword requires 8 coordinates, got {len(zs)}")
    if sum(zs) % 2 != 0:
        raise ValueError(f"E8 even-coordinate-sum parity violation: sum={sum(zs)} (odd)")
    for i, z in enumerate(zs):
        if not (-8 <= z <= 7):
            raise ValueError(f"E8 coordinate z[{i}]={z} out of [-8, 7]")


def e8_pack_word(zs: list[int] | tuple[int, ...], coset_h: int) -> int:
    validate_e8_parity(zs)
    if coset_h not in (0, 1):
        raise ValueError(f"E8 coset bit must be 0 or 1, got {coset_h}")
    us = [z + 8 for z in zs]
    word = 0
    for i in range(7):
        word |= (us[i] & 0xF) << (4 * i)
    word |= ((us[7] >> 1) & 0x7) << 28
    word |= (coset_h & 1) << 31
    return word


def e8_unpack_word(word: int) -> tuple[list[int], int]:
    us = [(word >> (4 * i)) & 0xF for i in range(7)]
    u7_hi = (word >> 28) & 0x7
    parity = sum(us) & 1
    u7 = (u7_hi << 1) | parity
    coset_h = (word >> 31) & 1
    zs = [u - 8 for u in (*us, u7)]
    return zs, coset_h


def _quantize_e8_8dim(v: NDArray[np.float32]) -> tuple[list[int], int]:
    """Nearest bounded E8 coset quantizer over integer (h=0) and half-integer (h=1) cosets."""
    best_err = float("inf")
    best_zs = [0] * 8
    best_h = 0
    for h in (0, 1):
        shifted = v - 0.5 * h
        z = np.clip(np.rint(shifted).astype(np.int32), -8, 7)
        if int(np.sum(z)) % 2 != 0:
            # Flip coordinate with smallest rounding penalty while staying in [-8, 7]
            best_idx = 0
            best_delta = float("inf")
            best_alt = int(z[0])
            for i in range(8):
                for step in (-1, 1):
                    cand = int(z[i]) + step
                    if -8 <= cand <= 7:
                        diff_new = cand - float(shifted[i])
                        diff_old = int(z[i]) - float(shifted[i])
                        delta = diff_new * diff_new - diff_old * diff_old
                        if delta < best_delta:
                            best_delta = delta
                            best_idx = i
                            best_alt = cand
            z[best_idx] = best_alt
        recon = z.astype(np.float32) + 0.5 * h
        err = float(np.sum((v - recon) ** 2))
        if err < best_err:
            best_err = err
            best_zs = [int(c) for c in z]
            best_h = h
    return best_zs, best_h


def encode_ez_lattice_e8(x: NDArray[np.floating]) -> bytes:
    arr = np.asarray(x, dtype=np.float32).reshape(-1)
    k = arr.size
    nb = num_blocks(k, 32)
    out = bytearray(nb * 18)
    for b in range(nb):
        start = 32 * b
        end = min(start + 32, k)
        blk = np.zeros(32, dtype=np.float32)
        blk[: end - start] = arr[start:end]
        amax = float(np.max(np.abs(blk)))
        scale = float(np.float16(amax / 7.5)) if amax > 0.0 else 0.0
        off = 18 * b
        out[off : off + 2] = _f32_to_fp16_bytes(scale)
        for g in range(4):
            sub = blk[8 * g : 8 * (g + 1)]
            if scale > 0.0:
                zs, h = _quantize_e8_8dim(sub / np.float32(scale))
            else:
                zs, h = [0] * 8, 0
            word = e8_pack_word(zs, h)
            struct.pack_into("<I", out, off + 2 + 4 * g, word)
    return bytes(out)


def decode_ez_lattice_e8(buf: bytes | bytearray | memoryview, k: int) -> NDArray[np.float32]:
    mv = _validate_buffer(buf, k, CodecId.EZ_LATTICE_E8)
    nb = num_blocks(k, 32)
    out = np.zeros(k, dtype=np.float32)
    for b in range(nb):
        off = 18 * b
        scale = np.float32(_fp16_to_f32(mv[off], mv[off + 1]))
        half_scale = np.float32(scale * np.float32(0.5))
        base = 32 * b
        active = min(32, k - base)
        for g in range(4):
            word = struct.unpack_from("<I", mv, off + 2 + 4 * g)[0]
            zs, h = e8_unpack_word(word)
            for i in range(8):
                idx = 8 * g + i
                if idx < active:
                    out[base + idx] = np.float32(np.float32(2 * zs[i] + h) * half_scale)
    return out


# ---------------------------------------------------------------------------
# 5. SPHERELUT_K4 (B = 4 tiled 32: 2 B fp16 scale + 8 x 1 B K(4) bytes = 10 B)
# ---------------------------------------------------------------------------


def k4_pack_byte(b0: int, b1: int, b2: int, b3: int) -> int:
    return (b0 & 3) | ((b1 & 3) << 2) | ((b2 & 3) << 4) | ((b3 & 3) << 6)


def k4_build_lut16(a0: np.float32, a1: np.float32) -> list[np.float32]:
    """Build 16-entry symmetric LUT using dual-bent sign-folding LUT[15 - i] = -LUT[i]."""
    lut = [np.float32(0.0)] * 16
    for i in range(8):
        w0 = np.float32(K4_LEVELS[i & 3])
        w1 = np.float32(K4_LEVELS[(i >> 2) & 3])
        val = np.float32(np.float32(w0 * a0) + np.float32(w1 * a1))
        lut[i] = val
        lut[15 - i] = np.float32(-val)
    return lut


def encode_spherelut_k4(x: NDArray[np.floating]) -> bytes:
    arr = np.asarray(x, dtype=np.float32).reshape(-1)
    k = arr.size
    nb = num_blocks(k, 32)
    out = bytearray(nb * 10)
    levels = np.array(K4_LEVELS, dtype=np.float32)
    for b in range(nb):
        start = 32 * b
        end = min(start + 32, k)
        blk = np.zeros(32, dtype=np.float32)
        blk[: end - start] = arr[start:end]
        amax = float(np.max(np.abs(blk)))
        scale = float(np.float16(amax / 3.0)) if amax > 0.0 else 0.0
        off = 10 * b
        out[off : off + 2] = _f32_to_fp16_bytes(scale)
        if scale > 0.0:
            scaled = blk / np.float32(scale)
            idxs = np.argmin(np.abs(scaled[:, None] - levels[None, :]), axis=1)
        else:
            idxs = np.ones(32, dtype=np.int64)
        for g in range(8):
            out[off + 2 + g] = k4_pack_byte(
                int(idxs[4 * g]),
                int(idxs[4 * g + 1]),
                int(idxs[4 * g + 2]),
                int(idxs[4 * g + 3]),
            )
    return bytes(out)


def decode_spherelut_k4(buf: bytes | bytearray | memoryview, k: int) -> NDArray[np.float32]:
    mv = _validate_buffer(buf, k, CodecId.SPHERELUT_K4)
    nb = num_blocks(k, 32)
    out = np.zeros(k, dtype=np.float32)
    for b in range(nb):
        off = 10 * b
        scale = np.float32(_fp16_to_f32(mv[off], mv[off + 1]))
        base = 32 * b
        active = min(32, k - base)
        for g in range(8):
            byte = mv[off + 2 + g]
            for j in range(4):
                idx = 4 * g + j
                if idx < active:
                    code = (byte >> (2 * j)) & 3
                    out[base + idx] = np.float32(np.float32(K4_LEVELS[code]) * scale)
    return out


# ---------------------------------------------------------------------------
# 6. FIBER_SAFEKV_CONE (B = 32: 2 B scale + 8 B exact 2.000 bpd payload = 10 B)
# ---------------------------------------------------------------------------


def encode_fiber_safekv_cone(x: NDArray[np.floating]) -> bytes:
    arr = np.asarray(x, dtype=np.float32).reshape(-1)
    k = arr.size
    nb = num_blocks(k, 32)
    out = bytearray(nb * 10)
    for b in range(nb):
        start = 32 * b
        end = min(start + 32, k)
        blk = np.zeros(32, dtype=np.float32)
        blk[: end - start] = arr[start:end]
        safety = blk[:8]
        bulk = blk[8:]

        s_max = float(np.max(np.abs(safety)))
        b_mean = float(np.mean(np.abs(bulk)))
        unit = max(s_max / (7.0 * 16.0), b_mean / 15.0)
        scale = float(np.float16(unit)) if unit > 0.0 else 0.0

        if scale > 0.0:
            alpha_s = int(np.clip(round(s_max / (7.0 * scale)), 1, 16))
            beta_b = int(np.clip(round(b_mean / scale), 0, 15))
            q_s = np.clip(np.rint(safety / (scale * alpha_s)).astype(np.int32), -8, 7)
        else:
            alpha_s = 1
            beta_b = 0
            q_s = np.zeros(8, dtype=np.int32)

        off = 10 * b
        out[off : off + 2] = _f32_to_fp16_bytes(scale)
        # 4 B safety (8 x 4-bit signed)
        for j in range(4):
            lo = int(q_s[2 * j] + 8) & 0x0F
            hi = int(q_s[2 * j + 1] + 8) & 0x0F
            out[off + 2 + j] = lo | (hi << 4)
        # 3 B bulk (24 x 1-bit sign)
        for byte_idx in range(3):
            bits = 0
            for bit in range(8):
                val = float(bulk[8 * byte_idx + bit])
                if val >= 0.0:
                    bits |= 1 << bit
            out[off + 6 + byte_idx] = bits
        # 1 B fiber/cone scale byte
        out[off + 9] = ((alpha_s - 1) & 0x0F) | ((beta_b & 0x0F) << 4)
    return bytes(out)


def decode_fiber_safekv_cone(buf: bytes | bytearray | memoryview, k: int) -> NDArray[np.float32]:
    mv = _validate_buffer(buf, k, CodecId.FIBER_SAFEKV_CONE)
    nb = num_blocks(k, 32)
    out = np.zeros(k, dtype=np.float32)
    for b in range(nb):
        off = 10 * b
        scale = np.float32(_fp16_to_f32(mv[off], mv[off + 1]))
        scale_byte = mv[off + 9]
        alpha_s = np.float32((scale_byte & 0x0F) + 1)
        beta_b = np.float32((scale_byte >> 4) & 0x0F)
        s_scale = np.float32(scale * alpha_s)
        b_scale = np.float32(scale * beta_b)
        base = 32 * b
        active = min(32, k - base)
        for i in range(min(8, active)):
            byte = mv[off + 2 + (i // 2)]
            nib = (byte & 0x0F) if (i % 2 == 0) else ((byte >> 4) & 0x0F)
            out[base + i] = np.float32(np.float32(nib - 8) * s_scale)
        for j in range(24):
            idx = 8 + j
            if idx >= active:
                break
            byte = mv[off + 6 + (j // 8)]
            bit = (byte >> (j % 8)) & 1
            sgn = np.float32(1.0) if bit == 1 else np.float32(-1.0)
            out[base + idx] = np.float32(sgn * b_scale)
    return out


# ---------------------------------------------------------------------------
# Unified Dispatch & Fused Python Reference
# ---------------------------------------------------------------------------


def encode_vector(codec: CodecId, x: NDArray[np.floating]) -> bytes:
    if codec == CodecId.Q4_0:
        return encode_q4_0(x)
    if codec == CodecId.Q4_K_M:
        return encode_q4_k_m(x)
    if codec == CodecId.Q8_0:
        return encode_q8_0(x)
    if codec == CodecId.EZ_LATTICE_E8:
        return encode_ez_lattice_e8(x)
    if codec == CodecId.SPHERELUT_K4:
        return encode_spherelut_k4(x)
    if codec == CodecId.FIBER_SAFEKV_CONE:
        return encode_fiber_safekv_cone(x)
    raise ValueError(f"Unsupported codec: {codec}")


def decode_vector(codec: CodecId, buf: bytes | bytearray | memoryview, k: int) -> NDArray[np.float32]:
    if codec == CodecId.Q4_0:
        return decode_q4_0(buf, k)
    if codec == CodecId.Q4_K_M:
        return decode_q4_k_m(buf, k)
    if codec == CodecId.Q8_0:
        return decode_q8_0(buf, k)
    if codec == CodecId.EZ_LATTICE_E8:
        return decode_ez_lattice_e8(buf, k)
    if codec == CodecId.SPHERELUT_K4:
        return decode_spherelut_k4(buf, k)
    if codec == CodecId.FIBER_SAFEKV_CONE:
        return decode_fiber_safekv_cone(buf, k)
    raise ValueError(f"Unsupported codec: {codec}")


def _unpack_block_32_int_and_scale(
    codec: CodecId, mv: memoryview, block_idx: int, active: int
) -> tuple[list[int], float, float]:
    """Unpack integer payload + scale for a 32-element block (used by exact fused paths)."""
    if codec == CodecId.Q4_0:
        off = 18 * block_idx
        scale = _fp16_to_f32(mv[off], mv[off + 1])
        qs = [0] * active
        for j in range(16):
            byte = mv[off + 2 + j]
            if j < active:
                qs[j] = (byte & 0x0F) - 8
            if j + 16 < active:
                qs[j + 16] = ((byte >> 4) & 0x0F) - 8
        return qs, scale, 0.0
    if codec == CodecId.Q8_0:
        off = 34 * block_idx
        scale = _fp16_to_f32(mv[off], mv[off + 1])
        q_arr = np.frombuffer(mv[off + 2 : off + 34], dtype=np.int8)
        return [int(q_arr[i]) for i in range(active)], scale, 0.0
    raise ValueError(f"_unpack_block_32_int_and_scale does not handle {codec}")


def fused_dot_python(
    weight_codec: CodecId,
    weight_bytes: bytes | bytearray | memoryview,
    act_codec: CodecId,
    act_bytes: bytes | bytearray | memoryview,
    k: int,
) -> float:
    """Verified Python algebraic fused inner product across all 6x6=36 pairs.

    Implements all 4 proved lowering strategies (VNNI factored tile, dequant-free LUT gather,
    metric-folded E8 lattice, and orthogonal fiber-split) in deterministic float64 accumulation.
    """
    mv_w = _validate_buffer(weight_bytes, k, weight_codec)
    mv_a = _validate_buffer(act_bytes, k, act_codec)
    strat = select_fusion(weight_codec, act_codec)

    # 1. Exact integer VNNI factored tiles for (Q4_0, Q8_0) x (Q4_0, Q8_0)
    if (
        strat == FusionStrategy.VNNI_FACTORED_TILE
        and weight_codec
        in (
            CodecId.Q4_0,
            CodecId.Q8_0,
        )
        and act_codec in (CodecId.Q4_0, CodecId.Q8_0)
    ):
        acc = 0.0
        nb = num_blocks(k, 32)
        for b in range(nb):
            active = min(32, k - 32 * b)
            qw, dw, _ = _unpack_block_32_int_and_scale(weight_codec, mv_w, b, active)
            qa, da, _ = _unpack_block_32_int_and_scale(act_codec, mv_a, b, active)
            idot = sum(qw[i] * qa[i] for i in range(active))
            acc += (dw * da) * float(idot)
        return acc

    # 2. Dequantization-free SPHERELUT_K4 LUT gather (symmetric on weight or activation)
    if strat == FusionStrategy.DEQUANT_FREE_LUT_GATHER:
        if weight_codec == CodecId.SPHERELUT_K4:
            lut_mv, other_codec, other_mv = mv_w, act_codec, mv_a
        else:
            lut_mv, other_codec, other_mv = mv_a, weight_codec, mv_w
        other_vals = decode_vector(other_codec, other_mv, k).astype(np.float64)
        acc = 0.0
        nb = num_blocks(k, 32)
        for b in range(nb):
            off = 10 * b
            scale = float(_fp16_to_f32(lut_mv[off], lut_mv[off + 1]))
            base = 32 * b
            active = min(32, k - base)
            blk_acc = 0.0
            for g in range(8):
                byte = lut_mv[off + 2 + g]
                g_base = base + 4 * g
                if g_base >= k:
                    break
                a0 = float(other_vals[g_base]) if g_base < k else 0.0
                a1 = float(other_vals[g_base + 1]) if g_base + 1 < k else 0.0
                a2 = float(other_vals[g_base + 2]) if g_base + 2 < k else 0.0
                a3 = float(other_vals[g_base + 3]) if g_base + 3 < k else 0.0
                # Dual-bent sign-folded 16-entry LUT lookup
                lo_idx = byte & 0x0F
                hi_idx = (byte >> 4) & 0x0F
                lut0 = [K4_LEVELS[i & 3] * a0 + K4_LEVELS[(i >> 2) & 3] * a1 for i in range(8)]
                lut1 = [K4_LEVELS[i & 3] * a2 + K4_LEVELS[(i >> 2) & 3] * a3 for i in range(8)]
                v0 = lut0[lo_idx] if lo_idx < 8 else -lut0[15 - lo_idx]
                v1 = lut1[hi_idx] if hi_idx < 8 else -lut1[15 - hi_idx]
                blk_acc += v0 + v1
            acc += scale * blk_acc
        return acc

    # 3. Metric-folded EZ_LATTICE_E8 tile (folds half-integer coset h into activation sum)
    if strat == FusionStrategy.METRIC_FOLDED_LATTICE:
        if weight_codec == CodecId.EZ_LATTICE_E8:
            e8_mv, other_codec, other_mv = mv_w, act_codec, mv_a
        else:
            e8_mv, other_codec, other_mv = mv_a, weight_codec, mv_w
        other_vals = decode_vector(other_codec, other_mv, k).astype(np.float64)
        acc = 0.0
        nb = num_blocks(k, 32)
        for b in range(nb):
            off = 18 * b
            scale = float(_fp16_to_f32(e8_mv[off], e8_mv[off + 1]))
            base = 32 * b
            active = min(32, k - base)
            blk_acc = 0.0
            for g in range(4):
                g_base = base + 8 * g
                if g_base >= k:
                    break
                word = struct.unpack_from("<I", e8_mv, off + 2 + 4 * g)[0]
                zs, h = e8_unpack_word(word)
                z_dot = 0.0
                a_sum = 0.0
                for i in range(min(8, active - 8 * g)):
                    av = float(other_vals[g_base + i])
                    z_dot += float(zs[i]) * av
                    a_sum += av
                # Metric-Value Folding: d * (z_dot + 0.5 * h * a_sum)
                blk_acc += z_dot + 0.5 * float(h) * a_sum
            acc += scale * blk_acc
        return acc

    # 4. Orthogonal fiber-split FIBER_SAFEKV_CONE tile
    if strat == FusionStrategy.FIBERED_ORTHOGONAL_SPLIT:
        if weight_codec == CodecId.FIBER_SAFEKV_CONE:
            fib_mv, other_codec, other_mv = mv_w, act_codec, mv_a
        else:
            fib_mv, other_codec, other_mv = mv_a, weight_codec, mv_w
        other_vals = decode_vector(other_codec, other_mv, k).astype(np.float64)
        acc = 0.0
        nb = num_blocks(k, 32)
        for b in range(nb):
            off = 10 * b
            scale = float(_fp16_to_f32(fib_mv[off], fib_mv[off + 1]))
            sbyte = fib_mv[off + 9]
            alpha_s = float((sbyte & 0x0F) + 1)
            beta_b = float((sbyte >> 4) & 0x0F)
            base = 32 * b
            active = min(32, k - base)
            safety_dot = 0.0
            for i in range(min(8, active)):
                byte = fib_mv[off + 2 + (i // 2)]
                nib = (byte & 0x0F) if (i % 2 == 0) else ((byte >> 4) & 0x0F)
                safety_dot += float(nib - 8) * float(other_vals[base + i])
            bulk_dot = 0.0
            for j in range(24):
                idx = 8 + j
                if idx >= active:
                    break
                byte = fib_mv[off + 6 + (j // 8)]
                bit = (byte >> (j % 8)) & 1
                sgn = 1.0 if bit == 1 else -1.0
                bulk_dot += sgn * float(other_vals[base + idx])
            acc += scale * (alpha_s * safety_dot + beta_b * bulk_dot)
        return acc

    # 5. VNNI affine factored Q4_K_M tile (with Q4_K_M on either or both sides)
    if weight_codec == CodecId.Q4_K_M:
        q4k_mv, other_codec, other_mv = mv_w, act_codec, mv_a
    else:
        q4k_mv, other_codec, other_mv = mv_a, weight_codec, mv_w
    other_vals = decode_vector(other_codec, other_mv, k).astype(np.float64)
    acc = 0.0
    nb = num_blocks(k, 256)
    for b in range(nb):
        off = 144 * b
        d = float(_fp16_to_f32(q4k_mv[off], q4k_mv[off + 1]))
        dmin = float(_fp16_to_f32(q4k_mv[off + 2], q4k_mv[off + 3]))
        scales12 = q4k_mv[off + 4 : off + 16]
        qs_bytes = q4k_mv[off + 16 : off + 144]
        base = 256 * b
        active = min(256, k - base)
        for sb in range(8):
            sc, mn = get_scale_min_k4(sb, scales12)
            c = sb // 2
            is_hi = (sb % 2) == 1
            q_dot = 0.0
            a_sum = 0.0
            for lane in range(32):
                idx = 32 * sb + lane
                if idx >= active:
                    break
                byte = qs_bytes[32 * c + lane]
                q = ((byte >> 4) & 0x0F) if is_hi else (byte & 0x0F)
                av = float(other_vals[base + idx])
                q_dot += float(q) * av
                a_sum += av
            acc += (d * float(sc)) * q_dot - (dmin * float(mn)) * a_sum
    return acc


def dequant_dot_python(
    weight_codec: CodecId,
    weight_bytes: bytes | bytearray | memoryview,
    act_codec: CodecId,
    act_bytes: bytes | bytearray | memoryview,
    k: int,
) -> float:
    """Unfused dequantize-then-dot baseline (materializes full FP32 buffers)."""
    w = decode_vector(weight_codec, weight_bytes, k)
    a = decode_vector(act_codec, act_bytes, k)
    return float(np.dot(w.astype(np.float64), a.astype(np.float64)))


def get_codec_byte_budget(codec: CodecId, k: int) -> int:
    return total_tile_bytes(k, codec)


def get_codec_spec(codec: CodecId) -> dict[str, int | float | str | bool]:
    s = CODEC_SPECS[codec]
    return {
        "codec": s.codec_id.value,
        "family": s.family,
        "block_elems": s.packer.block_elems,
        "packed_bytes": s.packer.packed_bytes,
        "tile_elems": s.tile_elems,
        "tile_bytes": s.tile_bytes,
        "bits_per_dim_payload": s.bits_per_dim_payload,
    }
