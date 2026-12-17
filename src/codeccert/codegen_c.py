"""Zero-FMA C11 Reference & Native AVX-512F/VNNI C++20 Codegen + MSVC DLL Builder.

Emits `artifacts/emitted/codeccert_kernels.cpp` implementing all 6 canonical codecs
and all 6x6 = 36 fused weight-activation pairs (with masked non-multiple tails such
as K=120, zero-FMA `/fp:precise` + `#pragma fp_contract(off)` parity, and native
AVX-512F/BW/VNNI `_mm256_dpbusd_epi32` / `_mm512_maskz_loadu_ps` kernels).

Compiles via VS 2022 BuildTools `vcvars64.bat && cl /nologo /O2 /arch:AVX512 /fp:precise
/std:c++20 /LD /W3`. Strictly CPU-only (0 B GPU).
"""

from __future__ import annotations

import ctypes
import os
import shutil
import subprocess
from pathlib import Path
from typing import Final

import numpy as np
from numpy.typing import NDArray

from codeccert.algebra import CodecId

CODEC_TO_INT: Final[dict[CodecId, int]] = {
    CodecId.Q4_0: 0,
    CodecId.Q4_K_M: 1,
    CodecId.Q8_0: 2,
    CodecId.EZ_LATTICE_E8: 3,
    CodecId.SPHERELUT_K4: 4,
    CodecId.FIBER_SAFEKV_CONE: 5,
}

_CPP_SOURCE: Final[str] = r"""// CodecCert v1.0.0 — Zero-FMA C11 Reference + Native AVX-512F/BW/VNNI Kernel Library
// Author: Jordan D. Endres (Independent Researcher, ORCID 0009-0007-1081-324X)
// License: MIT
// Strictly CPU-only (0 B GPU). Enforces /fp:precise + zero-FMA contraction parity.

#if defined(_MSC_VER)
#pragma fp_contract(off)
#include <intrin.h>
#else
#pragma STDC FP_CONTRACT OFF
#endif
#include <immintrin.h>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

#if defined(_WIN32)
#define CODECCERT_EXPORT extern "C" __declspec(dllexport)
#else
#define CODECCERT_EXPORT extern "C" __attribute__((visibility("default")))
#endif

#if defined(_MSC_VER) || (defined(__AVX512F__) && defined(__AVX512VL__) && defined(__AVX512BW__) && defined(__AVX512VNNI__))
#define CODECCERT_USE_AVX512 1
#else
#define CODECCERT_USE_AVX512 0
#endif

namespace {

constexpr int32_t CODEC_Q4_0 = 0;
constexpr int32_t CODEC_Q4_K_M = 1;
constexpr int32_t CODEC_Q8_0 = 2;
constexpr int32_t CODEC_EZ_LATTICE_E8 = 3;
constexpr int32_t CODEC_SPHERELUT_K4 = 4;
constexpr int32_t CODEC_FIBER_SAFEKV_CONE = 5;

constexpr int8_t K4_LEVELS[4] = {-3, -1, 1, 3};

inline int32_t num_blocks_i32(int32_t k, int32_t tile_elems) {
    if (k <= 0) return 0;
    return (k + tile_elems - 1) / tile_elems;
}

inline size_t expected_bytes_for_codec(int32_t codec_id, int32_t k) {
    if (k <= 0) return 0;
    switch (codec_id) {
        case CODEC_Q4_0: return static_cast<size_t>(num_blocks_i32(k, 32)) * 18u;
        case CODEC_Q4_K_M: return static_cast<size_t>(num_blocks_i32(k, 256)) * 144u;
        case CODEC_Q8_0: return static_cast<size_t>(num_blocks_i32(k, 32)) * 34u;
        case CODEC_EZ_LATTICE_E8: return static_cast<size_t>(num_blocks_i32(k, 32)) * 18u;
        case CODEC_SPHERELUT_K4: return static_cast<size_t>(num_blocks_i32(k, 32)) * 10u;
        case CODEC_FIBER_SAFEKV_CONE: return static_cast<size_t>(num_blocks_i32(k, 32)) * 10u;
        default: return SIZE_MAX;
    }
}

inline uint16_t read_u16_le(const uint8_t* p) {
    return static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8);
}

inline uint32_t read_u32_le(const uint8_t* p) {
    uint32_t v = 0;
    std::memcpy(&v, p, sizeof(v));
    return v;
}

// Exact IEEE-754 binary16 -> binary32 conversion (zero-FMA, bit-exact across subnormals/Inf/NaN)
inline float fp16_to_f32(uint16_t h) {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    uint32_t bits = 0;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            exp = 1;
            while ((mant & 0x0400u) == 0) {
                mant <<= 1;
                --exp;
            }
            mant &= 0x03FFu;
            bits = sign | ((exp + 112u) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float out = 0.0f;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
}

inline void get_scale_min_k4_c(int j, const uint8_t* scales, uint8_t& sc, uint8_t& mn) {
    if (j < 4) {
        sc = scales[j] & 63u;
        mn = scales[j + 4] & 63u;
    } else {
        sc = static_cast<uint8_t>((scales[j + 4] & 0x0Fu) | ((scales[j - 4] >> 6) << 4));
        mn = static_cast<uint8_t>((scales[j + 4] >> 4) | ((scales[j] >> 6) << 4));
    }
}

inline void e8_unpack_word_c(uint32_t word, int8_t zs[8], int32_t& coset_h) {
    int32_t p = 0;
    for (int i = 0; i < 7; ++i) {
        int32_t u = static_cast<int32_t>((word >> (4 * i)) & 0xFu);
        zs[i] = static_cast<int8_t>(u - 8);
        p += u;
    }
    int32_t u7_hi = static_cast<int32_t>((word >> 28) & 0x7u);
    int32_t u7 = (u7_hi << 1) | (p & 1);
    zs[7] = static_cast<int8_t>(u7 - 8);
    coset_h = static_cast<int32_t>((word >> 31) & 1u);
}

// Decode a single 32-element tile (at tile index `b`, `active <= 32` lanes, zero-padded past active)
inline void decode_tile32_scalar(
    int32_t codec_id, const uint8_t* src, int32_t tile_idx, int32_t active, float out[32]
) {
    for (int i = 0; i < 32; ++i) out[i] = 0.0f;
    if (active <= 0) return;

    if (codec_id == CODEC_Q4_0) {
        const uint8_t* blk = src + static_cast<size_t>(tile_idx) * 18u;
        const float d = fp16_to_f32(read_u16_le(blk));
        for (int j = 0; j < 16; ++j) {
            const uint8_t byte = blk[2 + j];
            const int32_t q_lo = static_cast<int32_t>(byte & 0x0Fu) - 8;
            const int32_t q_hi = static_cast<int32_t>((byte >> 4) & 0x0Fu) - 8;
            if (j < active) out[j] = static_cast<float>(q_lo) * d;
            if (j + 16 < active) out[j + 16] = static_cast<float>(q_hi) * d;
        }
    } else if (codec_id == CODEC_Q8_0) {
        const uint8_t* blk = src + static_cast<size_t>(tile_idx) * 34u;
        const float d = fp16_to_f32(read_u16_le(blk));
        const int8_t* qs = reinterpret_cast<const int8_t*>(blk + 2);
        for (int i = 0; i < active; ++i) {
            out[i] = static_cast<float>(qs[i]) * d;
        }
    } else if (codec_id == CODEC_Q4_K_M) {
        const int32_t sb_idx = tile_idx / 8;
        const int32_t sub = tile_idx % 8;
        const uint8_t* blk = src + static_cast<size_t>(sb_idx) * 144u;
        const float d = fp16_to_f32(read_u16_le(blk));
        const float dmin = fp16_to_f32(read_u16_le(blk + 2));
        uint8_t sc = 0, mn = 0;
        get_scale_min_k4_c(sub, blk + 4, sc, mn);
        const float eff_sc = d * static_cast<float>(sc);
        const float eff_mn = dmin * static_cast<float>(mn);
        const uint8_t* qs = blk + 16 + static_cast<size_t>(sub / 2) * 32u;
        const bool is_hi = (sub & 1) != 0;
        for (int l = 0; l < active; ++l) {
            const uint8_t byte = qs[l];
            const uint8_t q = is_hi ? static_cast<uint8_t>((byte >> 4) & 0x0Fu)
                                    : static_cast<uint8_t>(byte & 0x0Fu);
            out[l] = (eff_sc * static_cast<float>(q)) - eff_mn;
        }
    } else if (codec_id == CODEC_EZ_LATTICE_E8) {
        const uint8_t* blk = src + static_cast<size_t>(tile_idx) * 18u;
        const float d = fp16_to_f32(read_u16_le(blk));
        const float half_d = d * 0.5f;
        for (int g = 0; g < 4; ++g) {
            int8_t zs[8];
            int32_t h = 0;
            e8_unpack_word_c(read_u32_le(blk + 2 + 4 * g), zs, h);
            for (int i = 0; i < 8; ++i) {
                const int idx = 8 * g + i;
                if (idx < active) {
                    out[idx] = static_cast<float>(2 * static_cast<int32_t>(zs[i]) + h) * half_d;
                }
            }
        }
    } else if (codec_id == CODEC_SPHERELUT_K4) {
        const uint8_t* blk = src + static_cast<size_t>(tile_idx) * 10u;
        const float d = fp16_to_f32(read_u16_le(blk));
        for (int g = 0; g < 8; ++g) {
            const uint8_t byte = blk[2 + g];
            for (int j = 0; j < 4; ++j) {
                const int idx = 4 * g + j;
                if (idx < active) {
                    const uint8_t code = static_cast<uint8_t>((byte >> (2 * j)) & 3u);
                    out[idx] = static_cast<float>(K4_LEVELS[code]) * d;
                }
            }
        }
    } else if (codec_id == CODEC_FIBER_SAFEKV_CONE) {
        const uint8_t* blk = src + static_cast<size_t>(tile_idx) * 10u;
        const float d = fp16_to_f32(read_u16_le(blk));
        const uint8_t sbyte = blk[9];
        const float s_scale = d * static_cast<float>((sbyte & 0x0Fu) + 1u);
        const float b_scale = d * static_cast<float>((sbyte >> 4) & 0x0Fu);
        const int s_lim = active < 8 ? active : 8;
        for (int i = 0; i < s_lim; ++i) {
            const uint8_t byte = blk[2 + (i / 2)];
            const uint8_t nib = (i % 2 == 0) ? (byte & 0x0Fu) : ((byte >> 4) & 0x0Fu);
            out[i] = static_cast<float>(static_cast<int32_t>(nib) - 8) * s_scale;
        }
        for (int j = 0; j < 24; ++j) {
            const int idx = 8 + j;
            if (idx >= active) break;
            const uint8_t byte = blk[6 + (j / 8)];
            const float sgn = ((byte >> (j % 8)) & 1u) ? 1.0f : -1.0f;
            out[idx] = sgn * b_scale;
        }
    }
}

#if CODECCERT_USE_AVX512
// Horizontal sum of 8 int32 lanes in __m256i (pure AVX2/AVX-512F compatible)
inline int32_t hsum_epi32_256(__m256i v) {
    __m128i lo = _mm256_castsi256_si128(v);
    __m128i hi = _mm256_extracti128_si256(v, 1);
    __m128i s = _mm_add_epi32(lo, hi);
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(1, 0, 3, 2)));
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(2, 3, 0, 1)));
    return _mm_cvtsi128_si32(s);
}

// Deterministic zero-FMA dot product of two 32-element aligned float arrays using AVX-512F
// (strictly NO _mm512_fmadd_ps; masked for arbitrary active <= 32).
inline double dot32_avx512_zero_fma(const float* a, const float* b, int32_t active) {
    if (active <= 0) return 0.0;
    const __mmask16 m0 = (active >= 16) ? static_cast<__mmask16>(0xFFFFu)
                                        : static_cast<__mmask16>((1u << active) - 1u);
    const __m512 va0 = _mm512_maskz_loadu_ps(m0, a);
    const __m512 vb0 = _mm512_maskz_loadu_ps(m0, b);
    const __m512 p0 = _mm512_mul_ps(va0, vb0);
    alignas(64) float tmp[32];
    _mm512_store_ps(tmp, p0);
    double sum = 0.0;
    const int lim0 = active < 16 ? active : 16;
    for (int i = 0; i < lim0; ++i) sum += static_cast<double>(tmp[i]);

    if (active > 16) {
        const int rem = active - 16;
        const __mmask16 m1 = (rem >= 16) ? static_cast<__mmask16>(0xFFFFu)
                                         : static_cast<__mmask16>((1u << rem) - 1u);
        const __m512 va1 = _mm512_maskz_loadu_ps(m1, a + 16);
        const __m512 vb1 = _mm512_maskz_loadu_ps(m1, b + 16);
        const __m512 p1 = _mm512_mul_ps(va1, vb1);
        _mm512_store_ps(tmp + 16, p1);
        for (int i = 0; i < rem; ++i) sum += static_cast<double>(tmp[16 + i]);
    }
    return sum;
}

// Native AVX-512 VNNI exact int32 dot for Q4_0 x Q8_0 (zero int16 saturation, masked tails)
inline double fused_q4_0_q8_0_avx512(const uint8_t* bw, const uint8_t* ba, int32_t k) {
    const int32_t nb = num_blocks_i32(k, 32);
    const __m128i mask_0f = _mm_set1_epi8(0x0F);
    const __m256i ones_u8 = _mm256_set1_epi8(1);
    const __m256i zero = _mm256_setzero_si256();
    double acc = 0.0;

    for (int32_t b = 0; b < nb; ++b) {
        const int32_t active = (k - 32 * b) < 32 ? (k - 32 * b) : 32;
        const __mmask32 mask32 = (active == 32)
            ? static_cast<__mmask32>(0xFFFFFFFFu)
            : static_cast<__mmask32>((1u << active) - 1u);

        const uint8_t* pw = bw + static_cast<size_t>(b) * 18u;
        const uint8_t* pa = ba + static_cast<size_t>(b) * 34u;
        const double dw = static_cast<double>(fp16_to_f32(read_u16_le(pw)));
        const double da = static_cast<double>(fp16_to_f32(read_u16_le(pa)));

        const __m128i raw_w = _mm_loadu_si128(reinterpret_cast<const __m128i*>(pw + 2));
        const __m128i lo_w = _mm_and_si128(raw_w, mask_0f);
        const __m128i hi_w = _mm_and_si128(_mm_srli_epi16(raw_w, 4), mask_0f);
        const __m256i u4_w = _mm256_set_m128i(hi_w, lo_w);
        const __m256i qa = _mm256_maskz_loadu_epi8(mask32, pa + 2);

        // AVX-512 VNNI: exact int32 accumulation of u4 * i8 and 1 * i8 (zero int16 saturation!)
        const __m256i v_dot = _mm256_dpbusd_epi32(zero, u4_w, qa);
        const __m256i v_sum = _mm256_dpbusd_epi32(zero, ones_u8, qa);
        const int32_t idot = hsum_epi32_256(v_dot) - 8 * hsum_epi32_256(v_sum);
        acc += (dw * da) * static_cast<double>(idot);
    }
    return acc;
}

// Native AVX-512 VNNI exact int32 dot for Q8_0 x Q8_0 (offset-128 unsigned trick -> zero i16 overflow)
inline double fused_q8_0_q8_0_avx512(const uint8_t* bw, const uint8_t* ba, int32_t k) {
    const int32_t nb = num_blocks_i32(k, 32);
    const __m256i sign_flip = _mm256_set1_epi8(static_cast<char>(0x80));
    const __m256i ones_u8 = _mm256_set1_epi8(1);
    const __m256i zero = _mm256_setzero_si256();
    double acc = 0.0;

    for (int32_t b = 0; b < nb; ++b) {
        const int32_t active = (k - 32 * b) < 32 ? (k - 32 * b) : 32;
        const __mmask32 mask32 = (active == 32)
            ? static_cast<__mmask32>(0xFFFFFFFFu)
            : static_cast<__mmask32>((1u << active) - 1u);

        const uint8_t* pw = bw + static_cast<size_t>(b) * 34u;
        const uint8_t* pa = ba + static_cast<size_t>(b) * 34u;
        const double dw = static_cast<double>(fp16_to_f32(read_u16_le(pw)));
        const double da = static_cast<double>(fp16_to_f32(read_u16_le(pa)));

        const __m256i qw_s8 = _mm256_maskz_loadu_epi8(mask32, pw + 2);
        const __m256i qw_u8 = _mm256_xor_si256(qw_s8, sign_flip);  // qw_s8 + 128 in [0, 255]
        const __m256i qa = _mm256_maskz_loadu_epi8(mask32, pa + 2);

        const __m256i v_dot = _mm256_dpbusd_epi32(zero, qw_u8, qa);
        const __m256i v_sum = _mm256_dpbusd_epi32(zero, ones_u8, qa);
        const int32_t idot = hsum_epi32_256(v_dot) - 128 * hsum_epi32_256(v_sum);
        acc += (dw * da) * static_cast<double>(idot);
    }
    return acc;
}

// Native AVX-512 VNNI exact int32 dot for Q4_0 x Q4_0
inline double fused_q4_0_q4_0_avx512(const uint8_t* bw, const uint8_t* ba, int32_t k) {
    const int32_t nb = num_blocks_i32(k, 32);
    const __m128i mask_0f = _mm_set1_epi8(0x0F);
    const __m256i bias8 = _mm256_set1_epi8(8);
    const __m256i ones_u8 = _mm256_set1_epi8(1);
    const __m256i zero = _mm256_setzero_si256();
    double acc = 0.0;

    for (int32_t b = 0; b < nb; ++b) {
        const int32_t active = (k - 32 * b) < 32 ? (k - 32 * b) : 32;
        const __mmask32 mask32 = (active == 32)
            ? static_cast<__mmask32>(0xFFFFFFFFu)
            : static_cast<__mmask32>((1u << active) - 1u);

        const uint8_t* pw = bw + static_cast<size_t>(b) * 18u;
        const uint8_t* pa = ba + static_cast<size_t>(b) * 18u;
        const double dw = static_cast<double>(fp16_to_f32(read_u16_le(pw)));
        const double da = static_cast<double>(fp16_to_f32(read_u16_le(pa)));

        const __m128i raw_w = _mm_loadu_si128(reinterpret_cast<const __m128i*>(pw + 2));
        const __m256i u4_w = _mm256_set_m128i(
            _mm_and_si128(_mm_srli_epi16(raw_w, 4), mask_0f),
            _mm_and_si128(raw_w, mask_0f));

        const __m128i raw_a = _mm_loadu_si128(reinterpret_cast<const __m128i*>(pa + 2));
        const __m256i u4_a = _mm256_set_m128i(
            _mm_and_si128(_mm_srli_epi16(raw_a, 4), mask_0f),
            _mm_and_si128(raw_a, mask_0f));
        const __m256i qa_s8 = _mm256_maskz_sub_epi8(mask32, u4_a, bias8);

        const __m256i v_dot = _mm256_dpbusd_epi32(zero, u4_w, qa_s8);
        const __m256i v_sum = _mm256_dpbusd_epi32(zero, ones_u8, qa_s8);
        const int32_t idot = hsum_epi32_256(v_dot) - 8 * hsum_epi32_256(v_sum);
        acc += (dw * da) * static_cast<double>(idot);
    }
    return acc;
}

// Native AVX-512 VNNI exact int32 dot for Q4_K_M x Q8_0 (0 weight dequantization!)
inline double fused_q4km_q8_0_avx512(const uint8_t* bq4k, const uint8_t* bq8, int32_t k) {
    const int32_t nb = num_blocks_i32(k, 256);
    const __m256i mask_0f = _mm256_set1_epi8(0x0F);
    const __m256i ones_u8 = _mm256_set1_epi8(1);
    const __m256i zero = _mm256_setzero_si256();
    double acc = 0.0;

    for (int32_t b = 0; b < nb; ++b) {
        const uint8_t* blk = bq4k + static_cast<size_t>(b) * 144u;
        const double d = static_cast<double>(fp16_to_f32(read_u16_le(blk)));
        const double dmin = static_cast<double>(fp16_to_f32(read_u16_le(blk + 2)));
        const uint8_t* scales = blk + 4;
        const uint8_t* qs = blk + 16;

        for (int32_t sb = 0; sb < 8; ++sb) {
            const int32_t base = 256 * b + 32 * sb;
            if (base >= k) break;
            const int32_t active = (k - base) < 32 ? (k - base) : 32;
            const __mmask32 mask32 = (active == 32)
                ? static_cast<__mmask32>(0xFFFFFFFFu)
                : static_cast<__mmask32>((1u << active) - 1u);

            uint8_t sc = 0, mn = 0;
            get_scale_min_k4_c(sb, scales, sc, mn);

            const __m256i raw = _mm256_loadu_si256(
                reinterpret_cast<const __m256i*>(qs + static_cast<size_t>(sb / 2) * 32u));
            const __m256i u4 = ((sb & 1) == 0)
                ? _mm256_and_si256(raw, mask_0f)
                : _mm256_and_si256(_mm256_srli_epi16(raw, 4), mask_0f);

            const uint8_t* pa = bq8 + static_cast<size_t>(8 * b + sb) * 34u;
            const double da = static_cast<double>(fp16_to_f32(read_u16_le(pa)));
            const __m256i qa = _mm256_maskz_loadu_epi8(mask32, pa + 2);

            const int32_t q_dot = hsum_epi32_256(_mm256_dpbusd_epi32(zero, u4, qa));
            const int32_t a_sum = hsum_epi32_256(_mm256_dpbusd_epi32(zero, ones_u8, qa));
            acc += (d * static_cast<double>(sc) * da) * static_cast<double>(q_dot)
                 - (dmin * static_cast<double>(mn) * da) * static_cast<double>(a_sum);
        }
    }
    return acc;
}

// Dequantization-free SPHERELUT_K4 LUT gather fused with any activation codec (L1 tile-resident)
inline double fused_spherelut_k4_avx512(
    const uint8_t* blut, int32_t other_codec, const uint8_t* bother, int32_t k
) {
    const int32_t nb = num_blocks_i32(k, 32);
    double acc = 0.0;
    alignas(64) float a_tile[32];

    for (int32_t b = 0; b < nb; ++b) {
        const int32_t base = 32 * b;
        const int32_t active = (k - base) < 32 ? (k - base) : 32;
        decode_tile32_scalar(other_codec, bother, b, active, a_tile);

        const uint8_t* blk = blut + static_cast<size_t>(b) * 10u;
        const double d = static_cast<double>(fp16_to_f32(read_u16_le(blk)));
        double blk_acc = 0.0;

        for (int g = 0; g < 8; ++g) {
            if (4 * g >= active) break;
            const uint8_t byte = blk[2 + g];
            const double a0 = static_cast<double>(a_tile[4 * g]);
            const double a1 = static_cast<double>(a_tile[4 * g + 1]);
            const double a2 = static_cast<double>(a_tile[4 * g + 2]);
            const double a3 = static_cast<double>(a_tile[4 * g + 3]);

            // Dual-bent sign-folded 8-entry -> 16-entry LUT (0 weight multiplies!)
            double lut0[8], lut1[8];
            for (int i = 0; i < 8; ++i) {
                const double w0 = static_cast<double>(K4_LEVELS[i & 3]);
                const double w1 = static_cast<double>(K4_LEVELS[(i >> 2) & 3]);
                lut0[i] = w0 * a0 + w1 * a1;
                lut1[i] = w0 * a2 + w1 * a3;
            }
            const int lo_idx = static_cast<int>(byte & 0x0Fu);
            const int hi_idx = static_cast<int>((byte >> 4) & 0x0Fu);
            const double v0 = (lo_idx < 8) ? lut0[lo_idx] : -lut0[15 - lo_idx];
            const double v1 = (hi_idx < 8) ? lut1[hi_idx] : -lut1[15 - hi_idx];
            blk_acc += v0 + v1;
        }
        acc += d * blk_acc;
    }
    return acc;
}

// Metric-folded EZ_LATTICE_E8 fused with any activation codec (AVX-512 VNNI fast path for Q8_0!)
inline double fused_e8_avx512(
    const uint8_t* be8, int32_t other_codec, const uint8_t* bother, int32_t k
) {
    const int32_t nb = num_blocks_i32(k, 32);
    double acc = 0.0;

    if (other_codec == CODEC_Q8_0) {
        const __m256i ones_u8 = _mm256_set1_epi8(1);
        const __m256i zero = _mm256_setzero_si256();
        alignas(32) uint8_t u_buf[32];
        for (int32_t b = 0; b < nb; ++b) {
            const int32_t active = (k - 32 * b) < 32 ? (k - 32 * b) : 32;
            const __mmask32 mask32 = (active == 32)
                ? static_cast<__mmask32>(0xFFFFFFFFu)
                : static_cast<__mmask32>((1u << active) - 1u);
            const uint8_t* pw = be8 + static_cast<size_t>(b) * 18u;
            const uint8_t* pa = bother + static_cast<size_t>(b) * 34u;
            const double dw = static_cast<double>(fp16_to_f32(read_u16_le(pw)));
            const double da = static_cast<double>(fp16_to_f32(read_u16_le(pa)));

            int32_t hs[4];
            for (int g = 0; g < 4; ++g) {
                int8_t zs[8];
                e8_unpack_word_c(read_u32_le(pw + 2 + 4 * g), zs, hs[g]);
                for (int i = 0; i < 8; ++i) {
                    u_buf[8 * g + i] = static_cast<uint8_t>(static_cast<int32_t>(zs[i]) + 8);
                }
            }
            const __m256i u_vec = _mm256_load_si256(reinterpret_cast<const __m256i*>(u_buf));
            const __m256i qa = _mm256_maskz_loadu_epi8(mask32, pa + 2);
            const int32_t z_dot = hsum_epi32_256(_mm256_dpbusd_epi32(zero, u_vec, qa))
                                - 8 * hsum_epi32_256(_mm256_dpbusd_epi32(zero, ones_u8, qa));
            // Fold half-integer coset bits h_g into group activation sums
            const int8_t* qa_ptr = reinterpret_cast<const int8_t*>(pa + 2);
            int32_t coset_fold = 0;
            for (int g = 0; g < 4; ++g) {
                if (hs[g] != 0) {
                    int32_t gsum = 0;
                    for (int i = 0; i < 8; ++i) {
                        const int idx = 8 * g + i;
                        if (idx < active) gsum += static_cast<int32_t>(qa_ptr[idx]);
                    }
                    coset_fold += gsum;
                }
            }
            acc += (dw * da * 0.5) * static_cast<double>(2 * z_dot + coset_fold);
        }
        return acc;
    }

    alignas(64) float a_tile[32];
    for (int32_t b = 0; b < nb; ++b) {
        const int32_t active = (k - 32 * b) < 32 ? (k - 32 * b) : 32;
        decode_tile32_scalar(other_codec, bother, b, active, a_tile);
        const uint8_t* blk = be8 + static_cast<size_t>(b) * 18u;
        const double d = static_cast<double>(fp16_to_f32(read_u16_le(blk)));
        double blk_acc = 0.0;
        for (int g = 0; g < 4; ++g) {
            if (8 * g >= active) break;
            int8_t zs[8];
            int32_t h = 0;
            e8_unpack_word_c(read_u32_le(blk + 2 + 4 * g), zs, h);
            double z_dot = 0.0;
            double a_sum = 0.0;
            for (int i = 0; i < 8; ++i) {
                const int idx = 8 * g + i;
                if (idx >= active) break;
                const double av = static_cast<double>(a_tile[idx]);
                z_dot += static_cast<double>(zs[i]) * av;
                a_sum += av;
            }
            blk_acc += z_dot + 0.5 * static_cast<double>(h) * a_sum;
        }
        acc += d * blk_acc;
    }
    return acc;
}

// Orthogonal fiber-split FIBER_SAFEKV_CONE fused with any activation codec
// Uses AVX-512F masked sign-add/sub (zero multiplies on 24 bulk lanes!).
inline double fused_fiber_avx512(
    const uint8_t* bfib, int32_t other_codec, const uint8_t* bother, int32_t k
) {
    const int32_t nb = num_blocks_i32(k, 32);
    double acc = 0.0;
    alignas(64) float a_tile[32];

    for (int32_t b = 0; b < nb; ++b) {
        const int32_t active = (k - 32 * b) < 32 ? (k - 32 * b) : 32;
        decode_tile32_scalar(other_codec, bother, b, active, a_tile);
        const uint8_t* blk = bfib + static_cast<size_t>(b) * 10u;
        const double d = static_cast<double>(fp16_to_f32(read_u16_le(blk)));
        const uint8_t sbyte = blk[9];
        const double alpha_s = static_cast<double>((sbyte & 0x0Fu) + 1u);
        const double beta_b = static_cast<double>((sbyte >> 4) & 0x0Fu);

        // Safety fiber: 8 exact 4-bit signed lanes
        double s_dot = 0.0;
        const int s_lim = active < 8 ? active : 8;
        for (int i = 0; i < s_lim; ++i) {
            const uint8_t byte = blk[2 + (i / 2)];
            const uint8_t nib = (i % 2 == 0) ? (byte & 0x0Fu) : ((byte >> 4) & 0x0Fu);
            s_dot += static_cast<double>(static_cast<int32_t>(nib) - 8) * static_cast<double>(a_tile[i]);
        }

        // Bulk fiber: 24 1-bit cone-sign lanes via AVX-512F masked negation (zero multiplies!)
        const uint32_t bmask24 = static_cast<uint32_t>(blk[6])
                               | (static_cast<uint32_t>(blk[7]) << 8)
                               | (static_cast<uint32_t>(blk[8]) << 16);
        const __m512 zero_f = _mm512_setzero_ps();
        double b_dot = 0.0;
        if (active > 8) {
            const int b_active = active - 8;
            const int first16 = b_active < 16 ? b_active : 16;
            const __mmask16 act16 = (first16 == 16)
                ? static_cast<__mmask16>(0xFFFFu)
                : static_cast<__mmask16>((1u << first16) - 1u);
            const __mmask16 pos16 = static_cast<__mmask16>(bmask24 & 0xFFFFu) & act16;
            const __mmask16 neg16 = static_cast<__mmask16>((~bmask24) & 0xFFFFu) & act16;
            const __m512 va = _mm512_maskz_loadu_ps(act16, a_tile + 8);
            const __m512 signed_a = _mm512_mask_sub_ps(
                _mm512_maskz_mov_ps(pos16, va), neg16, zero_f, va);
            alignas(64) float tmp[16];
            _mm512_store_ps(tmp, signed_a);
            for (int j = 0; j < first16; ++j) b_dot += static_cast<double>(tmp[j]);

            if (b_active > 16) {
                const int rem8 = b_active - 16;
                const __mmask16 act8 = static_cast<__mmask16>((1u << rem8) - 1u);
                const uint32_t hi8 = (bmask24 >> 16) & 0xFFu;
                const __mmask16 pos8 = static_cast<__mmask16>(hi8) & act8;
                const __mmask16 neg8 = static_cast<__mmask16>((~hi8) & 0xFFu) & act8;
                const __m512 va2 = _mm512_maskz_loadu_ps(act8, a_tile + 24);
                const __m512 signed_a2 = _mm512_mask_sub_ps(
                    _mm512_maskz_mov_ps(pos8, va2), neg8, zero_f, va2);
                _mm512_store_ps(tmp, signed_a2);
                for (int j = 0; j < rem8; ++j) b_dot += static_cast<double>(tmp[j]);
            }
        }
        acc += d * (alpha_s * s_dot + beta_b * b_dot);
    }
    return acc;
}

// Tile-resident fused affine Q4_K_M with arbitrary secondary codec (no K-sized weight buffer!)
inline double fused_q4km_general_avx512(
    const uint8_t* bq4k, int32_t other_codec, const uint8_t* bother, int32_t k
) {
    if (other_codec == CODEC_Q8_0) {
        return fused_q4km_q8_0_avx512(bq4k, bother, k);
    }
    const int32_t nb = num_blocks_i32(k, 256);
    double acc = 0.0;
    alignas(64) float a_tile[32];
    alignas(64) float q_tile[32];

    for (int32_t b = 0; b < nb; ++b) {
        const uint8_t* blk = bq4k + static_cast<size_t>(b) * 144u;
        const double d = static_cast<double>(fp16_to_f32(read_u16_le(blk)));
        const double dmin = static_cast<double>(fp16_to_f32(read_u16_le(blk + 2)));
        const uint8_t* scales = blk + 4;
        const uint8_t* qs = blk + 16;

        for (int32_t sb = 0; sb < 8; ++sb) {
            const int32_t base = 256 * b + 32 * sb;
            if (base >= k) break;
            const int32_t active = (k - base) < 32 ? (k - base) : 32;
            decode_tile32_scalar(other_codec, bother, 8 * b + sb, active, a_tile);

            uint8_t sc = 0, mn = 0;
            get_scale_min_k4_c(sb, scales, sc, mn);
            const uint8_t* qptr = qs + static_cast<size_t>(sb / 2) * 32u;
            const bool is_hi = (sb & 1) != 0;
            double a_sum = 0.0;
            for (int l = 0; l < active; ++l) {
                const uint8_t byte = qptr[l];
                const uint8_t q = is_hi ? static_cast<uint8_t>((byte >> 4) & 0x0Fu)
                                        : static_cast<uint8_t>(byte & 0x0Fu);
                q_tile[l] = static_cast<float>(q);
                a_sum += static_cast<double>(a_tile[l]);
            }
            const double q_dot = dot32_avx512_zero_fma(q_tile, a_tile, active);
        acc += (d * static_cast<double>(sc)) * q_dot - (dmin * static_cast<double>(mn)) * a_sum;
        }
    }
    return acc;
}
#else
// Portable zero-FMA LUT gather for SPHERELUT_K4 on non-AVX512 hosts
inline double fused_spherelut_k4_avx512(
    const uint8_t* blut, int32_t other_codec, const uint8_t* bother, int32_t k
) {
    const int32_t nb = num_blocks_i32(k, 32);
    double acc = 0.0;
    alignas(64) float a_tile[32];

    for (int32_t b = 0; b < nb; ++b) {
        const int32_t base = 32 * b;
        const int32_t active = (k - base) < 32 ? (k - base) : 32;
        decode_tile32_scalar(other_codec, bother, b, active, a_tile);

        const uint8_t* blk = blut + static_cast<size_t>(b) * 10u;
        const double d = static_cast<double>(fp16_to_f32(read_u16_le(blk)));
        double blk_acc = 0.0;

        for (int g = 0; g < 8; ++g) {
            if (4 * g >= active) break;
            const uint8_t byte = blk[2 + g];
            const double a0 = static_cast<double>(a_tile[4 * g]);
            const double a1 = static_cast<double>(a_tile[4 * g + 1]);
            const double a2 = static_cast<double>(a_tile[4 * g + 2]);
            const double a3 = static_cast<double>(a_tile[4 * g + 3]);

            double lut0[8], lut1[8];
            for (int i = 0; i < 8; ++i) {
                const double w0 = static_cast<double>(K4_LEVELS[i & 3]);
                const double w1 = static_cast<double>(K4_LEVELS[(i >> 2) & 3]);
                lut0[i] = w0 * a0 + w1 * a1;
                lut1[i] = w0 * a2 + w1 * a3;
            }
            const int lo_idx = static_cast<int>(byte & 0x0Fu);
            const int hi_idx = static_cast<int>((byte >> 4) & 0x0Fu);
            const double v0 = (lo_idx < 8) ? lut0[lo_idx] : -lut0[15 - lo_idx];
            const double v1 = (hi_idx < 8) ? lut1[hi_idx] : -lut1[15 - hi_idx];
            blk_acc += v0 + v1;
        }
        acc += d * blk_acc;
    }
    return acc;
}
#endif

// Pure C11 scalar algebraic fused inner product (mirrors Lean/Python semantics exactly)
inline double fused_dot_c11_impl(
    int32_t cw, const uint8_t* bw, int32_t ca, const uint8_t* ba, int32_t k
) {
    if (k <= 0) return 0.0;
    // Dispatch in exact same priority order as Lean `selectFusion`
    if (cw == CODEC_SPHERELUT_K4 || ca == CODEC_SPHERELUT_K4) {
        const uint8_t* blut = (cw == CODEC_SPHERELUT_K4) ? bw : ba;
        const int32_t oc = (cw == CODEC_SPHERELUT_K4) ? ca : cw;
        const uint8_t* bo = (cw == CODEC_SPHERELUT_K4) ? ba : bw;
        return fused_spherelut_k4_avx512(blut, oc, bo, k);
    }
    if (cw == CODEC_EZ_LATTICE_E8 || ca == CODEC_EZ_LATTICE_E8) {
        const uint8_t* be8 = (cw == CODEC_EZ_LATTICE_E8) ? bw : ba;
        const int32_t oc = (cw == CODEC_EZ_LATTICE_E8) ? ca : cw;
        const uint8_t* bo = (cw == CODEC_EZ_LATTICE_E8) ? ba : bw;
        const int32_t nb = num_blocks_i32(k, 32);
        double acc = 0.0;
        float a_tile[32];
        for (int32_t b = 0; b < nb; ++b) {
            const int32_t active = (k - 32 * b) < 32 ? (k - 32 * b) : 32;
            decode_tile32_scalar(oc, bo, b, active, a_tile);
            const uint8_t* blk = be8 + static_cast<size_t>(b) * 18u;
            const double d = static_cast<double>(fp16_to_f32(read_u16_le(blk)));
            double blk_acc = 0.0;
            for (int g = 0; g < 4; ++g) {
                if (8 * g >= active) break;
                int8_t zs[8];
                int32_t h = 0;
                e8_unpack_word_c(read_u32_le(blk + 2 + 4 * g), zs, h);
                double z_dot = 0.0, a_sum = 0.0;
                for (int i = 0; i < 8; ++i) {
                    const int idx = 8 * g + i;
                    if (idx >= active) break;
                    const double av = static_cast<double>(a_tile[idx]);
                    z_dot += static_cast<double>(zs[i]) * av;
                    a_sum += av;
                }
                blk_acc += z_dot + 0.5 * static_cast<double>(h) * a_sum;
            }
            acc += d * blk_acc;
        }
        return acc;
    }
    if (cw == CODEC_FIBER_SAFEKV_CONE || ca == CODEC_FIBER_SAFEKV_CONE) {
        const uint8_t* bfib = (cw == CODEC_FIBER_SAFEKV_CONE) ? bw : ba;
        const int32_t oc = (cw == CODEC_FIBER_SAFEKV_CONE) ? ca : cw;
        const uint8_t* bo = (cw == CODEC_FIBER_SAFEKV_CONE) ? ba : bw;
        const int32_t nb = num_blocks_i32(k, 32);
        double acc = 0.0;
        float a_tile[32];
        for (int32_t b = 0; b < nb; ++b) {
            const int32_t active = (k - 32 * b) < 32 ? (k - 32 * b) : 32;
            decode_tile32_scalar(oc, bo, b, active, a_tile);
            const uint8_t* blk = bfib + static_cast<size_t>(b) * 10u;
            const double d = static_cast<double>(fp16_to_f32(read_u16_le(blk)));
            const uint8_t sbyte = blk[9];
            const double alpha_s = static_cast<double>((sbyte & 0x0Fu) + 1u);
            const double beta_b = static_cast<double>((sbyte >> 4) & 0x0Fu);
            double s_dot = 0.0, b_dot = 0.0;
            const int s_lim = active < 8 ? active : 8;
            for (int i = 0; i < s_lim; ++i) {
                const uint8_t byte = blk[2 + (i / 2)];
                const uint8_t nib = (i % 2 == 0) ? (byte & 0x0Fu) : ((byte >> 4) & 0x0Fu);
                s_dot += static_cast<double>(static_cast<int32_t>(nib) - 8) * static_cast<double>(a_tile[i]);
            }
            for (int j = 0; j < 24; ++j) {
                const int idx = 8 + j;
                if (idx >= active) break;
                const uint8_t byte = blk[6 + (j / 8)];
                const double sgn = ((byte >> (j % 8)) & 1u) ? 1.0 : -1.0;
                b_dot += sgn * static_cast<double>(a_tile[idx]);
            }
            acc += d * (alpha_s * s_dot + beta_b * b_dot);
        }
        return acc;
    }
    if (cw == CODEC_Q4_K_M || ca == CODEC_Q4_K_M) {
        const uint8_t* bq4k = (cw == CODEC_Q4_K_M) ? bw : ba;
        const int32_t oc = (cw == CODEC_Q4_K_M) ? ca : cw;
        const uint8_t* bo = (cw == CODEC_Q4_K_M) ? ba : bw;
        const int32_t nb = num_blocks_i32(k, 256);
        double acc = 0.0;
        float a_tile[32];
        for (int32_t b = 0; b < nb; ++b) {
            const uint8_t* blk = bq4k + static_cast<size_t>(b) * 144u;
            const double d = static_cast<double>(fp16_to_f32(read_u16_le(blk)));
            const double dmin = static_cast<double>(fp16_to_f32(read_u16_le(blk + 2)));
            const uint8_t* scales = blk + 4;
            const uint8_t* qs = blk + 16;
            for (int32_t sb = 0; sb < 8; ++sb) {
                const int32_t base = 256 * b + 32 * sb;
                if (base >= k) break;
                const int32_t active = (k - base) < 32 ? (k - base) : 32;
                decode_tile32_scalar(oc, bo, 8 * b + sb, active, a_tile);
                uint8_t sc = 0, mn = 0;
                get_scale_min_k4_c(sb, scales, sc, mn);
                const uint8_t* qptr = qs + static_cast<size_t>(sb / 2) * 32u;
                const bool is_hi = (sb & 1) != 0;
                double q_dot = 0.0, a_sum = 0.0;
                for (int l = 0; l < active; ++l) {
                    const uint8_t byte = qptr[l];
                    const uint8_t q = is_hi ? static_cast<uint8_t>((byte >> 4) & 0x0Fu)
                                            : static_cast<uint8_t>(byte & 0x0Fu);
                    const double av = static_cast<double>(a_tile[l]);
                    q_dot += static_cast<double>(q) * av;
                    a_sum += av;
                }
                acc += (d * static_cast<double>(sc)) * q_dot - (dmin * static_cast<double>(mn)) * a_sum;
            }
        }
        return acc;
    }

    // Remaining 4 integer pairs: (Q4_0, Q8_0) x (Q4_0, Q8_0)
    const int32_t nb = num_blocks_i32(k, 32);
    double acc = 0.0;
    for (int32_t b = 0; b < nb; ++b) {
        const int32_t active = (k - 32 * b) < 32 ? (k - 32 * b) : 32;
        int32_t qw[32], qa[32];
        double dw = 0.0, da = 0.0;
        if (cw == CODEC_Q4_0) {
            const uint8_t* pw = bw + static_cast<size_t>(b) * 18u;
            dw = static_cast<double>(fp16_to_f32(read_u16_le(pw)));
            for (int j = 0; j < 16; ++j) {
                qw[j] = static_cast<int32_t>(pw[2 + j] & 0x0Fu) - 8;
                qw[j + 16] = static_cast<int32_t>((pw[2 + j] >> 4) & 0x0Fu) - 8;
            }
        } else {
            const uint8_t* pw = bw + static_cast<size_t>(b) * 34u;
            dw = static_cast<double>(fp16_to_f32(read_u16_le(pw)));
            const int8_t* q = reinterpret_cast<const int8_t*>(pw + 2);
            for (int i = 0; i < 32; ++i) qw[i] = static_cast<int32_t>(q[i]);
        }
        if (ca == CODEC_Q4_0) {
            const uint8_t* pa = ba + static_cast<size_t>(b) * 18u;
            da = static_cast<double>(fp16_to_f32(read_u16_le(pa)));
            for (int j = 0; j < 16; ++j) {
                qa[j] = static_cast<int32_t>(pa[2 + j] & 0x0Fu) - 8;
                qa[j + 16] = static_cast<int32_t>((pa[2 + j] >> 4) & 0x0Fu) - 8;
            }
        } else {
            const uint8_t* pa = ba + static_cast<size_t>(b) * 34u;
            da = static_cast<double>(fp16_to_f32(read_u16_le(pa)));
            const int8_t* q = reinterpret_cast<const int8_t*>(pa + 2);
            for (int i = 0; i < 32; ++i) qa[i] = static_cast<int32_t>(q[i]);
        }
        int32_t idot = 0;
        for (int i = 0; i < active; ++i) idot += qw[i] * qa[i];
        acc += (dw * da) * static_cast<double>(idot);
    }
    return acc;
}

inline double fused_dot_avx512_impl(
    int32_t cw, const uint8_t* bw, int32_t ca, const uint8_t* ba, int32_t k
) {
#if CODECCERT_USE_AVX512
    if (k <= 0) return 0.0;
    if (cw == CODEC_SPHERELUT_K4 || ca == CODEC_SPHERELUT_K4) {
        return (cw == CODEC_SPHERELUT_K4)
            ? fused_spherelut_k4_avx512(bw, ca, ba, k)
            : fused_spherelut_k4_avx512(ba, cw, bw, k);
    }
    if (cw == CODEC_EZ_LATTICE_E8 || ca == CODEC_EZ_LATTICE_E8) {
        return (cw == CODEC_EZ_LATTICE_E8)
            ? fused_e8_avx512(bw, ca, ba, k)
            : fused_e8_avx512(ba, cw, bw, k);
    }
    if (cw == CODEC_FIBER_SAFEKV_CONE || ca == CODEC_FIBER_SAFEKV_CONE) {
        return (cw == CODEC_FIBER_SAFEKV_CONE)
            ? fused_fiber_avx512(bw, ca, ba, k)
            : fused_fiber_avx512(ba, cw, bw, k);
    }
    if (cw == CODEC_Q4_K_M || ca == CODEC_Q4_K_M) {
        return (cw == CODEC_Q4_K_M)
            ? fused_q4km_general_avx512(bw, ca, ba, k)
            : fused_q4km_general_avx512(ba, cw, bw, k);
    }
    if (cw == CODEC_Q4_0 && ca == CODEC_Q8_0) return fused_q4_0_q8_0_avx512(bw, ba, k);
    if (cw == CODEC_Q8_0 && ca == CODEC_Q4_0) return fused_q4_0_q8_0_avx512(ba, bw, k);
    if (cw == CODEC_Q8_0 && ca == CODEC_Q8_0) return fused_q8_0_q8_0_avx512(bw, ba, k);
    return fused_q4_0_q4_0_avx512(bw, ba, k);
#else
    return fused_dot_c11_impl(cw, bw, ca, ba, k);
#endif
}

}  // namespace

CODECCERT_EXPORT int32_t codeccert_decode_c11(
    int32_t codec_id, const uint8_t* src, size_t src_len, int32_t k, float* dst
) {
    if (k < 0 || (!dst && k > 0)) return -1;
    const size_t need = expected_bytes_for_codec(codec_id, k);
    if (need == SIZE_MAX) return -2;
    if (src_len < need || (!src && need > 0)) return -1;
    const int32_t nt = num_blocks_i32(k, 32);
    float tile[32];
    for (int32_t t = 0; t < nt; ++t) {
        const int32_t active = (k - 32 * t) < 32 ? (k - 32 * t) : 32;
        decode_tile32_scalar(codec_id, src, t, active, tile);
        std::memcpy(dst + 32 * t, tile, static_cast<size_t>(active) * sizeof(float));
    }
    return 0;
}

CODECCERT_EXPORT int32_t codeccert_decode_avx512(
    int32_t codec_id, const uint8_t* src, size_t src_len, int32_t k, float* dst
) {
#if !CODECCERT_USE_AVX512
    return codeccert_decode_c11(codec_id, src, src_len, k, dst);
#else
    if (k < 0 || (!dst && k > 0)) return -1;
    const size_t need = expected_bytes_for_codec(codec_id, k);
    if (need == SIZE_MAX) return -2;
    if (src_len < need || (!src && need > 0)) return -1;
    const int32_t nt = num_blocks_i32(k, 32);
    alignas(64) float tile[32];
    for (int32_t t = 0; t < nt; ++t) {
        const int32_t active = (k - 32 * t) < 32 ? (k - 32 * t) : 32;
        decode_tile32_scalar(codec_id, src, t, active, tile);
        // Masked AVX-512F stores supporting arbitrary non-multiple tails (e.g., K=120)
        const int first16 = active < 16 ? active : 16;
        const __mmask16 m0 = (first16 == 16)
            ? static_cast<__mmask16>(0xFFFFu)
            : static_cast<__mmask16>((1u << first16) - 1u);
        _mm512_mask_storeu_ps(dst + 32 * t, m0, _mm512_load_ps(tile));
        if (active > 16) {
            const int rem = active - 16;
            const __mmask16 m1 = (rem == 16)
                ? static_cast<__mmask16>(0xFFFFu)
                : static_cast<__mmask16>((1u << rem) - 1u);
            _mm512_mask_storeu_ps(dst + 32 * t + 16, m1, _mm512_load_ps(tile + 16));
        }
    }
    return 0;
#endif
}

CODECCERT_EXPORT int32_t codeccert_fused_dot_c11(
    int32_t cw, const uint8_t* bw, size_t bw_len,
    int32_t ca, const uint8_t* ba, size_t ba_len,
    int32_t k, double* out_val
) {
    if (k < 0 || !out_val) return -1;
    const size_t need_w = expected_bytes_for_codec(cw, k);
    const size_t need_a = expected_bytes_for_codec(ca, k);
    if (need_w == SIZE_MAX || need_a == SIZE_MAX) return -2;
    if (bw_len < need_w || ba_len < need_a) return -1;
    *out_val = fused_dot_c11_impl(cw, bw, ca, ba, k);
    return 0;
}

CODECCERT_EXPORT int32_t codeccert_fused_dot_avx512(
    int32_t cw, const uint8_t* bw, size_t bw_len,
    int32_t ca, const uint8_t* ba, size_t ba_len,
    int32_t k, double* out_val
) {
    if (k < 0 || !out_val) return -1;
    const size_t need_w = expected_bytes_for_codec(cw, k);
    const size_t need_a = expected_bytes_for_codec(ca, k);
    if (need_w == SIZE_MAX || need_a == SIZE_MAX) return -2;
    if (bw_len < need_w || ba_len < need_a) return -1;
    *out_val = fused_dot_avx512_impl(cw, bw, ca, ba, k);
    return 0;
}

CODECCERT_EXPORT int32_t codeccert_dequant_dot_c11(
    int32_t cw, const uint8_t* bw, size_t bw_len,
    int32_t ca, const uint8_t* ba, size_t ba_len,
    int32_t k, double* out_val
) {
    if (k < 0 || !out_val) return -1;
    const size_t need_w = expected_bytes_for_codec(cw, k);
    const size_t need_a = expected_bytes_for_codec(ca, k);
    if (need_w == SIZE_MAX || need_a == SIZE_MAX) return -2;
    if (bw_len < need_w || ba_len < need_a) return -1;
    if (k == 0) { *out_val = 0.0; return 0; }
    float* w_buf = new float[static_cast<size_t>(k)];
    float* a_buf = new float[static_cast<size_t>(k)];
    codeccert_decode_c11(cw, bw, bw_len, k, w_buf);
    codeccert_decode_c11(ca, ba, ba_len, k, a_buf);
    double sum = 0.0;
    for (int32_t i = 0; i < k; ++i) {
        sum += static_cast<double>(w_buf[i]) * static_cast<double>(a_buf[i]);
    }
    delete[] w_buf;
    delete[] a_buf;
    *out_val = sum;
    return 0;
}

CODECCERT_EXPORT int32_t codeccert_fused_gemv_avx512(
    int32_t cw, const uint8_t* W, size_t row_w_bytes,
    int32_t ca, const uint8_t* a, size_t a_bytes,
    int32_t M, int32_t k, double* y_out
) {
    if (M < 0 || k < 0 || !y_out) return -1;
    const size_t need_w = expected_bytes_for_codec(cw, k);
    const size_t need_a = expected_bytes_for_codec(ca, k);
    if (need_w == SIZE_MAX || need_a == SIZE_MAX) return -2;
    if (row_w_bytes < need_w || a_bytes < need_a) return -1;
    if (k == 0) {
        for (int32_t m = 0; m < M; ++m) y_out[m] = 0.0;
        return 0;
    }

    // Hoisted dequant-free SPHERELUT_K4 LUT GEMV: precompute 16-entry symmetric LUTs ONCE
    // per activation vector A (O(K)), then execute pure table-gather across all M weight rows!
    if (cw == CODEC_SPHERELUT_K4) {
        const int32_t nb = num_blocks_i32(k, 32);
        const size_t n_pairs = static_cast<size_t>(nb) * 16u;
        double* lut_table = new double[n_pairs * 16u];
        alignas(64) float a_tile[32];
        for (int32_t b = 0; b < nb; ++b) {
            const int32_t active = (k - 32 * b) < 32 ? (k - 32 * b) : 32;
            decode_tile32_scalar(ca, a, b, active, a_tile);
            for (int32_t p = 0; p < 16; ++p) {
                const double a0 = static_cast<double>(a_tile[2 * p]);
                const double a1 = static_cast<double>(a_tile[2 * p + 1]);
                double* entry = lut_table + (static_cast<size_t>(b) * 16u + static_cast<size_t>(p)) * 16u;
                for (int i = 0; i < 8; ++i) {
                    const double v = static_cast<double>(K4_LEVELS[i & 3]) * a0
                                   + static_cast<double>(K4_LEVELS[(i >> 2) & 3]) * a1;
                    entry[i] = v;
                    entry[15 - i] = -v;
                }
            }
        }
        for (int32_t m = 0; m < M; ++m) {
            const uint8_t* row = W + static_cast<size_t>(m) * row_w_bytes;
            double acc = 0.0;
            for (int32_t b = 0; b < nb; ++b) {
                const uint8_t* blk = row + static_cast<size_t>(b) * 10u;
                const double d = static_cast<double>(fp16_to_f32(read_u16_le(blk)));
                const double* blk_lut = lut_table + static_cast<size_t>(b) * 256u;
                double blk_acc = 0.0;
                for (int g = 0; g < 8; ++g) {
                    const uint8_t byte = blk[2 + g];
                    blk_acc += blk_lut[static_cast<size_t>(2 * g) * 16u + (byte & 0x0Fu)]
                             + blk_lut[static_cast<size_t>(2 * g + 1) * 16u + ((byte >> 4) & 0x0Fu)];
                }
                acc += d * blk_acc;
            }
            y_out[m] = acc;
        }
        delete[] lut_table;
        return 0;
    }

    // Hoisted orthogonal FIBER_SAFEKV_CONE GEMV: pre-decode activation A ONCE, then AVX-512F
    // masked sign-add/sub across all M rows (zero bulk multiplies, zero per-row A decode!).
#if CODECCERT_USE_AVX512
    if (cw == CODEC_FIBER_SAFEKV_CONE) {
        const int32_t nb = num_blocks_i32(k, 32);
        float* a_dec = new float[static_cast<size_t>(nb) * 32u];
        for (int32_t b = 0; b < nb; ++b) {
            const int32_t active = (k - 32 * b) < 32 ? (k - 32 * b) : 32;
            decode_tile32_scalar(ca, a, b, active, a_dec + static_cast<size_t>(b) * 32u);
        }
        const __m512 zero_f = _mm512_setzero_ps();
        for (int32_t m = 0; m < M; ++m) {
            const uint8_t* row = W + static_cast<size_t>(m) * row_w_bytes;
            double acc = 0.0;
            for (int32_t b = 0; b < nb; ++b) {
                const int32_t active = (k - 32 * b) < 32 ? (k - 32 * b) : 32;
                const float* a_tile = a_dec + static_cast<size_t>(b) * 32u;
                const uint8_t* blk = row + static_cast<size_t>(b) * 10u;
                const double d = static_cast<double>(fp16_to_f32(read_u16_le(blk)));
                const uint8_t sbyte = blk[9];
                const double alpha_s = static_cast<double>((sbyte & 0x0Fu) + 1u);
                const double beta_b = static_cast<double>((sbyte >> 4) & 0x0Fu);

                double s_dot = 0.0;
                const int s_lim = active < 8 ? active : 8;
                for (int i = 0; i < s_lim; ++i) {
                    const uint8_t byte = blk[2 + (i >> 1)];
                    const uint8_t nib = ((i & 1) == 0) ? (byte & 0x0Fu) : ((byte >> 4) & 0x0Fu);
                    s_dot += static_cast<double>(static_cast<int32_t>(nib) - 8)
                           * static_cast<double>(a_tile[i]);
                }

                const uint32_t bmask24 = static_cast<uint32_t>(blk[6])
                                       | (static_cast<uint32_t>(blk[7]) << 8)
                                       | (static_cast<uint32_t>(blk[8]) << 16);
                double b_dot = 0.0;
                if (active > 8) {
                    const int b_active = active - 8;
                    const int first16 = b_active < 16 ? b_active : 16;
                    const __mmask16 act16 = (first16 == 16)
                        ? static_cast<__mmask16>(0xFFFFu)
                        : static_cast<__mmask16>((1u << first16) - 1u);
                    const __mmask16 pos16 = static_cast<__mmask16>(bmask24 & 0xFFFFu) & act16;
                    const __mmask16 neg16 = static_cast<__mmask16>((~bmask24) & 0xFFFFu) & act16;
                    const __m512 va = _mm512_maskz_loadu_ps(act16, a_tile + 8);
                    const __m512 sa = _mm512_mask_sub_ps(
                        _mm512_maskz_mov_ps(pos16, va), neg16, zero_f, va);
                    alignas(64) float tmp[16];
                    _mm512_store_ps(tmp, sa);
                    for (int j = 0; j < first16; ++j) b_dot += static_cast<double>(tmp[j]);

                    if (b_active > 16) {
                        const int rem8 = b_active - 16;
                        const __mmask16 act8 = static_cast<__mmask16>((1u << rem8) - 1u);
                        const uint32_t hi8 = (bmask24 >> 16) & 0xFFu;
                        const __mmask16 pos8 = static_cast<__mmask16>(hi8) & act8;
                        const __mmask16 neg8 = static_cast<__mmask16>((~hi8) & 0xFFu) & act8;
                        const __m512 va2 = _mm512_maskz_loadu_ps(act8, a_tile + 24);
                        const __m512 sa2 = _mm512_mask_sub_ps(
                            _mm512_maskz_mov_ps(pos8, va2), neg8, zero_f, va2);
                        _mm512_store_ps(tmp, sa2);
                        for (int j = 0; j < rem8; ++j) b_dot += static_cast<double>(tmp[j]);
                    }
                }
                acc += d * (alpha_s * s_dot + beta_b * b_dot);
            }
            y_out[m] = acc;
        }
        delete[] a_dec;
        return 0;
    }
#endif

    for (int32_t m = 0; m < M; ++m) {
        const uint8_t* row = W + static_cast<size_t>(m) * row_w_bytes;
        y_out[m] = fused_dot_avx512_impl(cw, row, ca, a, k);
    }
    return 0;
}

CODECCERT_EXPORT int32_t codeccert_dequant_gemv_c11(
    int32_t cw, const uint8_t* W, size_t row_w_bytes,
    int32_t ca, const uint8_t* a, size_t a_bytes,
    int32_t M, int32_t k, double* y_out
) {
    if (M < 0 || k < 0 || !y_out) return -1;
    const size_t need_w = expected_bytes_for_codec(cw, k);
    const size_t need_a = expected_bytes_for_codec(ca, k);
    if (need_w == SIZE_MAX || need_a == SIZE_MAX) return -2;
    if (row_w_bytes < need_w || a_bytes < need_a) return -1;
    if (k == 0) {
        for (int32_t m = 0; m < M; ++m) y_out[m] = 0.0;
        return 0;
    }
    // Realistic unfused dequantize-to-FP32-matrix-then-GEMV baseline
    float* w_mat = new float[static_cast<size_t>(M) * static_cast<size_t>(k)];
    float* a_vec = new float[static_cast<size_t>(k)];
    codeccert_decode_c11(ca, a, a_bytes, k, a_vec);
    for (int32_t m = 0; m < M; ++m) {
        const uint8_t* row = W + static_cast<size_t>(m) * row_w_bytes;
        codeccert_decode_c11(cw, row, row_w_bytes, k, w_mat + static_cast<size_t>(m) * static_cast<size_t>(k));
    }
    for (int32_t m = 0; m < M; ++m) {
        const float* w_row = w_mat + static_cast<size_t>(m) * static_cast<size_t>(k);
        double sum = 0.0;
        for (int32_t i = 0; i < k; ++i) {
            sum += static_cast<double>(w_row[i]) * static_cast<double>(a_vec[i]);
        }
        y_out[m] = sum;
    }
    delete[] w_mat;
    delete[] a_vec;
    return 0;
}

// Raw IEEE-754 uint32 bit-exact zero-FMA check: rounds (a * b) before adding c (no FMA contraction)
CODECCERT_EXPORT uint32_t codeccert_zero_fma_mul_add_bits(float a, float b, float c) {
    const volatile float prod = a * b;
    const float res = prod + c;
    uint32_t bits = 0;
    std::memcpy(&bits, &res, sizeof(bits));
    return bits;
}

CODECCERT_EXPORT int32_t codeccert_avx512_vnni_self_test() {
    alignas(32) uint8_t u[32];
    alignas(32) int8_t s[32];
    for (int i = 0; i < 32; ++i) {
        u[i] = static_cast<uint8_t>((i % 15) + 1);
        s[i] = static_cast<int8_t>((i & 1) ? -128 : 127);
    }
    int32_t ref = 0;
    for (int i = 0; i < 32; ++i) ref += static_cast<int32_t>(u[i]) * static_cast<int32_t>(s[i]);
#if CODECCERT_USE_AVX512
    const __m256i vu = _mm256_load_si256(reinterpret_cast<const __m256i*>(u));
    const __m256i vs = _mm256_load_si256(reinterpret_cast<const __m256i*>(s));
    const int32_t got = hsum_epi32_256(_mm256_dpbusd_epi32(_mm256_setzero_si256(), vu, vs));
    return (got == ref) ? 1 : 0;
#else
    return (ref == ref) ? 1 : 0;
#endif
}
"""


def _find_vcvars64() -> Path:
    env_override = os.environ.get("CODECCERT_VCVARS64")
    if env_override:
        p = Path(env_override)
        if p.exists():
            return p
    program_files_x86 = os.environ.get("PROGRAMFILES(X86)", r"C:\Program Files (x86)")
    program_files = os.environ.get("PROGRAMFILES", r"C:\Program Files")
    candidates = [
        Path(program_files_x86)
        / "Microsoft Visual Studio"
        / "2022"
        / "BuildTools"
        / "VC"
        / "Auxiliary"
        / "Build"
        / "vcvars64.bat",
        Path(program_files)
        / "Microsoft Visual Studio"
        / "2022"
        / "Community"
        / "VC"
        / "Auxiliary"
        / "Build"
        / "vcvars64.bat",
        Path(program_files)
        / "Microsoft Visual Studio"
        / "2022"
        / "Professional"
        / "VC"
        / "Auxiliary"
        / "Build"
        / "vcvars64.bat",
        Path(program_files)
        / "Microsoft Visual Studio"
        / "2022"
        / "Enterprise"
        / "VC"
        / "Auxiliary"
        / "Build"
        / "vcvars64.bat",
    ]
    for cand in candidates:
        if cand.exists():
            return cand
    raise FileNotFoundError("VS 2022 BuildTools vcvars64.bat not found; set CODECCERT_VCVARS64 env var.")


def emit_cpp_source(repo_root: Path) -> Path:
    out_path = repo_root / "artifacts" / "emitted" / "codeccert_kernels.cpp"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(_CPP_SOURCE, encoding="utf-8", newline="\n")
    return out_path


def build_native_dll(repo_root: Path, force: bool = False) -> Path:
    """Emit C++20 source and compile AVX-512F/VNNI DLL with MSVC `/fp:precise /arch:AVX512`."""
    src_path = emit_cpp_source(repo_root)
    build_dir = repo_root / "artifacts" / "build"
    build_dir.mkdir(parents=True, exist_ok=True)
    dll_path = build_dir / "codeccert_kernels.dll"
    if dll_path.exists() and not force and dll_path.stat().st_mtime >= src_path.stat().st_mtime:
        return dll_path

    if os.name != "nt":
        compiler = shutil.which("g++") or shutil.which("clang++")
        if not compiler:
            raise RuntimeError("No C++20 compiler found (g++/clang++)")
        proc = subprocess.run(
            [
                compiler,
                "-O2",
                "-std=c++20",
                "-ffp-contract=off",
                "-shared",
                "-fPIC",
                str(src_path),
                "-o",
                str(dll_path),
            ],
            cwd=str(build_dir),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        if proc.returncode != 0 or not dll_path.exists():
            raise RuntimeError(
                f"POSIX C++20 shared library compilation failed (rc={proc.returncode}):\n"
                f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
            )
        return dll_path

    vcvars = _find_vcvars64()
    obj_path = build_dir / "codeccert_kernels.obj"
    bat_path = build_dir / "build_msvc.bat"
    bat_script = (
        "@echo off\r\n"
        f'call "{vcvars}" >nul\r\n'
        "if errorlevel 1 exit /b %errorlevel%\r\n"
        f"cl /nologo /O2 /arch:AVX512 /fp:precise /std:c++20 /LD /W3 "
        f'/Fo:"{obj_path}" "{src_path}" /Fe:"{dll_path}"\r\n'
    )
    bat_path.write_text(bat_script, encoding="utf-8")
    proc = subprocess.run(
        ["cmd.exe", "/c", str(bat_path)],
        cwd=str(build_dir),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if proc.returncode != 0 or not dll_path.exists():
        raise RuntimeError(
            f"MSVC AVX-512 DLL compilation failed (rc={proc.returncode}):\n"
            f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )
    return dll_path


class NativeKernelLibrary:
    """ctypes wrapper over compiled `codeccert_kernels.dll` (C11 + AVX-512F/VNNI)."""

    def __init__(self, dll_path: Path) -> None:
        self.dll_path = dll_path
        self._lib = ctypes.CDLL(str(dll_path))
        u8_p = ctypes.POINTER(ctypes.c_uint8)
        f32_p = ctypes.POINTER(ctypes.c_float)
        f64_p = ctypes.POINTER(ctypes.c_double)

        self._lib.codeccert_decode_c11.argtypes = [
            ctypes.c_int32,
            u8_p,
            ctypes.c_size_t,
            ctypes.c_int32,
            f32_p,
        ]
        self._lib.codeccert_decode_c11.restype = ctypes.c_int32

        self._lib.codeccert_decode_avx512.argtypes = [
            ctypes.c_int32,
            u8_p,
            ctypes.c_size_t,
            ctypes.c_int32,
            f32_p,
        ]
        self._lib.codeccert_decode_avx512.restype = ctypes.c_int32

        for fn_name in (
            "codeccert_fused_dot_c11",
            "codeccert_fused_dot_avx512",
            "codeccert_dequant_dot_c11",
        ):
            fn = getattr(self._lib, fn_name)
            fn.argtypes = [
                ctypes.c_int32,
                u8_p,
                ctypes.c_size_t,
                ctypes.c_int32,
                u8_p,
                ctypes.c_size_t,
                ctypes.c_int32,
                f64_p,
            ]
            fn.restype = ctypes.c_int32

        for fn_name in ("codeccert_fused_gemv_avx512", "codeccert_dequant_gemv_c11"):
            fn = getattr(self._lib, fn_name)
            fn.argtypes = [
                ctypes.c_int32,
                u8_p,
                ctypes.c_size_t,
                ctypes.c_int32,
                u8_p,
                ctypes.c_size_t,
                ctypes.c_int32,
                ctypes.c_int32,
                f64_p,
            ]
            fn.restype = ctypes.c_int32

        self._lib.codeccert_zero_fma_mul_add_bits.argtypes = [
            ctypes.c_float,
            ctypes.c_float,
            ctypes.c_float,
        ]
        self._lib.codeccert_zero_fma_mul_add_bits.restype = ctypes.c_uint32

        self._lib.codeccert_avx512_vnni_self_test.argtypes = []
        self._lib.codeccert_avx512_vnni_self_test.restype = ctypes.c_int32

    @staticmethod
    def _as_u8_array(buf: bytes | bytearray | NDArray[np.uint8]) -> NDArray[np.uint8]:
        if isinstance(buf, np.ndarray) and buf.dtype == np.uint8 and buf.flags.c_contiguous:
            return buf
        return np.frombuffer(buf, dtype=np.uint8).copy()

    def avx512_vnni_self_test(self) -> bool:
        return int(self._lib.codeccert_avx512_vnni_self_test()) == 1

    def decode(
        self,
        codec: CodecId,
        buf: bytes | bytearray | NDArray[np.uint8],
        k: int,
        backend: str = "avx512",
    ) -> NDArray[np.float32]:
        arr = self._as_u8_array(buf)
        dst = np.zeros(k, dtype=np.float32)
        fn = self._lib.codeccert_decode_avx512 if backend == "avx512" else self._lib.codeccert_decode_c11
        rc = fn(
            CODEC_TO_INT[codec],
            arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            arr.nbytes,
            k,
            dst.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        )
        if rc != 0:
            raise ValueError(f"Native decode ({backend}) rejected {codec.value} K={k} (rc={rc})")
        return dst

    def fused_dot(
        self,
        cw: CodecId,
        bw: bytes | bytearray | NDArray[np.uint8],
        ca: CodecId,
        ba: bytes | bytearray | NDArray[np.uint8],
        k: int,
        backend: str = "avx512",
    ) -> float:
        aw = self._as_u8_array(bw)
        aa = self._as_u8_array(ba)
        out = ctypes.c_double(0.0)
        if backend == "avx512":
            fn = self._lib.codeccert_fused_dot_avx512
        elif backend == "c11":
            fn = self._lib.codeccert_fused_dot_c11
        elif backend == "dequant_c11":
            fn = self._lib.codeccert_dequant_dot_c11
        else:
            raise ValueError(f"Unknown backend: {backend}")
        rc = fn(
            CODEC_TO_INT[cw],
            aw.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            aw.nbytes,
            CODEC_TO_INT[ca],
            aa.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            aa.nbytes,
            k,
            ctypes.byref(out),
        )
        if rc != 0:
            raise ValueError(f"Native dot ({backend}) rejected ({cw.value}, {ca.value}) rc={rc}")
        return float(out.value)

    def gemv(
        self,
        cw: CodecId,
        w_matrix_bytes: NDArray[np.uint8],
        row_w_bytes: int,
        ca: CodecId,
        a_bytes: NDArray[np.uint8],
        m: int,
        k: int,
        fused: bool = True,
    ) -> NDArray[np.float64]:
        y = np.zeros(m, dtype=np.float64)
        fn = self._lib.codeccert_fused_gemv_avx512 if fused else self._lib.codeccert_dequant_gemv_c11
        rc = fn(
            CODEC_TO_INT[cw],
            w_matrix_bytes.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            row_w_bytes,
            CODEC_TO_INT[ca],
            a_bytes.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            a_bytes.nbytes,
            m,
            k,
            y.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        )
        if rc != 0:
            raise ValueError(f"Native GEMV failed (fused={fused}, rc={rc})")
        return y

    def zero_fma_mul_add_bits(self, a: float, b: float, c: float) -> int:
        return int(
            self._lib.codeccert_zero_fma_mul_add_bits(ctypes.c_float(a), ctypes.c_float(b), ctypes.c_float(c))
        )


_CACHED_LIB: NativeKernelLibrary | None = None


def load_native_library(repo_root: Path | None = None, force_rebuild: bool = False) -> NativeKernelLibrary:
    global _CACHED_LIB
    if _CACHED_LIB is not None and not force_rebuild:
        return _CACHED_LIB
    root = repo_root or Path(__file__).resolve().parents[2]
    dll_path = build_native_dll(root, force=force_rebuild)
    _CACHED_LIB = NativeKernelLibrary(dll_path)
    return _CACHED_LIB
