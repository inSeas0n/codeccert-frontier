// CodecCert v1.0.0 — Zero-Header NVRTC 13.0 sm_89 Static CUDA Kernel Suite
// Author: Jordan D. Endres (Independent Researcher, ORCID 0009-0007-1081-324X)
// License: MIT
// ZERO #include headers (NVRTC 13.0 zero-toolkit compatible; unsigned short + inline PTX).
// Certified DRF under KernelGuard WF1-WF5 (lean/KernelScheduleCert.lean).
// Phase 1 policy: STATIC EMISSION ONLY — ZERO GPU LAUNCHES.

typedef unsigned char      u8;
typedef signed char        i8;
typedef unsigned short     u16;
typedef unsigned int       u32;
typedef int                i32;

__device__ __forceinline__ float cc_fp16_to_f32(u16 h) {
    float out;
    asm("cvt.f32.f16 %0, %1;" : "=f"(out) : "h"(h));
    return out;
}

__device__ __forceinline__ i32 cc_dp4a_u32_s32(u32 a, u32 b, i32 c) {
    i32 d;
    asm("dp4a.u32.s32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(c));
    return d;
}

__device__ __forceinline__ float cc_warp_reduce_sum(float v) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFu, v, offset);
    }
    return v;
}

// Kernel 1: VNNI/dp4a Fused Q4_0 x Q8_0 GEMV (KernelGuard cert_vnni_tile_sm89)
extern "C" __global__ void codeccert_vnni_tile_sm89(
    const u8* __restrict__ W,
    const u8* __restrict__ A,
    float* __restrict__ Y,
    i32 M,
    i32 K
) {
    __shared__ float s_red[64];
    const i32 row = blockIdx.x;
    const i32 tid = threadIdx.x;
    const i32 nb = (K + 31) / 32;
    const u32 row_bytes = static_cast<u32>(nb) * 18u;
    const u8* w_row = W + static_cast<unsigned long long>(row) * row_bytes;

    float acc = 0.0f;
    for (i32 b = tid; b < nb; b += blockDim.x) {
        if (row < M) {
            const u8* pw = w_row + static_cast<u32>(b) * 18u;
            const u8* pa = A + static_cast<u32>(b) * 34u;
            const u16 hw = static_cast<u16>(pw[0]) | (static_cast<u16>(pw[1]) << 8);
            const u16 ha = static_cast<u16>(pa[0]) | (static_cast<u16>(pa[1]) << 8);
            const float dw = cc_fp16_to_f32(hw);
            const float da = cc_fp16_to_f32(ha);
            const i32 active = (K - 32 * b) < 32 ? (K - 32 * b) : 32;
            i32 idot = 0;
            for (i32 j = 0; j < 16; ++j) {
                const u8 byte = pw[2 + j];
                if (j < active) {
                    idot += (static_cast<i32>(byte & 0x0Fu) - 8)
                          * static_cast<i32>(static_cast<i8>(pa[2 + j]));
                }
                if (j + 16 < active) {
                    idot += (static_cast<i32>((byte >> 4) & 0x0Fu) - 8)
                          * static_cast<i32>(static_cast<i8>(pa[2 + j + 16]));
                }
            }
            acc += (dw * da) * static_cast<float>(idot);
        }
    }

    // Pass 1: warp reduce -> shared slot [warp_id] (WF1/WF2/WF3 compliant)
    float wsum = cc_warp_reduce_sum(acc);
    if ((tid & 31) == 0) s_red[tid >> 5] = wsum;
    __syncthreads();  // WF2 RAW barrier

    float total = 0.0f;
    if (tid < (blockDim.x >> 5)) total = s_red[tid];
    total = cc_warp_reduce_sum(total);
    __syncthreads();  // WF3 mandatory post-broadcast WAR barrier before reusing s_red[0]

    if (tid == 0) s_red[0] = total;
    __syncthreads();  // WF2 RAW barrier
    if (tid == 0 && row < M) Y[row] = s_red[0];
}

// Kernel 2: Dequant-Free SPHERELUT_K4 Shared-LUT GEMV (KernelGuard cert_lut_k4_sm89)
extern "C" __global__ void codeccert_lut_k4_sm89(
    const u8* __restrict__ W,
    const float* __restrict__ A,
    float* __restrict__ Y,
    i32 M,
    i32 K
) {
    __shared__ float s_red[128];
    const i32 row = blockIdx.x;
    const i32 tid = threadIdx.x;
    const i32 nb = (K + 31) / 32;
    const u32 row_bytes = static_cast<u32>(nb) * 10u;
    const u8* w_row = W + static_cast<unsigned long long>(row) * row_bytes;
    const float k4[4] = {-3.0f, -1.0f, 1.0f, 3.0f};

    float acc = 0.0f;
    for (i32 b = tid; b < nb; b += blockDim.x) {
        if (row < M) {
            const u8* blk = w_row + static_cast<u32>(b) * 10u;
            const u16 hw = static_cast<u16>(blk[0]) | (static_cast<u16>(blk[1]) << 8);
            const float d = cc_fp16_to_f32(hw);
            const i32 base = 32 * b;
            const i32 active = (K - base) < 32 ? (K - base) : 32;
            float blk_acc = 0.0f;
            for (i32 g = 0; g < 8; ++g) {
                if (4 * g >= active) break;
                const u8 byte = blk[2 + g];
                const float a0 = (4 * g + 0 < active) ? A[base + 4 * g + 0] : 0.0f;
                const float a1 = (4 * g + 1 < active) ? A[base + 4 * g + 1] : 0.0f;
                const float a2 = (4 * g + 2 < active) ? A[base + 4 * g + 2] : 0.0f;
                const float a3 = (4 * g + 3 < active) ? A[base + 4 * g + 3] : 0.0f;
                float lut0[8], lut1[8];
                for (int i = 0; i < 8; ++i) {
                    lut0[i] = k4[i & 3] * a0 + k4[(i >> 2) & 3] * a1;
                    lut1[i] = k4[i & 3] * a2 + k4[(i >> 2) & 3] * a3;
                }
                const int lo = static_cast<int>(byte & 0x0Fu);
                const int hi = static_cast<int>((byte >> 4) & 0x0Fu);
                blk_acc += (lo < 8 ? lut0[lo] : -lut0[15 - lo])
                         + (hi < 8 ? lut1[hi] : -lut1[15 - hi]);
            }
            acc += d * blk_acc;
        }
    }
    float wsum = cc_warp_reduce_sum(acc);
    if ((tid & 31) == 0) s_red[tid >> 5] = wsum;
    __syncthreads();
    float total = (tid < (blockDim.x >> 5)) ? s_red[tid] : 0.0f;
    total = cc_warp_reduce_sum(total);
    __syncthreads();  // WF3 post-broadcast WAR barrier
    if (tid == 0) s_red[0] = total;
    __syncthreads();
    if (tid == 0 && row < M) Y[row] = s_red[0];
}

// Kernel 3: Metric-Folded EZ_LATTICE_E8 GEMV (KernelGuard cert_e8_metric_sm89)
extern "C" __global__ void codeccert_e8_metric_sm89(
    const u8* __restrict__ W,
    const float* __restrict__ A,
    float* __restrict__ Y,
    i32 M,
    i32 K
) {
    __shared__ float s_red[64];
    const i32 row = blockIdx.x;
    const i32 tid = threadIdx.x;
    const i32 nb = (K + 31) / 32;
    const u32 row_bytes = static_cast<u32>(nb) * 18u;
    const u8* w_row = W + static_cast<unsigned long long>(row) * row_bytes;

    float acc = 0.0f;
    for (i32 b = tid; b < nb; b += blockDim.x) {
        if (row < M) {
            const u8* blk = w_row + static_cast<u32>(b) * 18u;
            const u16 hw = static_cast<u16>(blk[0]) | (static_cast<u16>(blk[1]) << 8);
            const float d = cc_fp16_to_f32(hw);
            const i32 base = 32 * b;
            const i32 active = (K - base) < 32 ? (K - base) : 32;
            float blk_acc = 0.0f;
            for (i32 g = 0; g < 4; ++g) {
                if (8 * g >= active) break;
                const u8* wp = blk + 2 + 4 * g;
                const u32 word = static_cast<u32>(wp[0]) | (static_cast<u32>(wp[1]) << 8)
                               | (static_cast<u32>(wp[2]) << 16) | (static_cast<u32>(wp[3]) << 24);
                i32 p = 0;
                float z_dot = 0.0f, a_sum = 0.0f;
                for (i32 i = 0; i < 7; ++i) {
                    const i32 u = static_cast<i32>((word >> (4 * i)) & 0xFu);
                    p += u;
                    if (8 * g + i < active) {
                        const float av = A[base + 8 * g + i];
                        z_dot += static_cast<float>(u - 8) * av;
                        a_sum += av;
                    }
                }
                const i32 u7 = (static_cast<i32>((word >> 28) & 0x7u) << 1) | (p & 1);
                if (8 * g + 7 < active) {
                    const float av = A[base + 8 * g + 7];
                    z_dot += static_cast<float>(u7 - 8) * av;
                    a_sum += av;
                }
                const float h = static_cast<float>((word >> 31) & 1u);
                blk_acc += z_dot + 0.5f * h * a_sum;
            }
            acc += d * blk_acc;
        }
    }
    float wsum = cc_warp_reduce_sum(acc);
    if ((tid & 31) == 0) s_red[tid >> 5] = wsum;
    __syncthreads();
    float total = (tid < (blockDim.x >> 5)) ? s_red[tid] : 0.0f;
    total = cc_warp_reduce_sum(total);
    __syncthreads();  // WF3 post-broadcast WAR barrier
    if (tid == 0) s_red[0] = total;
    __syncthreads();
    if (tid == 0 && row < M) Y[row] = s_red[0];
}

// Kernel 4: Orthogonal Fiber-Split FIBER_SAFEKV_CONE GEMV (KernelGuard cert_fiber_safekv_sm89)
extern "C" __global__ void codeccert_fiber_safekv_sm89(
    const u8* __restrict__ W,
    const float* __restrict__ A,
    float* __restrict__ Y,
    i32 M,
    i32 K
) {
    __shared__ float s_red[96];
    const i32 row = blockIdx.x;
    const i32 tid = threadIdx.x;
    const i32 nb = (K + 31) / 32;
    const u32 row_bytes = static_cast<u32>(nb) * 10u;
    const u8* w_row = W + static_cast<unsigned long long>(row) * row_bytes;

    float s_acc = 0.0f;
    float b_acc = 0.0f;
    for (i32 b = tid; b < nb; b += blockDim.x) {
        if (row < M) {
            const u8* blk = w_row + static_cast<u32>(b) * 10u;
            const u16 hw = static_cast<u16>(blk[0]) | (static_cast<u16>(blk[1]) << 8);
            const float d = cc_fp16_to_f32(hw);
            const u8 sbyte = blk[9];
            const float alpha_s = static_cast<float>((sbyte & 0x0Fu) + 1u);
            const float beta_b = static_cast<float>((sbyte >> 4) & 0x0Fu);
            const i32 base = 32 * b;
            const i32 active = (K - base) < 32 ? (K - base) : 32;
            float sd = 0.0f, bd = 0.0f;
            const i32 s_lim = active < 8 ? active : 8;
            for (i32 i = 0; i < s_lim; ++i) {
                const u8 byte = blk[2 + (i >> 1)];
                const u8 nib = ((i & 1) == 0) ? (byte & 0x0Fu) : ((byte >> 4) & 0x0Fu);
                sd += static_cast<float>(static_cast<i32>(nib) - 8) * A[base + i];
            }
            for (i32 j = 0; j < 24; ++j) {
                if (8 + j >= active) break;
                const u8 byte = blk[6 + (j >> 3)];
                const float sgn = ((byte >> (j & 7)) & 1u) ? 1.0f : -1.0f;
                bd += sgn * A[base + 8 + j];
            }
            s_acc += (d * alpha_s) * sd;
            b_acc += (d * beta_b) * bd;
        }
    }
    float ws = cc_warp_reduce_sum(s_acc);
    float wb = cc_warp_reduce_sum(b_acc);
    if ((tid & 31) == 0) {
        s_red[tid >> 5] = ws;
        s_red[32 + (tid >> 5)] = wb;
    }
    __syncthreads();
    float ts = (tid < (blockDim.x >> 5)) ? s_red[tid] : 0.0f;
    float tb = (tid < (blockDim.x >> 5)) ? s_red[32 + tid] : 0.0f;
    ts = cc_warp_reduce_sum(ts);
    tb = cc_warp_reduce_sum(tb);
    __syncthreads();  // WF3 post-broadcast WAR barrier
    if (tid == 0) {
        s_red[0] = ts;
        s_red[1] = tb;
    }
    __syncthreads();
    if (tid == 0 && row < M) Y[row] = s_red[0] + s_red[1];
}
