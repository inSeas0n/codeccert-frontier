"""Cohort B: Quiescent Ryzen 7 9800X3D AVX-512F/VNNI Fused-vs-Dequant Benchmark (0 B GPU).

Measures interleaved median latencies, fused-vs-dequant speedups, compressed weight footprints,
and effective memory bandwidth (GB/s) across:
  1. All 6x6 = 36 weight-activation pairs at (M=256, K=1024).
  2. Large LLM-scale decode GEMV (M=2048, K=4096) for all 6 canonical weight codecs x Q8_0.
"""

from __future__ import annotations

import json
import statistics
import time
from pathlib import Path
from typing import Any

import numpy as np

from codeccert.algebra import (
    ALL_CODECS,
    CodecId,
    all_codec_pairs_36,
    select_fusion,
    total_tile_bytes,
)
from codeccert.codecs import encode_vector
from codeccert.codegen_c import NativeKernelLibrary, load_native_library


def _prepare_gemv_buffers(
    cw: CodecId, ca: CodecId, m: int, k: int, rng: np.random.Generator
) -> tuple[np.ndarray, int, np.ndarray]:
    # Encode a representative bank of 16 distinct rows and tile to M rows to avoid
    # spending benchmark setup time in Python quantizers while keeping full M*row_bytes footprint.
    row_bytes = total_tile_bytes(k, cw)
    bank = min(m, 16)
    bank_buf = np.empty((bank, row_bytes), dtype=np.uint8)
    for r in range(bank):
        w_row = rng.standard_normal(k).astype(np.float32) * 0.25
        bank_buf[r] = np.frombuffer(encode_vector(cw, w_row), dtype=np.uint8)
    reps = (m + bank - 1) // bank
    w_mat = np.tile(bank_buf, (reps, 1))[:m].reshape(-1).copy()

    a_vec = rng.standard_normal(k).astype(np.float32) * 0.25
    a_buf = np.frombuffer(encode_vector(ca, a_vec), dtype=np.uint8).copy()
    return w_mat, row_bytes, a_buf


def _bench_pair(
    lib: NativeKernelLibrary,
    cw: CodecId,
    ca: CodecId,
    m: int,
    k: int,
    w_mat: np.ndarray,
    row_bytes: int,
    a_buf: np.ndarray,
    warmups: int = 2,
    repeats: int = 7,
) -> dict[str, Any]:
    for _ in range(warmups):
        _ = lib.gemv(cw, w_mat, row_bytes, ca, a_buf, m, k, fused=True)
        _ = lib.gemv(cw, w_mat, row_bytes, ca, a_buf, m, k, fused=False)

    fused_times: list[float] = []
    deq_times: list[float] = []
    max_diff = 0.0

    # Interleaved A/B timing prevents thermal/clock drift bias
    for rep in range(repeats):
        if rep % 2 == 0:
            t0 = time.perf_counter()
            yf = lib.gemv(cw, w_mat, row_bytes, ca, a_buf, m, k, fused=True)
            t1 = time.perf_counter()
            yd = lib.gemv(cw, w_mat, row_bytes, ca, a_buf, m, k, fused=False)
            t2 = time.perf_counter()
            fused_times.append(t1 - t0)
            deq_times.append(t2 - t1)
        else:
            t0 = time.perf_counter()
            yd = lib.gemv(cw, w_mat, row_bytes, ca, a_buf, m, k, fused=False)
            t1 = time.perf_counter()
            yf = lib.gemv(cw, w_mat, row_bytes, ca, a_buf, m, k, fused=True)
            t2 = time.perf_counter()
            deq_times.append(t1 - t0)
            fused_times.append(t2 - t1)
        if rep == 0:
            max_diff = float(np.max(np.abs(yf - yd)))

    med_fused_ms = statistics.median(fused_times) * 1e3
    med_deq_ms = statistics.median(deq_times) * 1e3
    speedup = med_deq_ms / max(med_fused_ms, 1e-9)
    compressed_bytes = int(w_mat.nbytes + a_buf.nbytes)
    fp32_mat_bytes = m * k * 4
    fused_gb_s = (compressed_bytes / 1e9) / max(statistics.median(fused_times), 1e-9)
    deq_gb_s = (compressed_bytes / 1e9) / max(statistics.median(deq_times), 1e-9)
    return {
        "weight_codec": cw.value,
        "act_codec": ca.value,
        "fusion_strategy": select_fusion(cw, ca).value,
        "M": m,
        "K": k,
        "fused_ms": round(med_fused_ms, 4),
        "dequant_ms": round(med_deq_ms, 4),
        "speedup_x": round(speedup, 3),
        "compressed_bytes": compressed_bytes,
        "fp32_materialized_bytes_avoided": fp32_mat_bytes,
        "compression_ratio_x": round(fp32_mat_bytes / max(1, w_mat.nbytes), 3),
        "fused_eff_gb_s": round(fused_gb_s, 3),
        "dequant_eff_gb_s": round(deq_gb_s, 3),
        "max_abs_diff": max_diff,
    }


def run_cohort_b(repo_root: Path, lib: NativeKernelLibrary | None = None) -> dict[str, Any]:
    native = lib or load_native_library(repo_root)
    rng = np.random.default_rng(9800)

    # 1. Full 36-pair matrix at (M=256, K=1024)
    m_small, k_small = 256, 1024
    matrix36_rows: list[dict[str, Any]] = []
    # Cache encoded matrices per codec to avoid re-encoding 36 times
    w_cache_s: dict[CodecId, tuple[np.ndarray, int]] = {}
    a_cache_s: dict[CodecId, np.ndarray] = {}
    for cid in ALL_CODECS:
        w_mat, row_b, a_buf = _prepare_gemv_buffers(cid, cid, m_small, k_small, rng)
        w_cache_s[cid] = (w_mat, row_b)
        a_cache_s[cid] = a_buf

    for cw, ca in all_codec_pairs_36():
        w_mat, row_b = w_cache_s[cw]
        a_buf = a_cache_s[ca]
        row = _bench_pair(native, cw, ca, m_small, k_small, w_mat, row_b, a_buf, warmups=2, repeats=7)
        matrix36_rows.append(row)

    # 2. Large LLM-scale GEMV (M=2048, K=4096) for all 6 weight codecs x Q8_0 activation
    m_large, k_large = 2048, 4096
    large_rows: list[dict[str, Any]] = []
    _, _, a_q8_large = _prepare_gemv_buffers(CodecId.Q8_0, CodecId.Q8_0, 16, k_large, rng)
    for cw in ALL_CODECS:
        w_mat, row_b, _ = _prepare_gemv_buffers(cw, CodecId.Q8_0, m_large, k_large, rng)
        row = _bench_pair(
            native,
            cw,
            CodecId.Q8_0,
            m_large,
            k_large,
            w_mat,
            row_b,
            a_q8_large,
            warmups=2,
            repeats=7,
        )
        large_rows.append(row)

    speedups_36 = [r["speedup_x"] for r in matrix36_rows]
    speedups_large = [r["speedup_x"] for r in large_rows]
    return {
        "cohort": "B_avx512_vnni_9800x3d_bench",
        "gpu_bytes_used": 0,
        "matrix36_shape": {"M": m_small, "K": k_small},
        "matrix36_median_speedup_x": round(statistics.median(speedups_36), 3),
        "matrix36_min_speedup_x": round(min(speedups_36), 3),
        "matrix36_max_speedup_x": round(max(speedups_36), 3),
        "large_gemv_shape": {"M": m_large, "K": k_large},
        "large_gemv_median_speedup_x": round(statistics.median(speedups_large), 3),
        "large_gemv_max_speedup_x": round(max(speedups_large), 3),
        "large_gemv_results": large_rows,
        "matrix36_results": matrix36_rows,
        "passed": len(matrix36_rows) == 36 and len(large_rows) == 6,
    }


def main() -> int:
    root = Path(__file__).resolve().parents[1]
    res = run_cohort_b(root)
    print(
        f"[Cohort B] 36-pair (256x1024): median={res['matrix36_median_speedup_x']:.2f}x "
        f"(range {res['matrix36_min_speedup_x']:.2f}x..{res['matrix36_max_speedup_x']:.2f}x)"
    )
    print("[Cohort B] Large GEMV (2048x4096) x Q8_0:")
    for r in res["large_gemv_results"]:
        print(
            f"  {r['weight_codec']:18s} ({r['fusion_strategy']:24s}) | "
            f"fused={r['fused_ms']:6.3f} ms | deq={r['dequant_ms']:6.3f} ms | "
            f"speedup={r['speedup_x']:5.2f}x | bw={r['fused_eff_gb_s']:5.2f} GB/s | "
            f"comp={r['compression_ratio_x']:4.2f}x"
        )
    out = root / "artifacts" / "cohort_b_report.json"
    out.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8", newline="\n")
    return 0 if res["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
