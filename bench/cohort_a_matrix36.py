"""Cohort A: Full 6x6 = 36 Pair Differential Parity Audit (Lean <-> C11 <-> AVX-512 <-> Python).

Verifies:
  1. Exact 0.0-drift parity against Lean 4.37.0 `artifacts/golden_vectors.json` across
     all 12 single-codec round-trips and all 72 pair checks (36 at K=32, 36 at K=120).
  2. Non-dyadic randomized FP32 differential parity across all 36 pairs at K=120 and K=256,
     including drop-in `CodecLinear` and `CodecKVCache` shims, within outward error envelopes.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from codeccert.algebra import all_codec_pairs_36, plan_fusion
from codeccert.codecs import encode_vector, fused_dot_python
from codeccert.codegen_c import NativeKernelLibrary, load_native_library
from codeccert.codegen_cuda import emit_cuda_pair_cert
from codeccert.shim import CodecKVCache, CodecLinear
from codeccert.verify import (
    seal_golden_vectors,
    summary_to_dict,
    verify_golden_vectors_differential,
)


def run_cohort_a(repo_root: Path, lib: NativeKernelLibrary | None = None) -> dict[str, Any]:
    native = lib or load_native_library(repo_root)
    seal_golden_vectors(repo_root)
    golden = verify_golden_vectors_differential(repo_root, lib=native, require_seal=True)

    rng = np.random.default_rng(20261216)
    pair_rows: list[dict[str, Any]] = []
    max_fp_envelope_err = 0.0
    max_fp_c11_avx_diff = 0.0

    for cw, ca in all_codec_pairs_36():
        plan = plan_fusion(cw, ca)
        kg = emit_cuda_pair_cert(cw, ca)
        if not kg.passed:
            raise AssertionError(f"KernelGuard failed for ({cw.value}, {ca.value}): {kg.reason}")

        worst_pair_err = 0.0
        worst_c11_avx = 0.0
        for k in (120, 256):
            w_fp = rng.standard_normal(k).astype(np.float32) * 0.5
            a_fp = rng.standard_normal(k).astype(np.float32) * 0.5
            bw = encode_vector(cw, w_fp)
            ba = encode_vector(ca, a_fp)

            y_py = fused_dot_python(cw, bw, ca, ba, k)
            y_c11 = native.fused_dot(cw, bw, ca, ba, k, backend="c11")
            y_avx = native.fused_dot(cw, bw, ca, ba, k, backend="avx512")
            y_deq = native.fused_dot(cw, bw, ca, ba, k, backend="dequant_c11")

            err = max(abs(y_avx - y_deq), abs(y_c11 - y_deq), abs(y_py - y_deq))
            tol = 1e-4 * (1.0 + abs(y_deq))
            if err > tol:
                raise AssertionError(
                    f"FP envelope exceeded on ({cw.value}, {ca.value}) K={k}: "
                    f"err={err} > tol={tol} (avx={y_avx}, deq={y_deq})"
                )
            diff_ca = abs(y_c11 - y_avx)
            if diff_ca > 1e-5 * (1.0 + abs(y_c11)):
                raise AssertionError(f"C11 vs AVX-512 drift on ({cw.value}, {ca.value}) K={k}: {diff_ca}")
            worst_pair_err = max(worst_pair_err, err)
            worst_c11_avx = max(worst_c11_avx, diff_ca)

        max_fp_envelope_err = max(max_fp_envelope_err, worst_pair_err)
        max_fp_c11_avx_diff = max(max_fp_c11_avx_diff, worst_c11_avx)
        pair_rows.append(
            {
                "weight_codec": cw.value,
                "act_codec": ca.value,
                "fusion_strategy": plan.strategy.value,
                "lean_theorem": plan.lean_soundness_theorem,
                "kernelguard_schedule": plan.kernelguard_schedule,
                "kernelguard_passed": kg.passed,
                "max_fp_envelope_err": worst_pair_err,
                "max_c11_vs_avx512_diff": worst_c11_avx,
                "passed": True,
            }
        )

    # Drop-in shim parity spot-check at non-multiple K=120
    w_mat = rng.standard_normal((16, 120)).astype(np.float32) * 0.5
    x_vec = rng.standard_normal(120).astype(np.float32) * 0.5
    lin_native = CodecLinear(w_mat, "Q4_0", "Q8_0", use_native=True)
    lin_py = CodecLinear(w_mat, "Q4_0", "Q8_0", use_native=False)
    shim_diff = float(np.max(np.abs(lin_native(x_vec) - lin_py(x_vec))))
    if shim_diff > 1e-5:
        raise AssertionError(f"CodecLinear native vs Python parity failed: {shim_diff}")

    kv_native = CodecKVCache(head_dim=120, use_native=True)
    kv_py = CodecKVCache(head_dim=120, use_native=False)
    for _ in range(8):
        kv_k = rng.standard_normal(120).astype(np.float32)
        kv_v = rng.standard_normal(120).astype(np.float32)
        kv_native.append(kv_k, kv_v)
        kv_py.append(kv_k, kv_v)
    kv_diff = float(np.max(np.abs(kv_native.attention_scores(x_vec) - kv_py.attention_scores(x_vec))))
    if kv_diff > 1e-5:
        raise AssertionError(f"CodecKVCache native vs Python parity failed: {kv_diff}")

    return {
        "cohort": "A_matrix36_differential_parity",
        "golden_summary": summary_to_dict(golden),
        "fp_matrix36_passed": len(pair_rows),
        "fp_matrix36_total": 36,
        "max_fp_envelope_err": max_fp_envelope_err,
        "max_fp_c11_vs_avx512_diff": max_fp_c11_avx_diff,
        "codec_linear_k120_diff": shim_diff,
        "codec_kvcache_k120_diff": kv_diff,
        "pairs": pair_rows,
        "passed": golden.passed and len(pair_rows) == 36,
    }


def main() -> int:
    root = Path(__file__).resolve().parents[1]
    res = run_cohort_a(root)
    print(
        f"[Cohort A] Golden: {res['golden_summary']['matrix36_checks_passed']}/"
        f"{res['golden_summary']['matrix36_checks_total']} (0.0 drift) | "
        f"FP32 36-pair: {res['fp_matrix36_passed']}/36 "
        f"(max_err={res['max_fp_envelope_err']:.3e}) | "
        f"Shims K=120 diff: linear={res['codec_linear_k120_diff']:.2e}, "
        f"kv={res['codec_kvcache_k120_diff']:.2e}"
    )
    out = root / "artifacts" / "cohort_a_report.json"
    out.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8", newline="\n")
    return 0 if res["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
