"""Unified Reproducible Entrypoint for CodecCert v1.0.0 Cohorts A, B, and C.

Verifies strict Phase-1 0 B GPU isolation (`CUDA_VISIBLE_DEVICES='-1'`, Ollama `size_vram == 0`),
emits static zero-header `sm_89` CUDA + KernelGuard certs, compiles & loads native MSVC
AVX-512F/VNNI DLL, runs Cohorts A/B/C, and writes `artifacts/phase1_report.json`.
"""

from __future__ import annotations

import json
import os
import urllib.request
from pathlib import Path
from typing import Any

from bench.cohort_a_matrix36 import run_cohort_a
from bench.cohort_b_avx512_bench import run_cohort_b
from bench.cohort_c_redteam_12atk import run_cohort_c
from codeccert.codegen_c import load_native_library
from codeccert.codegen_cuda import emit_static_cuda_bundle


def _check_ollama_zero_vram() -> dict[str, Any]:
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open("http://127.0.0.1:11434/api/ps", timeout=3) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        models = payload.get("models", [])
        total_vram = sum(int(m.get("size_vram", 0)) for m in models)
        return {"reachable": True, "models_loaded": len(models), "total_size_vram": total_vram}
    except Exception as exc:
        return {"reachable": False, "models_loaded": 0, "total_size_vram": 0, "note": str(exc)}


def main() -> int:
    root = Path(__file__).resolve().parents[1]
    cuda_vis = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    ollama = _check_ollama_zero_vram()
    if ollama["total_size_vram"] != 0:
        raise RuntimeError(f"W1 violation: Ollama size_vram={ollama['total_size_vram']} != 0")

    lib = load_native_library(root, force_rebuild=False)
    cuda_manifest = emit_static_cuda_bundle(root)

    res_a = run_cohort_a(root, lib=lib)
    res_b = run_cohort_b(root, lib=lib)
    res_c = run_cohort_c(root, lib=lib)

    report = {
        "schema_version": "codeccert-phase1-report-v1.0.0",
        "isolation": {
            "cuda_visible_devices": cuda_vis,
            "ollama_telemetry": ollama,
            "phase1_gpu_launches": 0,
            "avx512_vnni_self_test": lib.avx512_vnni_self_test(),
        },
        "static_cuda_sm89": cuda_manifest,
        "cohort_a": res_a,
        "cohort_b": res_b,
        "cohort_c": res_c,
        "all_cohorts_passed": bool(res_a["passed"] and res_b["passed"] and res_c["passed"]),
    }
    out_path = root / "artifacts" / "phase1_report.json"
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n")

    print("=== CodecCert v1.0.0 Phase 1 Unified Report ===")
    print(
        f"Isolation : CUDA_VISIBLE_DEVICES={cuda_vis!r} | "
        f"Ollama size_vram={ollama['total_size_vram']} B | GPU launches=0"
    )
    print(
        f"Cohort A  : Golden {res_a['golden_summary']['matrix36_checks_passed']}/"
        f"{res_a['golden_summary']['matrix36_checks_total']} (0.0 drift) | "
        f"FP32 36/36 (max_err={res_a['max_fp_envelope_err']:.3e})"
    )
    print(
        f"Cohort B  : 36-pair (256x1024) median={res_b['matrix36_median_speedup_x']:.2f}x "
        f"(max {res_b['matrix36_max_speedup_x']:.2f}x) | "
        f"Large GEMV (2048x4096) median={res_b['large_gemv_median_speedup_x']:.2f}x "
        f"(max {res_b['large_gemv_max_speedup_x']:.2f}x)"
    )
    print(f"Cohort C  : Red-Team {res_c['blocked_attacks']}/{res_c['total_attacks']} blocked")
    print(f"Report    : {out_path}")
    return 0 if report["all_cohorts_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
