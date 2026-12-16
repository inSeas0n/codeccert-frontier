"""Differential Lean 4.37.0 -> C11 / AVX-512F-VNNI / Python Verifier & SHA-256 Tamper Guard.

Verifies semantic fidelity (`W3`) by checking every codec round-trip and all 36x2=72
fused weight-activation pair vectors emitted by `lean/EmitGoldenVectors.lean` across
C11 reference, AVX-512F/VNNI DLL, unfused dequant baseline, and Python shim.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from codeccert.algebra import CodecId, select_fusion
from codeccert.codecs import decode_vector, dequant_dot_python, fused_dot_python
from codeccert.codegen_c import NativeKernelLibrary, load_native_library


@dataclass(frozen=True)
class GoldenCheckSummary:
    golden_sha256: str
    codec_roundtrips_total: int
    codec_roundtrips_passed: int
    matrix36_checks_total: int
    matrix36_checks_passed: int
    unique_pairs_passed: int
    k32_pairs_passed: int
    k120_pairs_passed: int
    max_abs_err_c11: float
    max_abs_err_avx512: float
    max_abs_err_python: float
    max_c11_vs_avx512_diff: float
    avx512_vnni_self_test: bool
    kernelguard_certs_ok: bool
    passed: bool


def compute_file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    h.update(path.read_bytes())
    return h.hexdigest()


def seal_golden_vectors(repo_root: Path) -> Path:
    golden_path = repo_root / "artifacts" / "golden_vectors.json"
    if not golden_path.exists():
        raise FileNotFoundError(f"Missing Lean golden vectors: {golden_path}")
    digest = compute_file_sha256(golden_path)
    seal_path = repo_root / "artifacts" / "golden_vectors.sha256"
    seal_path.write_text(f"{digest}  artifacts/golden_vectors.json\n", encoding="utf-8", newline="\n")
    return seal_path


def verify_golden_sha256(repo_root: Path) -> str:
    golden_path = repo_root / "artifacts" / "golden_vectors.json"
    seal_path = repo_root / "artifacts" / "golden_vectors.sha256"
    if not golden_path.exists():
        raise FileNotFoundError(f"Missing golden vectors: {golden_path}")
    if not seal_path.exists():
        raise FileNotFoundError(f"Missing golden vector SHA-256 seal: {seal_path}")
    expected_line = seal_path.read_text(encoding="utf-8").strip()
    expected_hash = expected_line.split()[0].lower()
    actual_hash = compute_file_sha256(golden_path).lower()
    if actual_hash != expected_hash:
        raise ValueError(f"Golden vector SHA-256 tamper detected! expected={expected_hash}, actual={actual_hash}")
    return actual_hash


def verify_golden_vectors_differential(
    repo_root: Path,
    lib: NativeKernelLibrary | None = None,
    require_seal: bool = True,
) -> GoldenCheckSummary:
    golden_path = repo_root / "artifacts" / "golden_vectors.json"
    digest = verify_golden_sha256(repo_root) if require_seal else compute_file_sha256(golden_path)

    data: dict[str, Any] = json.loads(golden_path.read_text(encoding="utf-8"))
    native = lib or load_native_library(repo_root)
    vnni_ok = native.avx512_vnni_self_test()
    if not vnni_ok:
        raise RuntimeError("AVX-512F/VNNI hardware self-test failed")

    # 1. Verify all 12 single-codec round-trip decode vectors (6 codecs x {K=32, K=120})
    rt_entries = data["codec_roundtrips"]
    rt_passed = 0
    for entry in rt_entries:
        cid = CodecId(entry["codec"])
        k = int(entry["K"])
        denom = float(entry["scale_denom"])
        raw = bytes(entry["bytes"])
        expected = np.array(entry["decoded_x8"], dtype=np.float64) / denom

        dec_py = decode_vector(cid, raw, k).astype(np.float64)
        dec_c11 = native.decode(cid, raw, k, backend="c11").astype(np.float64)
        dec_avx = native.decode(cid, raw, k, backend="avx512").astype(np.float64)

        if (
            np.array_equal(dec_py, expected)
            and np.array_equal(dec_c11, expected)
            and np.array_equal(dec_avx, expected)
        ):
            rt_passed += 1
        else:
            raise AssertionError(
                f"Codec round-trip mismatch for {cid.value} K={k}: "
                f"max_py={np.max(np.abs(dec_py - expected))}, "
                f"max_c11={np.max(np.abs(dec_c11 - expected))}, "
                f"max_avx={np.max(np.abs(dec_avx - expected))}"
            )

    # 2. Verify all 72 pair checks (36 pairs at K=32 + 36 pairs at K=120)
    pair_entries = data["matrix36_pairs"]
    pair_passed = 0
    k32_ok = 0
    k120_ok = 0
    unique_ok: set[tuple[str, str]] = set()
    max_err_c11 = 0.0
    max_err_avx = 0.0
    max_err_py = 0.0
    max_c11_avx = 0.0

    for entry in pair_entries:
        cw = CodecId(entry["weight_codec"])
        ca = CodecId(entry["act_codec"])
        k = int(entry["K"])
        bw = bytes(entry["weight_bytes"])
        ba = bytes(entry["act_bytes"])
        exact = float(entry["exact_dot_num"]) / float(entry["exact_dot_den"])
        expected_strat = entry["fusion_strategy"]
        if select_fusion(cw, ca).value != expected_strat:
            raise AssertionError(f"Fusion strategy mismatch for ({cw}, {ca})")

        y_py = fused_dot_python(cw, bw, ca, ba, k)
        y_deq_py = dequant_dot_python(cw, bw, ca, ba, k)
        y_c11 = native.fused_dot(cw, bw, ca, ba, k, backend="c11")
        y_deq_c11 = native.fused_dot(cw, bw, ca, ba, k, backend="dequant_c11")
        y_avx = native.fused_dot(cw, bw, ca, ba, k, backend="avx512")

        err_py = abs(y_py - exact)
        err_c11 = abs(y_c11 - exact)
        err_avx = abs(y_avx - exact)
        diff_c11_avx = abs(y_c11 - y_avx)

        max_err_py = max(max_err_py, err_py)
        max_err_c11 = max(max_err_c11, err_c11)
        max_err_avx = max(max_err_avx, err_avx)
        max_c11_avx = max(max_c11_avx, diff_c11_avx)

        # Dyadic exact golden vectors MUST match Lean rational exact value with 0.0 drift!
        if (
            err_py != 0.0
            or err_c11 != 0.0
            or err_avx != 0.0
            or abs(y_deq_py - exact) != 0.0
            or abs(y_deq_c11 - exact) != 0.0
        ):
            raise AssertionError(
                f"Differential parity mismatch on ({cw.value}, {ca.value}) K={k}: "
                f"lean={exact}, py={y_py}, c11={y_c11}, avx512={y_avx}, deq_c11={y_deq_c11}"
            )
        pair_passed += 1
        unique_ok.add((cw.value, ca.value))
        if k == 32:
            k32_ok += 1
        elif k == 120:
            k120_ok += 1

    # 3. Verify Lean KernelGuard DRF certificate booleans
    kg = data["kernelguard_drf_checks"]
    kg_ok = (
        kg.get("codeccert_vnni_tile_sm89") is True
        and kg.get("codeccert_lut_k4_sm89") is True
        and kg.get("codeccert_e8_metric_sm89") is True
        and kg.get("codeccert_fiber_safekv_sm89") is True
        and kg.get("codeccert_buggy_war_race_sm89") is False
    )
    if not kg_ok:
        raise AssertionError(f"KernelGuard DRF checks invalid: {kg}")

    passed = (
        rt_passed == len(rt_entries)
        and pair_passed == len(pair_entries)
        and len(unique_ok) == 36
        and k32_ok == 36
        and k120_ok == 36
        and vnni_ok
        and kg_ok
    )
    return GoldenCheckSummary(
        golden_sha256=digest,
        codec_roundtrips_total=len(rt_entries),
        codec_roundtrips_passed=rt_passed,
        matrix36_checks_total=len(pair_entries),
        matrix36_checks_passed=pair_passed,
        unique_pairs_passed=len(unique_ok),
        k32_pairs_passed=k32_ok,
        k120_pairs_passed=k120_ok,
        max_abs_err_c11=max_err_c11,
        max_abs_err_avx512=max_err_avx,
        max_abs_err_python=max_err_py,
        max_c11_vs_avx512_diff=max_c11_avx,
        avx512_vnni_self_test=vnni_ok,
        kernelguard_certs_ok=kg_ok,
        passed=passed,
    )


def summary_to_dict(s: GoldenCheckSummary) -> dict[str, Any]:
    return asdict(s)
