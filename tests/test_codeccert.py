"""Comprehensive pytest suite for CodecCert v1.0.0.

Covers:
  - Composable codec algebra & 6x6=36 fusion matrix
  - All 6 canonical codecs & GGUF block header helpers
  - Lean 4.37.0 golden-vector SHA-256 & 72-check differential parity (C11, AVX-512, Python)
  - Drop-in shims (approximate_by, CodecLinear, CodecKVCache) including K=120 tails
  - Static zero-header CUDA sm_89 + KernelGuard WF1-WF5 DRF certificates
  - All 12 adversarial red-team attacks (Cohort C)
  - Independent Z3 QF_BV + QF_NRA symbolic verification (10/10)
  - All 8 failing Lean 4.37.0 negative controls (rc=1, zero import errors)
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from bench.cohort_a_matrix36 import run_cohort_a
from bench.cohort_c_redteam_12atk import run_cohort_c
from codeccert import (
    ALL_CODECS,
    CODEC_SPECS,
    CodecId,
    CodecKVCache,
    CodecLinear,
    all_codec_pairs_36,
    approximate_by,
    encode_gguf_block_header,
    parse_gguf_block_header,
    plan_fusion,
    total_tile_bytes,
)
from codeccert.codecs import (
    e8_pack_word,
    e8_unpack_word,
    get_scale_min_k4,
    k4_build_lut16,
    pack_scales_k4,
    validate_e8_parity,
)
from codeccert.codegen_c import load_native_library
from codeccert.codegen_cuda import emit_static_cuda_bundle
from codeccert.verify import verify_golden_vectors_differential
from proofs.symbolic.verify_codeccert_z3 import run_all_z3_checks

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_algebra_matrix36_and_budgets() -> None:
    pairs = all_codec_pairs_36()
    assert len(pairs) == 36
    assert len(set(pairs)) == 36
    assert CODEC_SPECS[CodecId.Q4_0].packer.packed_bytes == 18
    assert CODEC_SPECS[CodecId.Q4_K_M].packer.packed_bytes == 144
    assert CODEC_SPECS[CodecId.Q8_0].packer.packed_bytes == 34
    assert CODEC_SPECS[CodecId.EZ_LATTICE_E8].packer.packed_bytes == 4
    assert CODEC_SPECS[CodecId.SPHERELUT_K4].packer.packed_bytes == 1
    assert CODEC_SPECS[CodecId.FIBER_SAFEKV_CONE].packer.packed_bytes == 8
    # Non-multiple K=120 byte budgets
    assert total_tile_bytes(120, CodecId.Q4_0) == 4 * 18
    assert total_tile_bytes(120, CodecId.Q4_K_M) == 1 * 144
    assert total_tile_bytes(120, CodecId.Q8_0) == 4 * 34
    for cw, ca in pairs:
        plan = plan_fusion(cw, ca)
        assert plan.lean_soundness_theorem.startswith("CodecCert.Fusion.")
        assert plan.kernelguard_schedule.endswith("_sm89")


def test_q4km_6bit_scale_min_roundtrip() -> None:
    sc = [0, 1, 31, 63, 16, 47, 55, 62]
    mn = [63, 48, 15, 0, 7, 33, 59, 61]
    packed = pack_scales_k4(sc, mn)
    assert len(packed) == 12
    for j in range(8):
        assert get_scale_min_k4(j, packed) == (sc[j], mn[j])


def test_e8_parity_and_k4_sign_fold() -> None:
    zs = [-8, 7, -3, 4, 1, -2, 5, -4]
    validate_e8_parity(zs)
    w = e8_pack_word(zs, 1)
    assert 0 <= w < (1 << 32)
    rec_zs, rec_h = e8_unpack_word(w)
    assert rec_zs == zs and rec_h == 1
    with pytest.raises(ValueError, match="parity"):
        e8_pack_word([1, 0, 0, 0, 0, 0, 0, 0], 0)

    lut = k4_build_lut16(np.float32(3.5), np.float32(-2.25))
    for i in range(16):
        assert float(lut[15 - i]) == -float(lut[i])


def test_gguf_header_roundtrip_and_tamper() -> None:
    for cid in ALL_CODECS:
        hdr = encode_gguf_block_header(cid, rows=16, cols=120)
        assert len(hdr) == 28
        parsed = parse_gguf_block_header(hdr)
        assert parsed.codec == cid
        assert parsed.rows == 16
        assert parsed.cols == 120
        assert parsed.row_bytes == total_tile_bytes(120, cid)
    with pytest.raises(ValueError, match="Invalid GGUF magic"):
        parse_gguf_block_header(b"BAD!" + bytes(24))


def test_dropin_shims_k120_and_all_codecs() -> None:
    rng = np.random.default_rng(42)
    w = rng.standard_normal((12, 120)).astype(np.float32) * 0.5
    b = rng.standard_normal(12).astype(np.float32) * 0.1
    x_1d = rng.standard_normal(120).astype(np.float32) * 0.5
    x_2d = rng.standard_normal((4, 120)).astype(np.float32) * 0.5

    qt = approximate_by(w, CodecId.SPHERELUT_K4)
    assert qt.shape == (12, 120)
    assert len(qt.to_gguf_blob()) == 28 + qt.nbytes
    assert qt.dequantize().shape == (12, 120)

    for cw, ca in (
        (CodecId.Q4_0, CodecId.Q8_0),
        (CodecId.Q4_K_M, CodecId.Q8_0),
        (CodecId.EZ_LATTICE_E8, CodecId.Q8_0),
        (CodecId.SPHERELUT_K4, CodecId.Q8_0),
        (CodecId.FIBER_SAFEKV_CONE, CodecId.Q8_0),
    ):
        lin_native = CodecLinear(w, cw, ca, bias=b, use_native=True)
        lin_py = CodecLinear(w, cw, ca, bias=b, use_native=False)
        np.testing.assert_allclose(lin_native(x_1d), lin_py(x_1d), rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(lin_native(x_2d), lin_py(x_2d), rtol=1e-5, atol=1e-5)
        assert lin_native.weight_compression_ratio() > 3.0

    kv = CodecKVCache(head_dim=120, key_codec=CodecId.FIBER_SAFEKV_CONE, use_native=True)
    kv_py = CodecKVCache(head_dim=120, key_codec=CodecId.FIBER_SAFEKV_CONE, use_native=False)
    for _ in range(6):
        k_vec = rng.standard_normal(120).astype(np.float32)
        v_vec = rng.standard_normal(120).astype(np.float32)
        kv.append(k_vec, v_vec)
        kv_py.append(k_vec, v_vec)
    assert len(kv) == 6
    assert kv.bits_per_dim_payload() == (2.0, 2.0)
    np.testing.assert_allclose(kv.attention_scores(x_1d), kv_py.attention_scores(x_1d), atol=1e-5)


def test_golden_vectors_differential_and_cohort_a() -> None:
    lib = load_native_library(REPO_ROOT)
    assert lib.avx512_vnni_self_test() is True
    summary = verify_golden_vectors_differential(REPO_ROOT, lib=lib, require_seal=True)
    assert summary.passed is True
    assert summary.codec_roundtrips_passed == 12
    assert summary.matrix36_checks_passed == 72
    assert summary.unique_pairs_passed == 36
    assert summary.k32_pairs_passed == 36
    assert summary.k120_pairs_passed == 36
    assert summary.max_abs_err_c11 == 0.0
    assert summary.max_abs_err_avx512 == 0.0
    assert summary.max_abs_err_python == 0.0

    res_a = run_cohort_a(REPO_ROOT, lib=lib)
    assert res_a["passed"] is True
    assert res_a["fp_matrix36_passed"] == 36


def test_static_cuda_sm89_bundle() -> None:
    manifest = emit_static_cuda_bundle(REPO_ROOT)
    assert manifest["phase1_gpu_launches"] == 0
    assert manifest["zero_header_verified"] is True
    certs = manifest["kernelguard_certificates"]
    assert isinstance(certs, list) and len(certs) == 4
    assert all(c["passed"] is True for c in certs)


def test_cohort_c_redteam_12_attacks() -> None:
    lib = load_native_library(REPO_ROOT)
    res_c = run_cohort_c(REPO_ROOT, lib=lib)
    assert res_c["passed"] is True
    assert res_c["blocked_attacks"] == 12


def test_z3_symbolic_suite() -> None:
    results = run_all_z3_checks()
    assert len(results) == 10
    assert all(r.passed for r in results)


def test_lean_negative_controls_fail_on_elaboration() -> None:
    lake = shutil.which("lake")
    if lake is None:
        for cand in ("lake.exe", "lake"):
            elan_lake = Path.home() / ".elan" / "bin" / cand
            if elan_lake.exists():
                lake = str(elan_lake)
                break
    assert lake is not None, "lake executable not found on PATH or ~/.elan/bin"

    neg_files = sorted((REPO_ROOT / "lean" / "neg").glob("neg_*.lean"))
    assert len(neg_files) >= 8
    for nf in neg_files:
        proc = subprocess.run(
            [
                lake,
                "-d",
                "lean",
                "env",
                "lean",
                "-D",
                "warningAsError=true",
                "-D",
                "warn.sorry=true",
                str(nf),
            ],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=60,
        )
        combined = proc.stdout + proc.stderr
        assert proc.returncode == 1, f"{nf.name} unexpectedly returned rc={proc.returncode}"
        assert "unknown module" not in combined.lower(), f"{nf.name} failed on missing import"
        assert "does not exist" not in combined.lower(), f"{nf.name} failed on missing olean"
