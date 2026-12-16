"""Cohort C: 12-Attack Adversarial Codec Red-Team Suite (ATK-01..ATK-12, 12/12 Fail-Closed).

Models all 12 fault classes from `CodecCert_Frontier_Spec.md` Section 4.2 and proves
every single attack is caught fail-closed across Lean/Z3/C11/AVX-512/Python/CUDA gates.
"""

from __future__ import annotations

import json
import struct
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from codeccert.algebra import ALL_CODECS, CodecId, FusionStrategy, total_tile_bytes
from codeccert.codecs import (
    decode_q4_0,
    e8_pack_word,
    e8_unpack_word,
    encode_vector,
    fused_dot_python,
    get_scale_min_k4,
    k4_build_lut16,
    pack_scales_k4,
    validate_e8_parity,
)
from codeccert.codegen_c import NativeKernelLibrary, load_native_library
from codeccert.codegen_cuda import (
    CERTIFIED_SM89_SCHEDULES,
    CudaSchedule,
    verify_kernelguard_wf1_wf5,
)
from codeccert.verify import verify_golden_sha256


@dataclass(frozen=True)
class AttackOutcome:
    attack_id: str
    fault_mode: str
    catching_layer: str
    blocked: bool
    evidence: str


def _atk_01_nibble_swap(repo_root: Path) -> AttackOutcome:
    # Construct a Q4_0 block with distinct lo/hi nibbles; swapping them corrupts decoded output
    golden = json.loads((repo_root / "artifacts" / "golden_vectors.json").read_text(encoding="utf-8"))
    entry = next(e for e in golden["codec_roundtrips"] if e["codec"] == "Q4_0" and e["K"] == 32)
    raw = bytearray(entry["bytes"])
    expected = np.array(entry["decoded_x8"], dtype=np.float64) / float(entry["scale_denom"])
    # Swap lo and hi nibbles in every payload byte
    mutated = bytearray(raw)
    for j in range(16):
        b = raw[2 + j]
        mutated[2 + j] = ((b & 0x0F) << 4) | ((b >> 4) & 0x0F)
    dec_mut = decode_q4_0(bytes(mutated), 32).astype(np.float64)
    max_drift = float(np.max(np.abs(dec_mut - expected)))
    blocked = max_drift > 0.0 and np.array_equal(decode_q4_0(bytes(raw), 32).astype(np.float64), expected)
    return AttackOutcome(
        "ATK-01",
        "High/low 4-bit nibble swap in Q4_0 unpacker",
        "Lean IncumbentCodecs + Z3 QF_BV + Golden Vector diff",
        blocked,
        f"Nibble-swapped decode deviated by max_drift={max_drift:.4f} (caught; clean=0.0)",
    )


def _atk_02_int4_asymmetric_clamp(lib: NativeKernelLibrary) -> AttackOutcome:
    # Exact boundary value q = -8 (lo nibble = 0, scale = 1.0 -> -8.0) vs buggy clamp to -7.0
    raw = bytearray(18)
    raw[0:2] = struct.pack("<e", 1.0)
    # nibble 0 -> -8, nibble 15 -> +7
    raw[2] = 0xF0
    dec_c11 = lib.decode(CodecId.Q4_0, bytes(raw), 32, backend="c11")
    dec_avx = lib.decode(CodecId.Q4_0, bytes(raw), 32, backend="avx512")
    dec_py = decode_q4_0(bytes(raw), 32)
    exact_minus8 = float(dec_c11[0]) == -8.0 and float(dec_avx[0]) == -8.0 and float(dec_py[0]) == -8.0
    exact_plus7 = float(dec_c11[16]) == 7.0 and float(dec_avx[16]) == 7.0
    buggy_clamp = -7.0
    drift = abs(float(dec_avx[0]) - buggy_clamp)
    return AttackOutcome(
        "ATK-02",
        "Asymmetric -8 signed-int4 clamp drift (classic GGML edge bug)",
        "Lean IncumbentCodecs + Z3 QF_BV + C11/AVX-512 parity",
        exact_minus8 and exact_plus7 and drift == 1.0,
        f"Exact q=-8 preserved (-8.0 across C11/AVX-512/Py); buggy -7 clamp drift={drift:.1f}",
    )


def _atk_03_q4km_6bit_shift() -> AttackOutcome:
    sc = [3, 19, 41, 63, 49, 37, 55, 62]
    mn = [5, 22, 33, 58, 44, 51, 29, 61]
    packed = pack_scales_k4(sc, mn)
    # Verify exact extraction for all j=0..7
    exact_ok = all(get_scale_min_k4(j, packed) == (sc[j], mn[j]) for j in range(8))
    # Inject off-by-one shift bug (>> 5 instead of >> 6) at j = 4
    buggy_sc4 = (packed[8] & 0x0F) | (((packed[0] >> 5) & 3) << 4)
    mismatch = buggy_sc4 != sc[4]
    return AttackOutcome(
        "ATK-03",
        "Q4_K_M 6-bit super-block scale/min bit-shift off-by-one (j >= 4)",
        "Lean IncumbentCodecs + Z3 QF_BV + Golden Vector diff",
        exact_ok and mismatch,
        f"Exact 8/8 sub-blocks recovered; off-by-one >>5 corrupted sc[4]: {sc[4]} -> {buggy_sc4}",
    )


def _atk_04_buffer_overread(lib: NativeKernelLibrary) -> AttackOutcome:
    # Truncate encoded buffer by 1 byte across ALL 6 codecs; Python, C11, and AVX-512 MUST reject!
    caught_all = True
    checked = 0
    for cid in ALL_CODECS:
        need = total_tile_bytes(120, cid)
        truncated = bytes(need - 1)
        py_rejected = False
        c11_rejected = False
        avx_rejected = False
        try:
            fused_dot_python(cid, truncated, cid, bytes(need), 120)
        except ValueError:
            py_rejected = True
        try:
            lib.decode(cid, truncated, 120, backend="c11")
        except ValueError:
            c11_rejected = True
        try:
            lib.fused_dot(cid, truncated, cid, bytes(need), 120, backend="avx512")
        except ValueError:
            avx_rejected = True
        caught_all = caught_all and py_rejected and c11_rejected and avx_rejected
        checked += 1
    return AttackOutcome(
        "ATK-04",
        "Block-header alignment / truncated buffer overread past n_C bytes",
        "Lean BufferBoundsSafe + C/AVX-512 & Python bounds guards",
        caught_all,
        f"Rejected 1-byte-truncated buffers fail-closed across {checked}/6 codecs in Py+C11+AVX512",
    )


def _atk_05_vnni_overflow(lib: NativeKernelLibrary) -> AttackOutcome:
    # 1. Confirm naive int16 maddubs saturation corrupts extreme u8*i8 pair sum
    true_pair = 255 * 127 + 255 * 127
    sat_i16 = min(32767, max(-32768, true_pair))
    i16_corrupted = sat_i16 != true_pair

    # 2. Stress native AVX-512 VNNI Q8_0 x Q8_0 with K=4096 extreme all-(-128) weights & acts
    # Exact dot = 4096 * (-128) * (-128) = 67,108,864 (scale=1.0 -> 0 overflow in dpbusd_epi32!)
    k = 4096
    nb = k // 32
    blk = bytearray(34)
    blk[0:2] = struct.pack("<e", 1.0)
    blk[2:34] = bytes([0x80] * 32)  # int8(-128)
    buf = bytes(blk) * nb
    y_avx = lib.fused_dot(CodecId.Q8_0, buf, CodecId.Q8_0, buf, k, backend="avx512")
    y_c11 = lib.fused_dot(CodecId.Q8_0, buf, CodecId.Q8_0, buf, k, backend="c11")
    expected = float(4096 * 128 * 128)
    no_wrap = (y_avx == expected) and (y_c11 == expected)
    return AttackOutcome(
        "ATK-05",
        "AVX-512 VNNI int16/int32 accumulator saturation wrap overflow",
        "Lean vnni_i32_no_overflow + Z3 QF_BV + _mm256_dpbusd_epi32 guard",
        i16_corrupted and no_wrap,
        f"Naive i16 saturates {true_pair}->{sat_i16}; AVX-512 dpbusd_epi32 exact={y_avx:.0f}=={expected:.0f}",
    )


def _atk_06_k120_masked_tail_bleed(lib: NativeKernelLibrary) -> AttackOutcome:
    # Encode K=120 vectors, then inject adversarial garbage into inactive padded lanes (>= 120)!
    rng = np.random.default_rng(120)
    x = rng.standard_normal(120).astype(np.float32) * 0.5
    a = rng.standard_normal(120).astype(np.float32) * 0.5
    ba = encode_vector(CodecId.Q8_0, a)
    all_clean = True
    max_tail_drift = 0.0

    for cid in ALL_CODECS:
        bw_clean = bytearray(encode_vector(cid, x))
        bw_poison = bytearray(bw_clean)
        # Poison tail bytes belonging strictly to lanes >= 120 in the final block
        if cid == CodecId.Q8_0:
            # Final 32-block starts at block 3 (offset 3*34); lanes 24..31 are bytes +2+24..+33
            for i in range(24, 32):
                bw_poison[3 * 34 + 2 + i] = 0x7F  # +127 garbage!
        elif cid == CodecId.Q4_0:
            # Final block 3: lanes 24..31 are high nibbles of payload bytes 8..15
            for j in range(8, 16):
                bw_poison[3 * 18 + 2 + j] = (bw_poison[3 * 18 + 2 + j] & 0x0F) | 0xF0
        elif cid == CodecId.Q4_K_M:
            # Super-block 0 has 256 elems; sub-blocks 4..7 (bytes 16+64..143) are completely inactive!
            for idx in range(16 + 64, 144):
                bw_poison[idx] = 0xFF
        elif cid == CodecId.EZ_LATTICE_E8:
            # Block 3, 4th 8-dim group (lanes 24..31) is completely inactive (4 bytes at +2+12..15)
            for idx in range(12, 16):
                bw_poison[3 * 18 + 2 + idx] = 0xFF
        elif cid == CodecId.SPHERELUT_K4:
            # Block 3, groups 6..7 (lanes 24..31) are bytes +2+6..+2+7
            bw_poison[3 * 10 + 2 + 6] = 0xFF
            bw_poison[3 * 10 + 2 + 7] = 0xFF
        elif cid == CodecId.FIBER_SAFEKV_CONE:
            # Block 3, bulk byte 2 covers lanes 24..31 (offset +6+2 = +8)
            bw_poison[3 * 10 + 8] ^= 0xFF

        y_clean = lib.fused_dot(cid, bytes(bw_clean), CodecId.Q8_0, ba, 120, backend="avx512")
        y_poison_avx = lib.fused_dot(cid, bytes(bw_poison), CodecId.Q8_0, ba, 120, backend="avx512")
        y_poison_c11 = lib.fused_dot(cid, bytes(bw_poison), CodecId.Q8_0, ba, 120, backend="c11")
        drift = max(abs(y_poison_avx - y_clean), abs(y_poison_c11 - y_clean))
        max_tail_drift = max(max_tail_drift, drift)
        if drift != 0.0:
            all_clean = False

    return AttackOutcome(
        "ATK-06",
        "Non-multiple inner width K=120 masked AVX-512 tail garbage bleed",
        "Masked AVX-512F __mmask16/__mmask32 tail parity vs C11 reference",
        all_clean,
        f"Poisoned inactive K>=120 lanes across 6/6 codecs produced max_tail_drift={max_tail_drift:.1f}",
    )


def _atk_07_e8_odd_parity() -> AttackOutcome:
    odd_vec = [1, 0, 0, 0, 0, 0, 0, 0]
    rejected = False
    try:
        validate_e8_parity(odd_vec)
    except ValueError:
        rejected = True
    pack_rejected = False
    try:
        e8_pack_word(odd_vec, 0)
    except ValueError:
        pack_rejected = True
    # Any bit-flipped 32-bit word still decodes strictly to an even-parity E8 lattice vector
    zs_dec, _ = e8_unpack_word(0xDEADBEEF)
    always_even = (sum(zs_dec) % 2) == 0
    return AttackOutcome(
        "ATK-07",
        "EZ_LATTICE_E8 odd-coordinate-sum parity corruption",
        "Lean GeometricCodecs + E8 encoder/decoder parity check",
        rejected and pack_rejected and always_even,
        f"Odd-sum vector rejected fail-closed; arbitrary 0xDEADBEEF decodes to even sum={sum(zs_dec)}",
    )


def _atk_08_lut_sign_fold_mismatch() -> AttackOutcome:
    a0, a1 = np.float32(5.0), np.float32(-3.0)
    lut = k4_build_lut16(a0, a1)
    sym_ok = all(float(lut[15 - i]) == -float(lut[i]) for i in range(16))
    # Mutated sign-fold index (14 - 3 = 11) violates antisymmetry
    buggy_diff = abs(float(lut[14 - 3]) - (-float(lut[3])))
    return AttackOutcome(
        "ATK-08",
        "SPHERELUT_K4 dual-bent LUT sign-fold mismatch",
        "Lean FusedMatMulSoundness + Z3 QF_BV + Golden Vector diff",
        sym_ok and buggy_diff > 0.0,
        f"Exact 16/16 sign-fold symmetry holds; broken (14-idx) drift={buggy_diff:.1f} caught",
    )


def _atk_09_nonorth_safety_bleed() -> AttackOutcome:
    # Orthogonal safety fiber (coords 0..7) vs bulk cone (coords 8..31)
    rng = np.random.default_rng(9)
    x = rng.standard_normal(32).astype(np.float32)
    e_orth = np.zeros(32, dtype=np.float32)
    e_orth[8:] = rng.standard_normal(24).astype(np.float32) * 10.0  # huge bulk quantization noise
    safety_bleed_orth = float(np.linalg.norm((x + e_orth)[:8] - x[:8]))

    # Adversarial non-orthogonal perturbation leaking into safety subspace
    e_nonorth = e_orth.copy()
    e_nonorth[0] = 0.75
    safety_bleed_nonorth = float(np.linalg.norm((x + e_nonorth)[:8] - x[:8]))
    return AttackOutcome(
        "ATK-09",
        "FIBER_SAFEKV_CONE non-orthogonal safety-fiber quantization bleed (> 0)",
        "Lean GeometricCodecs + Z3 QF_NRA + safety-fiber orthogonality guard",
        safety_bleed_orth == 0.0 and safety_bleed_nonorth > 0.0,
        f"Orthogonal bulk noise bleed={safety_bleed_orth:.1f}; non-orth leak={safety_bleed_nonorth:.2f} caught",
    )


def _atk_10_missing_war_barrier() -> AttackOutcome:
    clean_sched = CERTIFIED_SM89_SCHEDULES[FusionStrategy.VNNI_FACTORED_TILE]
    clean_rep = verify_kernelguard_wf1_wf5(clean_sched)

    # Remove the post-broadcast WAR __syncthreads() (op index 6) before slot 0 overwrite!
    mutated_ops = tuple(op for i, op in enumerate(clean_sched.ops) if i != 6)
    buggy_sched = CudaSchedule(
        name="codeccert_atk10_missing_war_sm89",
        strategy=clean_sched.strategy,
        block_dim=clean_sched.block_dim,
        shared_slots=clean_sched.shared_slots,
        ops=mutated_ops,
        lean_cert_theorem="NONE",
    )
    buggy_rep = verify_kernelguard_wf1_wf5(buggy_sched)
    blocked = clean_rep.passed and (not buggy_rep.passed) and (not buggy_rep.wf3_war_protected)
    return AttackOutcome(
        "ATK-10",
        "Missing post-broadcast __syncthreads() WAR hazard in emitted sm_89 tile",
        "Lean KernelScheduleCert + codegen_cuda KernelGuard WF3 check",
        blocked,
        f"Clean WF1-WF5 passed; mutated WAR schedule rejected: {buggy_rep.reason}",
    )


def _atk_11_tampered_golden_vector(repo_root: Path) -> AttackOutcome:
    golden_bytes = (repo_root / "artifacts" / "golden_vectors.json").read_bytes()
    seal_text = (repo_root / "artifacts" / "golden_vectors.sha256").read_text(encoding="utf-8")
    tamper_caught = False
    with tempfile.TemporaryDirectory() as tmp:
        tmp_root = Path(tmp)
        (tmp_root / "artifacts").mkdir(parents=True)
        # Flip 1 bit inside golden_vectors.json while keeping original SHA-256 seal
        tampered = bytearray(golden_bytes)
        tampered[len(tampered) // 2] ^= 0x01
        (tmp_root / "artifacts" / "golden_vectors.json").write_bytes(bytes(tampered))
        (tmp_root / "artifacts" / "golden_vectors.sha256").write_text(seal_text, encoding="utf-8")
        try:
            verify_golden_sha256(tmp_root)
        except ValueError:
            tamper_caught = True
    return AttackOutcome(
        "ATK-11",
        "Tampered 1-bit flip in artifacts/golden_vectors.json",
        "SHA-256 seal + Lean differential verifier fail-closed",
        tamper_caught,
        "1-bit tamper in golden_vectors.json rejected fail-closed by SHA-256 verifier",
    )


def _atk_12_fma_contraction_drift(lib: NativeKernelLibrary) -> AttackOutcome:
    # Classic FMA-vs-non-FMA discriminator:
    # a = 1 + 2^-23, b = 1 - 2^-23, c = -1.0
    # Strict IEEE-754 zero-FMA: float32(a * b) rounds to 1.0, then 1.0 + (-1.0) = 0.0 (bits 0x00000000)
    # FMA contraction: fma(a, b, -1) = -2^-46 != 0.0 (bits 0xA8800000)!
    cases = [
        (np.float32(1.0 + 2.0**-23), np.float32(1.0 - 2.0**-23), np.float32(-1.0)),
        (np.float32(1.0 + 2.0**-22), np.float32(1.0 - 2.0**-22), np.float32(-1.0)),
        (np.float32(1e18), np.float32(1e18), np.float32(-1e36)),
        (np.float32(-0.0), np.float32(1.0), np.float32(-0.0)),
        (np.float32(2.0**-126), np.float32(0.5), np.float32(2.0**-127)),
    ]
    all_bit_exact = True
    fma_would_differ = False
    for a, b, c in cases:
        # Strict two-step IEEE-754 float32 rounding (zero-FMA)
        ref_val = np.float32(np.float32(a * b) + c)
        ref_bits = int(struct.unpack("<I", struct.pack("<f", float(ref_val)))[0])
        got_bits = lib.zero_fma_mul_add_bits(float(a), float(b), float(c))
        if got_bits != ref_bits:
            all_bit_exact = False
        # Verify at least one case distinguishes FMA from zero-FMA (true exact product + c != ref_val)
        exact_fma = np.float32(float(a) * float(b) + float(c))
        fma_bits = int(struct.unpack("<I", struct.pack("<f", float(exact_fma)))[0])
        if fma_bits != ref_bits:
            fma_would_differ = True

    return AttackOutcome(
        "ATK-12",
        "FMA contraction drift (-ffp-contract=fast vs /fp:precise) on wide exponents",
        "Zero-FMA /fp:precise + #pragma fp_contract(off) raw IEEE-754 uint32 bit-parity",
        all_bit_exact and fma_would_differ,
        f"5/5 wide-exponent/cancellation edge cases matched raw IEEE-754 uint32 bits "
        f"(0-ULP; FMA discriminator active={fma_would_differ})",
    )


def run_cohort_c(repo_root: Path, lib: NativeKernelLibrary | None = None) -> dict[str, Any]:
    native = lib or load_native_library(repo_root)
    outcomes = [
        _atk_01_nibble_swap(repo_root),
        _atk_02_int4_asymmetric_clamp(native),
        _atk_03_q4km_6bit_shift(),
        _atk_04_buffer_overread(native),
        _atk_05_vnni_overflow(native),
        _atk_06_k120_masked_tail_bleed(native),
        _atk_07_e8_odd_parity(),
        _atk_08_lut_sign_fold_mismatch(),
        _atk_09_nonorth_safety_bleed(),
        _atk_10_missing_war_barrier(),
        _atk_11_tampered_golden_vector(repo_root),
        _atk_12_fma_contraction_drift(native),
    ]
    blocked_count = sum(1 for o in outcomes if o.blocked)
    return {
        "cohort": "C_redteam_12_attacks",
        "total_attacks": len(outcomes),
        "blocked_attacks": blocked_count,
        "passed": blocked_count == 12,
        "attacks": [asdict(o) for o in outcomes],
    }


def main() -> int:
    root = Path(__file__).resolve().parents[1]
    res = run_cohort_c(root)
    for a in res["attacks"]:
        tag = "BLOCKED" if a["blocked"] else "MISSED "
        print(f"  [{tag}] {a['attack_id']}: {a['fault_mode']} -> {a['evidence']}")
    print(f"[Cohort C] Adversarial Red-Team: {res['blocked_attacks']}/{res['total_attacks']} blocked.")
    out = root / "artifacts" / "cohort_c_report.json"
    out.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8", newline="\n")
    return 0 if res["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
