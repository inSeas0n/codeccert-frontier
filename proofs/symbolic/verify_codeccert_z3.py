"""Independent Z3 symbolic cross-check suite (QF_BV + QF_NRA) for CodecCert v1.0.0.

Every theorem group verifies:
  1. SAT anti-vacuity (preconditions are jointly satisfiable).
  2. UNSAT negation (negated safety/bijection/fusion claim is unsatisfiable; unknown fails closed).
  3. Optional mutant SAT witness confirming the check catches injected faults.

Strictly CPU-only (0 B GPU).
"""

from __future__ import annotations

import json
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import z3


@dataclass(frozen=True)
class Z3CheckResult:
    name: str
    logic: str
    anti_vacuity: str
    negation_proof: str
    mutant_caught: bool | None
    passed: bool


def _require_sat(solver: z3.Solver, label: str) -> str:
    res = solver.check()
    if res != z3.sat:
        raise AssertionError(f"{label}: expected SAT (anti-vacuity/mutant), got {res}")
    return str(res)


def _require_unsat(solver: z3.Solver, label: str) -> str:
    res = solver.check()
    if res != z3.unsat:
        model = solver.model() if res == z3.sat else None
        raise AssertionError(f"{label}: expected UNSAT, got {res} (model={model})")
    return str(res)


def check_q4_0_nibble_bijection() -> Z3CheckResult:
    lo = z3.BitVec("lo", 8)
    hi = z3.BitVec("hi", 8)
    pre = z3.And(z3.ULT(lo, 16), z3.ULT(hi, 16))

    packed = (lo & z3.BitVecVal(0x0F, 8)) | ((hi & z3.BitVecVal(0x0F, 8)) << 4)
    dec_lo = packed & z3.BitVecVal(0x0F, 8)
    dec_hi = z3.LShR(packed, 4) & z3.BitVecVal(0x0F, 8)

    # Signed bias q - 8 in [-8, 7] via 16-bit signed arithmetic
    q_lo = z3.ZeroExt(8, dec_lo) - z3.BitVecVal(8, 16)
    q_hi = z3.ZeroExt(8, dec_hi) - z3.BitVecVal(8, 16)

    s_sat = z3.SolverFor("QF_BV")
    s_sat.add(pre)
    av = _require_sat(s_sat, "q4_0_nibble_bijection:anti_vacuity")

    prop = z3.And(
        dec_lo == lo,
        dec_hi == hi,
        q_lo >= z3.BitVecVal(-8, 16),
        q_lo <= z3.BitVecVal(7, 16),
        q_hi >= z3.BitVecVal(-8, 16),
        q_hi <= z3.BitVecVal(7, 16),
    )
    s_unsat = z3.SolverFor("QF_BV")
    s_unsat.add(pre, z3.Not(prop))
    neg = _require_unsat(s_unsat, "q4_0_nibble_bijection:negation")

    # Mutant: nibble swap (unpackLo returns dec_hi) must be caught (SAT counterexample)
    s_mut = z3.SolverFor("QF_BV")
    s_mut.add(pre, dec_hi != lo)
    _require_sat(s_mut, "q4_0_nibble_bijection:mutant")

    return Z3CheckResult("q4_0_nibble_bijection", "QF_BV", av, neg, True, True)


def check_q4_k_m_6bit_superblock_unpack() -> Z3CheckResult:
    sc = [z3.BitVec(f"sc_{j}", 8) for j in range(8)]
    mn = [z3.BitVec(f"m_{j}", 8) for j in range(8)]
    pre = z3.And([z3.And(z3.ULT(sc[j], 64), z3.ULT(mn[j], 64)) for j in range(8)])

    # Exact GGML 12-byte packing
    scales = [z3.BitVecVal(0, 8)] * 12
    for j in range(4):
        scales[j] = (sc[j] & 63) | ((z3.LShR(sc[j + 4], 4) & 3) << 6)
        scales[j + 4] = (mn[j] & 63) | ((z3.LShR(mn[j + 4], 4) & 3) << 6)
        scales[j + 8] = (sc[j + 4] & 0x0F) | ((mn[j + 4] & 0x0F) << 4)

    # Exact GGML get_scale_min_k4 unpacking for all 8 sub-blocks
    rec_sc = []
    rec_mn = []
    for j in range(8):
        if j < 4:
            rec_sc.append(scales[j] & 63)
            rec_mn.append(scales[j + 4] & 63)
        else:
            rec_sc.append((scales[j + 4] & 0x0F) | (z3.LShR(scales[j - 4], 6) << 4))
            rec_mn.append(z3.LShR(scales[j + 4], 4) | (z3.LShR(scales[j], 6) << 4))

    s_sat = z3.SolverFor("QF_BV")
    s_sat.add(pre)
    av = _require_sat(s_sat, "q4_k_m_6bit:anti_vacuity")

    prop = z3.And(
        [
            z3.And(
                rec_sc[j] == sc[j],
                rec_mn[j] == mn[j],
                z3.ULT(rec_sc[j], 64),
                z3.ULT(rec_mn[j], 64),
            )
            for j in range(8)
        ]
    )
    s_unsat = z3.SolverFor("QF_BV")
    s_unsat.add(pre, z3.Not(prop))
    neg = _require_unsat(s_unsat, "q4_k_m_6bit:negation")

    # Mutant: off-by-one shift >> 5 instead of >> 6 for j = 4
    buggy_sc4 = (scales[8] & 0x0F) | ((z3.LShR(scales[0], 5) & 3) << 4)
    s_mut = z3.SolverFor("QF_BV")
    s_mut.add(pre, buggy_sc4 != sc[4])
    _require_sat(s_mut, "q4_k_m_6bit:mutant")

    return Z3CheckResult("q4_k_m_6bit_superblock_unpack", "QF_BV", av, neg, True, True)


def check_q8_0_int8_twos_complement() -> Z3CheckResult:
    q = z3.BitVec("q", 16)
    pre = z3.And(q >= z3.BitVecVal(-128, 16), q <= z3.BitVecVal(127, 16))
    byte = z3.Extract(7, 0, q)
    dec = z3.SignExt(8, byte)

    s_sat = z3.SolverFor("QF_BV")
    s_sat.add(pre)
    av = _require_sat(s_sat, "q8_0_int8:anti_vacuity")

    s_unsat = z3.SolverFor("QF_BV")
    s_unsat.add(pre, dec != q)
    neg = _require_unsat(s_unsat, "q8_0_int8:negation")

    return Z3CheckResult("q8_0_int8_twos_complement", "QF_BV", av, neg, None, True)


def check_vnni_overflow_bounds() -> Z3CheckResult:
    # Part 1: Pairwise maddubs_epi16 safety for u4 * i8 vs overflow witness for u8 * i8
    u0 = z3.BitVec("u0", 32)
    u1 = z3.BitVec("u1", 32)
    i0 = z3.BitVec("i0", 32)
    i1 = z3.BitVec("i1", 32)
    pre_u4 = z3.And(
        u0 >= 0,
        u0 <= 15,
        u1 >= 0,
        u1 <= 15,
        i0 >= -128,
        i0 <= 127,
        i1 >= -128,
        i1 <= 127,
    )
    pair_sum = u0 * i0 + u1 * i1

    # Part 2: int32 dot accumulator non-overflow for K <= 65536 and Q8_0 x Q8_0
    k_width = z3.BitVec("K", 64)
    max_elem_prod = z3.BitVecVal(128 * 128, 64)
    pre_k = z3.And(k_width >= 1, k_width <= 65536)
    max_acc = k_width * max_elem_prod

    s_sat = z3.SolverFor("QF_BV")
    s_sat.add(pre_u4, pre_k)
    av = _require_sat(s_sat, "vnni_overflow:anti_vacuity")

    prop = z3.And(
        pair_sum >= z3.BitVecVal(-32768, 32),
        pair_sum <= z3.BitVecVal(32767, 32),
        max_acc < z3.BitVecVal(2147483647, 64),
    )
    s_unsat = z3.SolverFor("QF_BV")
    s_unsat.add(pre_u4, pre_k, z3.Not(prop))
    neg = _require_unsat(s_unsat, "vnni_overflow:negation")

    # Mutant: full unsigned byte u8 * i8 DOES overflow signed int16 (> 32767)
    pre_u8 = z3.And(
        u0 >= 0,
        u0 <= 255,
        u1 >= 0,
        u1 <= 255,
        i0 >= -128,
        i0 <= 127,
        i1 >= -128,
        i1 <= 127,
    )
    s_mut = z3.SolverFor("QF_BV")
    s_mut.add(pre_u8, pair_sum > z3.BitVecVal(32767, 32))
    _require_sat(s_mut, "vnni_overflow:mutant_i16_sat")

    return Z3CheckResult("vnni_overflow_bounds", "QF_BV", av, neg, True, True)


def check_ez_lattice_e8_32bit_bijection() -> Z3CheckResult:
    # 8 biased coordinates u0..u7 in [0, 15] with even sum + coset bit h in {0, 1}
    us = [z3.BitVec(f"u_{i}", 32) for i in range(8)]
    h = z3.BitVec("h", 32)
    sum_u = us[0] + us[1] + us[2] + us[3] + us[4] + us[5] + us[6] + us[7]
    pre = z3.And(
        *[z3.ULT(u, 16) for u in us],
        z3.ULT(h, 2),
        (sum_u & z3.BitVecVal(1, 32)) == 0,
    )

    word = (
        us[0]
        | (us[1] << 4)
        | (us[2] << 8)
        | (us[3] << 12)
        | (us[4] << 16)
        | (us[5] << 20)
        | (us[6] << 24)
        | (z3.LShR(us[7], 1) << 28)
        | (h << 31)
    )

    rec = [(z3.LShR(word, 4 * i) & z3.BitVecVal(0xF, 32)) for i in range(7)]
    u7_hi = z3.LShR(word, 28) & z3.BitVecVal(0x7, 32)
    parity = (rec[0] + rec[1] + rec[2] + rec[3] + rec[4] + rec[5] + rec[6]) & z3.BitVecVal(1, 32)
    rec_u7 = (u7_hi << 1) | parity
    rec_h = z3.LShR(word, 31) & z3.BitVecVal(1, 32)

    s_sat = z3.SolverFor("QF_BV")
    s_sat.add(pre)
    av = _require_sat(s_sat, "e8_bijection:anti_vacuity")

    prop = z3.And(
        *[rec[i] == us[i] for i in range(7)],
        rec_u7 == us[7],
        rec_h == h,
    )
    s_unsat = z3.SolverFor("QF_BV")
    s_unsat.add(pre, z3.Not(prop))
    neg = _require_unsat(s_unsat, "e8_bijection:negation")

    # Arbitrary 32-bit word always decodes to even coordinate sum (no odd parity possible)
    w_any = z3.BitVec("w_any", 32)
    r_any = [(z3.LShR(w_any, 4 * i) & z3.BitVecVal(0xF, 32)) for i in range(7)]
    p_any = (r_any[0] + r_any[1] + r_any[2] + r_any[3] + r_any[4] + r_any[5] + r_any[6]) & z3.BitVecVal(1, 32)
    u7_any = ((z3.LShR(w_any, 28) & z3.BitVecVal(0x7, 32)) << 1) | p_any
    s_parity = z3.SolverFor("QF_BV")
    tot_any = r_any[0] + r_any[1] + r_any[2] + r_any[3] + r_any[4] + r_any[5] + r_any[6] + u7_any
    s_parity.add((tot_any & z3.BitVecVal(1, 32)) != 0)
    _require_unsat(s_parity, "e8_bijection:any_word_even_parity")

    return Z3CheckResult("ez_lattice_e8_32bit_bijection", "QF_BV", av, neg, True, True)


def check_ez_lattice_e8_metric_folding_nra() -> Z3CheckResult:
    dw, da, h = z3.Reals("dw da h")
    zs = [z3.Real(f"z_{i}") for i in range(8)]
    acts = [z3.Real(f"a_{i}") for i in range(8)]

    pre = z3.And(dw > 0, da > 0, z3.Or(h == 0, h == 1))
    unfused = sum((dw * (zs[i] + h / 2)) * (da * acts[i]) for i in range(8))
    folded = (dw * da / 2) * (2 * sum(zs[i] * acts[i] for i in range(8)) + h * sum(acts))

    s_sat = z3.SolverFor("QF_NRA")
    s_sat.add(pre)
    av = _require_sat(s_sat, "e8_metric_folding:anti_vacuity")

    s_unsat = z3.SolverFor("QF_NRA")
    s_unsat.add(pre, unfused != folded)
    neg = _require_unsat(s_unsat, "e8_metric_folding:negation")

    return Z3CheckResult("ez_lattice_e8_metric_folding_nra", "QF_NRA", av, neg, None, True)


def check_spherelut_k4_sign_fold_and_dot() -> Z3CheckResult:
    idx = z3.BitVec("idx", 8)
    a0 = z3.BitVec("a0", 32)
    a1 = z3.BitVec("a1", 32)
    pre = z3.And(
        z3.ULT(idx, 16),
        a0 >= -1000,
        a0 <= 1000,
        a1 >= -1000,
        a1 <= 1000,
    )

    def lut_val(i_bv: Any) -> Any:
        b0 = z3.ZeroExt(24, i_bv & z3.BitVecVal(3, 8))
        b1 = z3.ZeroExt(24, z3.LShR(i_bv, 2) & z3.BitVecVal(3, 8))
        w0 = z3.BitVecVal(2, 32) * b0 - z3.BitVecVal(3, 32)
        w1 = z3.BitVecVal(2, 32) * b1 - z3.BitVecVal(3, 32)
        return w0 * a0 + w1 * a1

    s_sat = z3.SolverFor("QF_BV")
    s_sat.add(pre)
    av = _require_sat(s_sat, "k4_sign_fold:anti_vacuity")

    folded_sym = lut_val(z3.BitVecVal(15, 8) - idx) == -lut_val(idx)
    s_unsat = z3.SolverFor("QF_BV")
    s_unsat.add(pre, z3.Not(folded_sym))
    neg = _require_unsat(s_unsat, "k4_sign_fold:negation")

    # Mutant: broken sign-fold index (14 - idx) violates antisymmetry
    s_mut = z3.SolverFor("QF_BV")
    s_mut.add(pre, idx == 3, lut_val(z3.BitVecVal(14, 8) - idx) != -lut_val(idx))
    _require_sat(s_mut, "k4_sign_fold:mutant")

    return Z3CheckResult("spherelut_k4_sign_fold_and_dot", "QF_BV", av, neg, True, True)


def check_fiber_safekv_zero_bleed_nra() -> Z3CheckResult:
    # 8-dim model: safety subspace = coords 0..1, bulk subspace = coords 2..7
    # Plus verify arbitrary orthonormal rotation basis (u_s perp u_b)
    us0, us1, ub0, ub1 = z3.Reals("us0 us1 ub0 ub1")
    xs, eb = z3.Reals("xs eb")

    # Orthogonality precondition u_s · u_b = 0, unit norms
    pre = z3.And(
        us0 * ub0 + us1 * ub1 == 0,
        us0 * us0 + us1 * us1 == 1,
        ub0 * ub0 + ub1 * ub1 == 1,
    )
    # Vector x = xs * u_s, bulk error e = eb * u_b
    # Safety projection of (x + e) along u_s: ⟨x + e, u_s⟩
    proj_before = (xs * us0) * us0 + (xs * us1) * us1
    proj_after = (xs * us0 + eb * ub0) * us0 + (xs * us1 + eb * ub1) * us1
    cross_bleed = (xs * us0) * (eb * ub0) + (xs * us1) * (eb * ub1)

    s_sat = z3.SolverFor("QF_NRA")
    s_sat.add(pre, xs != 0, eb != 0)
    av = _require_sat(s_sat, "fiber_zero_bleed:anti_vacuity")

    s_unsat = z3.SolverFor("QF_NRA")
    s_unsat.add(pre, z3.Or(proj_after != proj_before, cross_bleed != 0))
    neg = _require_unsat(s_unsat, "fiber_zero_bleed:negation")

    # Mutant: non-orthogonal basis (u_s · u_b = 1/2) produces non-zero bleed
    s_mut = z3.SolverFor("QF_NRA")
    s_mut.add(
        us0 * ub0 + us1 * ub1 == z3.Q(1, 2),
        us0 * us0 + us1 * us1 == 1,
        ub0 * ub0 + ub1 * ub1 == 1,
        xs == 2,
        eb == 3,
        proj_after != proj_before,
    )
    _require_sat(s_mut, "fiber_zero_bleed:mutant_nonorth")

    return Z3CheckResult("fiber_safekv_zero_bleed_nra", "QF_NRA", av, neg, True, True)


def check_q4_k_m_affine_fusion_nra() -> Z3CheckResult:
    d, sc, dmin, m, da = z3.Reals("d sc dmin m da")
    qs = [z3.Real(f"q_{i}") for i in range(4)]
    acts = [z3.Real(f"a_{i}") for i in range(4)]

    pre = z3.And(d >= 0, dmin >= 0, sc >= 0, m >= 0)
    unfused = sum((d * sc * qs[i] - dmin * m) * (da * acts[i]) for i in range(4))
    fused = (d * sc * da) * sum(qs[i] * acts[i] for i in range(4)) - (dmin * m * da) * sum(acts)

    s_sat = z3.SolverFor("QF_NRA")
    s_sat.add(pre, d > 0, da > 0)
    av = _require_sat(s_sat, "q4km_affine_fusion:anti_vacuity")

    s_unsat = z3.SolverFor("QF_NRA")
    s_unsat.add(pre, unfused != fused)
    neg = _require_unsat(s_unsat, "q4km_affine_fusion:negation")

    return Z3CheckResult("q4_k_m_affine_fusion_nra", "QF_NRA", av, neg, None, True)


def check_outward_envelope_triangle_nra() -> Z3CheckResult:
    y_fused, y_exact, y_ref, e1, e2 = z3.Reals("y_fused y_exact y_ref e1 e2")
    pre = z3.And(
        e1 >= 0,
        e2 >= 0,
        y_fused - y_exact <= e1,
        y_exact - y_fused <= e1,
        y_exact - y_ref <= e2,
        y_ref - y_exact <= e2,
    )
    prop = z3.And(y_fused - y_ref <= e1 + e2, y_ref - y_fused <= e1 + e2)

    s_sat = z3.SolverFor("QF_NRA")
    s_sat.add(pre, e1 > 0, e2 > 0)
    av = _require_sat(s_sat, "outward_envelope:anti_vacuity")

    s_unsat = z3.SolverFor("QF_NRA")
    s_unsat.add(pre, z3.Not(prop))
    neg = _require_unsat(s_unsat, "outward_envelope:negation")

    return Z3CheckResult("outward_envelope_triangle_nra", "QF_NRA", av, neg, None, True)


def run_all_z3_checks() -> list[Z3CheckResult]:
    checks = [
        check_q4_0_nibble_bijection,
        check_q4_k_m_6bit_superblock_unpack,
        check_q8_0_int8_twos_complement,
        check_vnni_overflow_bounds,
        check_ez_lattice_e8_32bit_bijection,
        check_ez_lattice_e8_metric_folding_nra,
        check_spherelut_k4_sign_fold_and_dot,
        check_fiber_safekv_zero_bleed_nra,
        check_q4_k_m_affine_fusion_nra,
        check_outward_envelope_triangle_nra,
    ]
    return [fn() for fn in checks]


def main() -> int:
    results = run_all_z3_checks()
    payload = {
        "z3_version": z3.get_version_string(),
        "total_checks": len(results),
        "passed_checks": sum(1 for r in results if r.passed),
        "checks": [asdict(r) for r in results],
    }
    out_path = Path(__file__).resolve().parents[2] / "artifacts" / "z3_proof_receipt.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8", newline="\n")
    for r in results:
        mut_str = "n/a" if r.mutant_caught is None else ("caught" if r.mutant_caught else "MISSED")
        print(
            f"[PASS] {r.name:36s} ({r.logic:6s}) | anti-vac={r.anti_vacuity} "
            f"| neg={r.negation_proof} | mutant={mut_str}"
        )
    print(f"Z3 verification complete: {payload['passed_checks']}/{payload['total_checks']} passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
