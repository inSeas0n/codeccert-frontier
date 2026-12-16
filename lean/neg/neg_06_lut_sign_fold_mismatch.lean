import GeometricCodecs

/-!
Negative control 06 (MUST FAIL elaboration, `rc = 1`):
Breaking the dual-bent `K(4)` sign-fold involution (`14 - idx` instead of `15 - idx`)
violates `LUT[15 - idx] = -LUT[idx]`.
-/

open CodecCert.Geometric

theorem neg_06_lut_sign_fold_mismatch :
    ∀ (a0 a1 : Int), k4LutEntry a0 a1 (14 - 3) = -k4LutEntry a0 a1 3 := by
  intro a0 a1
  unfold k4LutEntry k4Level
  omega
