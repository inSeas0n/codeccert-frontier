import GeometricCodecs

/-!
Negative control 07 (MUST FAIL elaboration, `rc = 1`):
A non-orthogonal bulk perturbation leaking into coordinate 0 (inside the safety fiber `ds = 2`)
produces strictly non-zero bleed, falsifying zero-bleed orthogonality.
-/

open CodecCert
open CodecCert.Geometric

theorem neg_07_nonorth_safety_fiber_leak :
    dotInt (projSafety 2 [3, -4, 0, 0]) [2, 0, 5, -5] = 0 := by
  decide
