import GeometricCodecs

/-!
Negative control 05 (MUST FAIL elaboration, `rc = 1`):
Corrupting an `E8` integer coordinate vector to odd coordinate sum (`∑ z_i ≡ 1 mod 2`)
cannot satisfy `e8ParityValid` or round-trip through `e8UnpackCoords (e8PackWord ...)`.
-/

open CodecCert.Geometric

theorem neg_05_e8_odd_parity_rejected :
    e8ParityValid [1, 0, 0, 0, 0, 0, 0, 0] := by
  unfold e8ParityValid
  decide
