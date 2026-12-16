import IncumbentCodecs

/-!
Negative control 03 (MUST FAIL elaboration, `rc = 1`):
Asymmetric signed int4 clamp drift (clamping `-8` to `-7`, classic GGML edge bug)
breaks exact round-trip on the `-8` boundary value.
-/

open CodecCert.Incumbent

def buggyClampSigned (q : Int) : Int :=
  if q < -7 then -7 else if 7 < q then 7 else q

theorem neg_03_int4_bias_clamp_drift :
    ∀ (q : Int), -8 ≤ q → q ≤ 7 → q4SignedBias (q4EncodeSigned (buggyClampSigned q)) = q := by
  intro q hlo hhi
  unfold buggyClampSigned q4SignedBias q4EncodeSigned
  omega
