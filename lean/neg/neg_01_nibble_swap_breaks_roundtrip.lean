import IncumbentCodecs

/-!
Negative control 01 (MUST FAIL elaboration, `rc = 1`):
Swapping low and high 4-bit nibbles in `Q4_0` breaks round-trip decoding.
-/

open CodecCert.Incumbent

def buggyUnpackLo (byte : Nat) : Nat := unpackHi byte

theorem neg_01_nibble_swap_breaks_roundtrip :
    ∀ (lo hi : Nat), lo < 16 → hi < 16 → buggyUnpackLo (packNibble lo hi) = lo := by
  intro lo hi hlo hhi
  unfold buggyUnpackLo unpackHi packNibble
  omega
