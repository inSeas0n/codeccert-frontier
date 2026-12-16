import IncumbentCodecs

/-!
Negative control 04 (MUST FAIL elaboration, `rc = 1`):
Claiming unguarded `u8 × i8` pairwise sums stay inside signed `int16` (`≤ 32767`)
is false (`255 * 127 + 255 * 127 = 64770 > 32767`, causing `_mm512_maddubs_epi16` saturation).
-/

theorem neg_04_vnni_i16_saturation_overflow :
    ∀ (u0 u1 : Nat) (i0 i1 : Int),
      u0 < 256 → u1 < 256 → -128 ≤ i0 → i0 ≤ 127 → -128 ≤ i1 → i1 ≤ 127 →
      (u0 : Int) * i0 + (u1 : Int) * i1 ≤ 32767 := by
  intro u0 u1 i0 i1 hu0 hu1 hi0l hi0h hi1l hi1h
  omega
