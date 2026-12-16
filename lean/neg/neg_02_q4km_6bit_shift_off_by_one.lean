import IncumbentCodecs

/-!
Negative control 02 (MUST FAIL elaboration, `rc = 1`):
Off-by-one shift (`scales[j-4] / 32` instead of `/ 64`) in `Q4_K_M` 6-bit super-block
scale extraction for `j >= 4` corrupts recovered scales.
-/

open CodecCert.Incumbent

def buggyGetScaleK4 (j : Fin 8) (scales : Fin 12 → Nat) : Nat :=
  if h : j.val < 4 then
    scales ⟨j.val, by omega⟩ % 64
  else
    (scales ⟨j.val + 4, by omega⟩ % 16) + 16 * ((scales ⟨j.val - 4, by omega⟩ / 32) % 4)

theorem neg_02_q4km_6bit_shift_off_by_one :
    ∀ (sc m : Fin 8 → Nat), (∀ i, sc i < 64) → (∀ i, m i < 64) →
      buggyGetScaleK4 ⟨4, by omega⟩ (packScalesK4 sc m) = sc ⟨4, by omega⟩ := by
  intro sc m hsc hm
  unfold buggyGetScaleK4 packScalesK4
  omega
