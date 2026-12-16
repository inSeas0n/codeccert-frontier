import CodecAlgebra

/-!
# IncumbentCodecs — Pure-Init Lean 4.37.0 Formalization of Q4_0, Q4_K_M, and Q8_0

Proves exact bit-level pack/unpack bijections, signed bias bounds,
exact GGML Q4_K_M 12-byte 6-bit super-block scale/min extraction with zero bit-shift bleed,
exact byte budgets (`18 B`, `144 B`, `34 B`), and VNNI `int32` / `int16` overflow bounds.
-/

namespace CodecCert.Incumbent

open CodecCert

/-! ## 1. Q4_0 (32 elements, 18 bytes: 2 B fp16 scale + 16 B nibbles) -/

def packNibble (lo hi : Nat) : Nat :=
  (lo % 16) + 16 * (hi % 16)

def unpackLo (byte : Nat) : Nat :=
  byte % 16

def unpackHi (byte : Nat) : Nat :=
  (byte / 16) % 16

def q4SignedBias (u : Nat) : Int :=
  (u : Int) - 8

def q4EncodeSigned (q : Int) : Nat :=
  (q + 8).toNat

theorem nibble_pack_range (lo hi : Nat) : packNibble lo hi < 256 := by
  unfold packNibble
  omega

theorem nibble_pack_unpack_lo (lo hi : Nat) (hlo : lo < 16) :
    unpackLo (packNibble lo hi) = lo := by
  unfold unpackLo packNibble
  omega

theorem nibble_pack_unpack_hi (lo hi : Nat) (hhi : hi < 16) :
    unpackHi (packNibble lo hi) = hi := by
  unfold unpackHi packNibble
  omega

theorem q4_signed_bounds (u : Nat) (hu : u < 16) :
    -8 ≤ q4SignedBias u ∧ q4SignedBias u ≤ 7 := by
  unfold q4SignedBias
  omega

theorem q4_signed_roundtrip (q : Int) (hlo : -8 ≤ q) (hhi : q ≤ 7) :
    q4SignedBias (q4EncodeSigned q) = q := by
  unfold q4SignedBias q4EncodeSigned
  omega

theorem q4_encode_range (q : Int) (hlo : -8 ≤ q) (hhi : q ≤ 7) :
    q4EncodeSigned q < 16 := by
  unfold q4EncodeSigned
  omega

def q4_0_spec : CodecSpec :=
  { id := .q4_0
    quantizer := { symmetric := true, hasMinOffset := false, usesCoset := false,
                   usesLut := false, hasSafetyFiber := false }
    intRepr := { bits := 4, minVal := -8, maxVal := 7, range_valid := by omega }
    packer := { blockElems := 32, packedBytes := 18, headerBytes := 2, payloadBytes := 16,
                block_pos := by omega, budget_exact := rfl }
    layout := { tileElems := 32, alignBytes := 2, tile_pos := by omega } }

theorem q4_0_budget_exact : ByteBudgetExact q4_0_spec.packer 18 := by
  exact ⟨rfl, rfl⟩

/-! ## 2. Q4_K_M (256 elements = 8 × 32, 144 bytes: 4 B super-scales + 12 B 6-bit scales/mins + 128 B nibbles) -/

/-- Pack 8 6-bit sub-block scales `sc[0..7]` and 8 6-bit sub-block mins `m[0..7]` into 12 bytes
    following exact GGML `block_q4_K.scales[12]` layout. -/
def packScalesK4 (sc m : Fin 8 → Nat) (idx : Fin 12) : Nat :=
  match idx.val with
  | 0 => (sc ⟨0, by omega⟩ % 64) + 64 * ((sc ⟨4, by omega⟩ / 16) % 4)
  | 1 => (sc ⟨1, by omega⟩ % 64) + 64 * ((sc ⟨5, by omega⟩ / 16) % 4)
  | 2 => (sc ⟨2, by omega⟩ % 64) + 64 * ((sc ⟨6, by omega⟩ / 16) % 4)
  | 3 => (sc ⟨3, by omega⟩ % 64) + 64 * ((sc ⟨7, by omega⟩ / 16) % 4)
  | 4 => (m ⟨0, by omega⟩ % 64) + 64 * ((m ⟨4, by omega⟩ / 16) % 4)
  | 5 => (m ⟨1, by omega⟩ % 64) + 64 * ((m ⟨5, by omega⟩ / 16) % 4)
  | 6 => (m ⟨2, by omega⟩ % 64) + 64 * ((m ⟨6, by omega⟩ / 16) % 4)
  | 7 => (m ⟨3, by omega⟩ % 64) + 64 * ((m ⟨7, by omega⟩ / 16) % 4)
  | 8 => (sc ⟨4, by omega⟩ % 16) + 16 * (m ⟨4, by omega⟩ % 16)
  | 9 => (sc ⟨5, by omega⟩ % 16) + 16 * (m ⟨5, by omega⟩ % 16)
  | 10 => (sc ⟨6, by omega⟩ % 16) + 16 * (m ⟨6, by omega⟩ % 16)
  | _ => (sc ⟨7, by omega⟩ % 16) + 16 * (m ⟨7, by omega⟩ % 16)

/-- Exact GGML `get_scale_min_k4(j, scales)` unpacking for sub-block `j : Fin 8`. -/
def getScaleMinK4 (j : Fin 8) (scales : Fin 12 → Nat) : Nat × Nat :=
  if h : j.val < 4 then
    (scales ⟨j.val, by omega⟩ % 64,
     scales ⟨j.val + 4, by omega⟩ % 64)
  else
    ((scales ⟨j.val + 4, by omega⟩ % 16) + 16 * ((scales ⟨j.val - 4, by omega⟩ / 64) % 4),
     ((scales ⟨j.val + 4, by omega⟩ / 16) % 16) + 16 * ((scales ⟨j.val, by omega⟩ / 64) % 4))

theorem packScalesK4_byte_range (sc m : Fin 8 → Nat) (idx : Fin 12) :
    packScalesK4 sc m idx < 256 := by
  rcases idx with ⟨k, hk⟩
  match k with
  | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 =>
      simp only [packScalesK4]
      omega

theorem getScaleMinK4_range (j : Fin 8) (scales : Fin 12 → Nat) :
    (getScaleMinK4 j scales).1 < 64 ∧ (getScaleMinK4 j scales).2 < 64 := by
  unfold getScaleMinK4
  split <;> omega

/-- Exact 6-bit scale/min round-trip across ALL 8 sub-blocks `0..3` and `4..7`,
    proving zero bit-shift bleed across the 12-byte packed representation. -/
theorem q4km_scale_min_roundtrip (sc m : Fin 8 → Nat)
    (hsc : ∀ i : Fin 8, sc i < 64) (hm : ∀ i : Fin 8, m i < 64)
    (j : Fin 8) :
    getScaleMinK4 j (packScalesK4 sc m) = (sc j, m j) := by
  rcases j with ⟨k, hk⟩
  have hsc_k := hsc ⟨k, hk⟩
  have hm_k := hm ⟨k, hk⟩
  unfold getScaleMinK4
  match k with
  | 0 =>
      simp only [Nat.zero_lt_succ, ↓reduceDIte, packScalesK4]
      exact Prod.ext (by omega) (by omega)
  | 1 =>
      simp only [show 1 < 4 by omega, ↓reduceDIte, packScalesK4]
      exact Prod.ext (by omega) (by omega)
  | 2 =>
      simp only [show 2 < 4 by omega, ↓reduceDIte, packScalesK4]
      exact Prod.ext (by omega) (by omega)
  | 3 =>
      simp only [show 3 < 4 by omega, ↓reduceDIte, packScalesK4]
      exact Prod.ext (by omega) (by omega)
  | 4 =>
      simp only [show ¬(4 < 4) by omega, ↓reduceDIte, packScalesK4]
      exact Prod.ext (by omega) (by omega)
  | 5 =>
      simp only [show ¬(5 < 4) by omega, ↓reduceDIte, packScalesK4]
      exact Prod.ext (by omega) (by omega)
  | 6 =>
      simp only [show ¬(6 < 4) by omega, ↓reduceDIte, packScalesK4]
      exact Prod.ext (by omega) (by omega)
  | 7 =>
      simp only [show ¬(7 < 4) by omega, ↓reduceDIte, packScalesK4]
      exact Prod.ext (by omega) (by omega)

/-- Algebraic factoring of a Q4_K_M affine sub-block inner product `⟨d*sc*q - dmin*m, a⟩`. -/
theorem q4km_subblock_dot_factor (d sc dmin m : Int) (qs a : List Int) (hlen : qs.length = a.length) :
    dotInt (qs.map (fun q => d * sc * q - dmin * m)) a =
    d * sc * dotInt qs a - dmin * m * sumInt a := by
  have hzip :
      qs.map (fun q => d * sc * q - dmin * m) =
      List.zipWith (· - ·) (qs.map (fun q => (d * sc) * q)) (List.replicate a.length (dmin * m)) := by
    induction qs generalizing a with
    | nil =>
        cases a with
        | nil => rfl
        | cons _ _ => cases hlen
    | cons q qs' ih =>
        cases a with
        | nil => cases hlen
        | cons a0 as' =>
            have hlen' : qs'.length = as'.length := by simpa using hlen
            simp [List.replicate_succ, ih as' hlen']
  rw [hzip]
  have hlen_l : (qs.map (fun q => (d * sc) * q)).length = (List.replicate a.length (dmin * m)).length := by
    simp [hlen]
  rw [dotInt_sub_left _ _ a hlen_l, dotInt_scale_left, dotInt_const_left]

def q4_k_m_spec : CodecSpec :=
  { id := .q4_k_m
    quantizer := { symmetric := false, hasMinOffset := true, usesCoset := false,
                   usesLut := false, hasSafetyFiber := false }
    intRepr := { bits := 4, minVal := 0, maxVal := 15, range_valid := by omega }
    packer := { blockElems := 256, packedBytes := 144, headerBytes := 16, payloadBytes := 128,
                block_pos := by omega, budget_exact := rfl }
    layout := { tileElems := 256, alignBytes := 16, tile_pos := by omega } }

theorem q4_k_m_budget_exact : ByteBudgetExact q4_k_m_spec.packer 144 := by
  exact ⟨rfl, rfl⟩

/-! ## 3. Q8_0 (32 elements, 34 bytes: 2 B fp16 scale + 32 B int8) & VNNI Overflow Bounds -/

def encodeInt8 (q : Int) : Nat :=
  if 0 ≤ q then q.toNat else (q + 256).toNat

def decodeInt8 (b : Nat) : Int :=
  let u := b % 256
  if u < 128 then (u : Int) else (u : Int) - 256

theorem encodeInt8_range (q : Int) (hlo : -128 ≤ q) (hhi : q ≤ 127) :
    encodeInt8 q < 256 := by
  unfold encodeInt8
  split <;> omega

theorem decodeInt8_range (b : Nat) :
    -128 ≤ decodeInt8 b ∧ decodeInt8 b ≤ 127 := by
  unfold decodeInt8
  dsimp only
  split <;> omega

theorem int8_roundtrip (q : Int) (hlo : -128 ≤ q) (hhi : q ≤ 127) :
    decodeInt8 (encodeInt8 q) = q := by
  unfold decodeInt8 encodeInt8
  dsimp only
  split
  · split <;> omega
  · split <;> omega

def q8_0_spec : CodecSpec :=
  { id := .q8_0
    quantizer := { symmetric := true, hasMinOffset := false, usesCoset := false,
                   usesLut := false, hasSafetyFiber := false }
    intRepr := { bits := 8, minVal := -128, maxVal := 127, range_valid := by omega }
    packer := { blockElems := 32, packedBytes := 34, headerBytes := 2, payloadBytes := 32,
                block_pos := by omega, budget_exact := rfl }
    layout := { tileElems := 32, alignBytes := 2, tile_pos := by omega } }

theorem q8_0_budget_exact : ByteBudgetExact q8_0_spec.packer 34 := by
  exact ⟨rfl, rfl⟩

/-- Bound `|dotInt xs ys| ≤ K * Bw * Ba` when every element satisfies `|x| ≤ Bw`, `|y| ≤ Ba`. -/
theorem dotInt_abs_bound (Bw Ba : Nat) :
    ∀ (xs ys : List Int),
      (∀ x ∈ xs, x.natAbs ≤ Bw) →
      (∀ y ∈ ys, y.natAbs ≤ Ba) →
      (dotInt xs ys).natAbs ≤ xs.length * (Bw * Ba)
  | [], _, _, _ => by simp [dotInt]
  | _ :: _, [], _, _ => by simp [dotInt]
  | x :: xs, y :: ys, hxs, hys => by
      simp only [dotInt, List.length_cons]
      have hx : x.natAbs ≤ Bw := hxs x (List.mem_cons_self ..)
      have hy : y.natAbs ≤ Ba := hys y (List.mem_cons_self ..)
      have hprod : (x * y).natAbs ≤ Bw * Ba := by
        rw [Int.natAbs_mul]
        exact Nat.mul_le_mul hx hy
      have hrest : (dotInt xs ys).natAbs ≤ xs.length * (Bw * Ba) :=
        dotInt_abs_bound Bw Ba xs ys
          (fun a ha => hxs a (List.mem_cons_of_mem _ ha))
          (fun b hb => hys b (List.mem_cons_of_mem _ hb))
      have htri : (x * y + dotInt xs ys).natAbs ≤ (x * y).natAbs + (dotInt xs ys).natAbs :=
        Int.natAbs_add_le _ _
      have hstep : (xs.length + 1) * (Bw * Ba) = xs.length * (Bw * Ba) + (Bw * Ba) := by
        rw [Nat.add_mul, Nat.one_mul]
      omega

/-- Exact VNNI `int32` accumulator non-overflow ceiling for `Q8_0 × Q8_0` at `K ≤ 65536`:
    `|dotInt w a| ≤ 2^30 < INT32_MAX (2147483647)`. -/
theorem vnni_i32_no_overflow_q8_q8 (w a : List Int)
    (hK : w.length ≤ 65536)
    (hw : ∀ x ∈ w, -128 ≤ x ∧ x ≤ 127)
    (ha : ∀ y ∈ a, -128 ≤ y ∧ y ≤ 127) :
    (dotInt w a).natAbs ≤ 1073741824 ∧ (dotInt w a).natAbs < 2147483647 := by
  have hw' : ∀ x ∈ w, x.natAbs ≤ 128 := by
    intro x hx; have := hw x hx; omega
  have ha' : ∀ y ∈ a, y.natAbs ≤ 128 := by
    intro y hy; have := ha y hy; omega
  have hb := dotInt_abs_bound 128 128 w a hw' ha'
  have hmul : w.length * (128 * 128) ≤ 65536 * (128 * 128) :=
    Nat.mul_le_mul_right (128 * 128) hK
  omega

/-- Exact VNNI `int32` accumulator non-overflow ceiling for `Q4_0 × Q8_0` at `K ≤ 65536`. -/
theorem vnni_i32_no_overflow_q4_q8 (w a : List Int)
    (hK : w.length ≤ 65536)
    (hw : ∀ x ∈ w, -8 ≤ x ∧ x ≤ 7)
    (ha : ∀ y ∈ a, -128 ≤ y ∧ y ≤ 127) :
    (dotInt w a).natAbs ≤ 67108864 ∧ (dotInt w a).natAbs < 2147483647 := by
  have hw' : ∀ x ∈ w, x.natAbs ≤ 8 := by
    intro x hx; have := hw x hx; omega
  have ha' : ∀ y ∈ a, y.natAbs ≤ 128 := by
    intro y hy; have := ha y hy; omega
  have hb := dotInt_abs_bound 8 128 w a hw' ha'
  have hmul : w.length * (8 * 128) ≤ 65536 * (8 * 128) :=
    Nat.mul_le_mul_right (8 * 128) hK
  omega

/-- Pairwise `_mm512_maddubs_epi16` safety for unsigned 4-bit nibbles `u0, u1 ∈ [0, 15]`
    times signed `int8` `i0, i1 ∈ [-128, 127]`: always strictly inside `int16 [-32768, 32767]`. -/
theorem vnni_maddubs_i16_safe_u4_i8 (u0 u1 : Nat) (i0 i1 : Int)
    (hu0 : u0 < 16) (hu1 : u1 < 16)
    (hi0 : -128 ≤ i0 ∧ i0 ≤ 127) (hi1 : -128 ≤ i1 ∧ i1 ≤ 127) :
    -32768 ≤ (u0 : Int) * i0 + (u1 : Int) * i1 ∧
    (u0 : Int) * i0 + (u1 : Int) * i1 ≤ 32767 := by
  have h0_lo : -1920 ≤ (u0 : Int) * i0 := by
    have : (u0 : Int) ≤ 15 := by omega
    have : (0 : Int) ≤ (u0 : Int) := by omega
    have h1 := Int.mul_le_mul_of_nonneg_left hi0.1 this
    omega
  have h0_hi : (u0 : Int) * i0 ≤ 1905 := by
    have : (0 : Int) ≤ (u0 : Int) := by omega
    have h1 := Int.mul_le_mul_of_nonneg_left hi0.2 this
    omega
  have h1_lo : -1920 ≤ (u1 : Int) * i1 := by
    have : (0 : Int) ≤ (u1 : Int) := by omega
    have h1 := Int.mul_le_mul_of_nonneg_left hi1.1 this
    omega
  have h1_hi : (u1 : Int) * i1 ≤ 1905 := by
    have : (0 : Int) ≤ (u1 : Int) := by omega
    have h1 := Int.mul_le_mul_of_nonneg_left hi1.2 this
    omega
  omega

/-- Explicit witness that unguarded full-range `u8 × i8` pairwise sum overflows `int16`:
    `255 * 127 + 255 * 127 = 64770 > 32767` (why `_mm512_dpbusd_epi32` is required for `Q8_0`). -/
theorem vnni_maddubs_i16_u8_overflow_witness :
    (255 : Int) * 127 + (255 : Int) * 127 > 32767 := by
  omega

end CodecCert.Incumbent
