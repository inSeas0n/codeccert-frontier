import CodecAlgebra

/-!
# GeometricCodecs — Pure-Init Lean 4.37.0 Formalization of Constellation Geometric/Lattice Codecs

Formalizes:
1. `EZ_LATTICE_E8` (`E8` / `D4` even-coordinate-sum parity, half-integer coset bit, 4 B / 8-dim exact packing,
   and `MetricValueFolding` exact inner-product equivalence).
2. `SPHERELUT_K4` (Dual-bent `K(4)` 2-bit sign-folded 16-entry symmetric LUT, 1 B / 4-dim packing,
   and dequantization-free LUT dot-product identity).
3. `FIBER_SAFEKV_CONE` (Exact `8 B / 32-dim = 2.000 bpd` byte budget, orthogonal safety-subspace
   zero-bleed theorem `⟨P_S x, P_B e⟩ = 0`, and fiber-split inner-product equivalence).
-/

namespace CodecCert.Geometric

open CodecCert

/-! ## 1. EZ_LATTICE_E8 (B = 8 tiled 32, 4 B / 8-dim exact payload = 4.0 bpd) -/

/-- E8 integer-coordinate parity invariant: `∑ z_i ≡ 0 (mod 2)`. -/
def e8ParityValid (zs : List Int) : Prop :=
  sumInt zs % 2 = 0

/-- Helper: pack a list of 4-bit nibbles (LSB-first) ahead of `rem`. -/
def packNibblesRec : List Nat → Nat → Nat
  | [], rem => rem
  | u :: us, rem => (u % 16) + 16 * packNibblesRec us rem

/-- Helper: extract `n` sequential 4-bit nibbles (LSB-first) and return `(nibbles, remaining_word)`. -/
def unpackNibblesRec : Nat → Nat → List Nat × Nat
  | 0, w => ([], w)
  | n + 1, w =>
      let (rest, rem) := unpackNibblesRec n (w / 16)
      (w % 16 :: rest, rem)

private theorem pack16_mod (u r : Nat) (hu : u < 16) : (u + 16 * r) % 16 = u := by omega
private theorem pack16_div (u r : Nat) (hu : u < 16) : (u + 16 * r) / 16 = r := by omega
private theorem pack8_mod (u r : Nat) (hu : u < 8) : (u + 8 * r) % 8 = u := by omega
private theorem pack8_div (u r : Nat) (hu : u < 8) : (u + 8 * r) / 8 = r := by omega

theorem unpackNibblesRec_packNibblesRec :
    ∀ (us : List Nat) (rem : Nat), (∀ u ∈ us, u < 16) →
      unpackNibblesRec us.length (packNibblesRec us rem) = (us, rem)
  | [], _, _ => rfl
  | u :: us, rem, hu => by
      have hu0 : u < 16 := hu u (List.mem_cons_self ..)
      have hrest : ∀ x ∈ us, x < 16 := fun x hx => hu x (List.mem_cons_of_mem _ hx)
      simp only [List.length_cons, packNibblesRec, unpackNibblesRec, Nat.mod_eq_of_lt hu0,
                 pack16_mod u _ hu0, pack16_div u _ hu0,
                 unpackNibblesRec_packNibblesRec us rem hrest]

/-- Pack 8 E8 integer coordinates `z0..z7 ∈ [-8, 7]` (with `∑ z_i ≡ 0 (mod 2)`) and
    coset bit `h ∈ {0, 1}` into a single 32-bit word (`4 B` exact):
    - bits `[0..27]`: 7×4-bit biased coordinates `u0..u6 = z_i + 8 ∈ [0, 15]`
    - bits `[28..30]`: 3 high bits `(z7 + 8) / 2 ∈ [0, 7]` (low bit determined by even parity!)
    - bit `[31]`: half-integer coset bit `h ∈ {0, 1}`. -/
def e8PackWord (z0 z1 z2 z3 z4 z5 z6 z7 : Int) (h : Nat) : Nat :=
  packNibblesRec
    [(z0 + 8).toNat % 16, (z1 + 8).toNat % 16, (z2 + 8).toNat % 16,
     (z3 + 8).toNat % 16, (z4 + 8).toNat % 16, (z5 + 8).toNat % 16,
     (z6 + 8).toNat % 16]
    (((z7 + 8).toNat / 2) % 8 + 8 * (h % 2))

/-- Unpack 8 E8 integer coordinates `z0..z7 ∈ [-8, 7]` from a 32-bit word,
    reconstructing the parity bit of `u7` so `∑ z_i ≡ 0 (mod 2)` holds by construction. -/
def e8UnpackCoords (word : Nat) : List Int :=
  match unpackNibblesRec 7 word with
  | ([u0, u1, u2, u3, u4, u5, u6], rem) =>
      let u7hi := rem % 8
      let p := (u0 + u1 + u2 + u3 + u4 + u5 + u6) % 2
      let u7 := 2 * u7hi + p
      [(u0 : Int) - 8, (u1 : Int) - 8, (u2 : Int) - 8, (u3 : Int) - 8,
       (u4 : Int) - 8, (u5 : Int) - 8, (u6 : Int) - 8, (u7 : Int) - 8]
  | _ => [0, 0, 0, 0, 0, 0, 0, 0]

/-- Unpack the half-integer coset bit `h ∈ {0, 1}` from bit 31 of the 32-bit word. -/
def e8UnpackCoset (word : Nat) : Nat :=
  let (_, rem) := unpackNibblesRec 7 word
  (rem / 8) % 2

theorem packNibblesRec_bound :
    ∀ (us : List Nat) (rem B : Nat), rem < B → packNibblesRec us rem < 16 ^ us.length * B
  | [], rem, B, hrem => by simpa [packNibblesRec] using hrem
  | u :: us, rem, B, hrem => by
      have ih := packNibblesRec_bound us rem B hrem
      simp only [packNibblesRec, List.length_cons, Nat.pow_succ]
      have hu : u % 16 < 16 := Nat.mod_lt u (by omega)
      have hcomm : 16 ^ us.length * 16 * B = 16 * (16 ^ us.length * B) := by ac_rfl
      omega

theorem e8PackWord_lt_u32 (z0 z1 z2 z3 z4 z5 z6 z7 : Int) (h : Nat) :
    e8PackWord z0 z1 z2 z3 z4 z5 z6 z7 h < 2 ^ 32 := by
  unfold e8PackWord
  have hrem : ((z7 + 8).toNat / 2) % 8 + 8 * (h % 2) < 16 := by omega
  have hb := packNibblesRec_bound
    [(z0 + 8).toNat % 16, (z1 + 8).toNat % 16, (z2 + 8).toNat % 16,
     (z3 + 8).toNat % 16, (z4 + 8).toNat % 16, (z5 + 8).toNat % 16,
     (z6 + 8).toNat % 16]
    (((z7 + 8).toNat / 2) % 8 + 8 * (h % 2)) 16 hrem
  have hlen : ([(z0 + 8).toNat % 16, (z1 + 8).toNat % 16, (z2 + 8).toNat % 16,
                (z3 + 8).toNat % 16, (z4 + 8).toNat % 16, (z5 + 8).toNat % 16,
                (z6 + 8).toNat % 16] : List Nat).length = 7 := rfl
  rw [hlen] at hb
  have hpow : 16 ^ 7 * 16 = 2 ^ 32 := by decide
  rw [← hpow]
  exact hb

/-- Every 32-bit E8 codeword decodes to an even-coordinate-sum lattice vector (`∑ z_i ≡ 0 mod 2`). -/
theorem e8_unpack_always_even_parity (word : Nat) :
    e8ParityValid (e8UnpackCoords word) := by
  unfold e8ParityValid e8UnpackCoords
  cases h : unpackNibblesRec 7 word with
  | mk ns rem =>
      match ns with
      | [u0, u1, u2, u3, u4, u5, u6] =>
          simp only [sumInt]
          omega
      | [] | [_] | [_, _] | [_, _, _] | [_, _, _, _] | [_, _, _, _, _] | [_, _, _, _, _, _]
      | _ :: _ :: _ :: _ :: _ :: _ :: _ :: _ :: _ =>
          simp only [sumInt]
          omega

private theorem unpackNibblesRec_7 (u0 u1 u2 u3 u4 u5 u6 rem : Nat)
    (h0 : u0 < 16) (h1 : u1 < 16) (h2 : u2 < 16) (h3 : u3 < 16)
    (h4 : u4 < 16) (h5 : u5 < 16) (h6 : u6 < 16) :
    unpackNibblesRec 7 (packNibblesRec [u0, u1, u2, u3, u4, u5, u6] rem) =
      ([u0, u1, u2, u3, u4, u5, u6], rem) := by
  have hus : ∀ u ∈ ([u0, u1, u2, u3, u4, u5, u6] : List Nat), u < 16 := by
    intro u hu
    simp only [List.mem_cons, List.not_mem_nil, or_false] at hu
    rcases hu with rfl | rfl | rfl | rfl | rfl | rfl | rfl <;> assumption
  exact unpackNibblesRec_packNibblesRec [u0, u1, u2, u3, u4, u5, u6] rem hus

private theorem e8_pack_unpack_nat
    (u0 u1 u2 u3 u4 u5 u6 u7 h : Nat)
    (h0 : u0 < 16) (h1 : u1 < 16) (h2 : u2 < 16) (h3 : u3 < 16)
    (h4 : u4 < 16) (h5 : u5 < 16) (h6 : u6 < 16) (h7 : u7 < 16)
    (heven : (u0 + u1 + u2 + u3 + u4 + u5 + u6 + u7) % 2 = 0)
    (hh : h < 2) :
    e8UnpackCoords (packNibblesRec [u0, u1, u2, u3, u4, u5, u6] (u7 / 2 + 8 * h)) =
      [(u0 : Int) - 8, (u1 : Int) - 8, (u2 : Int) - 8, (u3 : Int) - 8,
       (u4 : Int) - 8, (u5 : Int) - 8, (u6 : Int) - 8, (u7 : Int) - 8] ∧
    e8UnpackCoset (packNibblesRec [u0, u1, u2, u3, u4, u5, u6] (u7 / 2 + 8 * h)) = h := by
  have hu7hi : u7 / 2 < 8 := by omega
  unfold e8UnpackCoords e8UnpackCoset
  rw [unpackNibblesRec_7 u0 u1 u2 u3 u4 u5 u6 (u7 / 2 + 8 * h) h0 h1 h2 h3 h4 h5 h6]
  dsimp only
  rw [pack8_mod (u7 / 2) h hu7hi, pack8_div (u7 / 2) h hu7hi]
  refine ⟨?_, Nat.mod_eq_of_lt hh⟩
  have hu7_recon : 2 * (u7 / 2) + (u0 + u1 + u2 + u3 + u4 + u5 + u6) % 2 = u7 := by omega
  rw [hu7_recon]

private theorem int8_toNat_cast (z : Int) (h : -8 ≤ z) : ((z + 8).toNat : Int) = z + 8 := by omega
private theorem int8_toNat_lt16 (z : Int) (h : -8 ≤ z ∧ z ≤ 7) : (z + 8).toNat < 16 := by omega
private theorem int8_toNat_mod16 (z : Int) (h : -8 ≤ z ∧ z ≤ 7) : (z + 8).toNat % 16 = (z + 8).toNat := by omega
private theorem int8_toNat_half_mod8 (z : Int) (h : -8 ≤ z ∧ z ≤ 7) :
    ((z + 8).toNat / 2) % 8 = (z + 8).toNat / 2 := by omega

/-- Exact pack/unpack bijection for valid bounded E8 lattice vectors + coset bit `h ∈ {0, 1}`. -/
theorem e8_pack_unpack_roundtrip
    (z0 z1 z2 z3 z4 z5 z6 z7 : Int) (h : Nat)
    (h0 : -8 ≤ z0 ∧ z0 ≤ 7) (h1 : -8 ≤ z1 ∧ z1 ≤ 7)
    (h2 : -8 ≤ z2 ∧ z2 ≤ 7) (h3 : -8 ≤ z3 ∧ z3 ≤ 7)
    (h4 : -8 ≤ z4 ∧ z4 ≤ 7) (h5 : -8 ≤ z5 ∧ z5 ≤ 7)
    (h6 : -8 ≤ z6 ∧ z6 ≤ 7) (h7 : -8 ≤ z7 ∧ z7 ≤ 7)
    (heven : e8ParityValid [z0, z1, z2, z3, z4, z5, z6, z7])
    (hh : h < 2) :
    e8UnpackCoords (e8PackWord z0 z1 z2 z3 z4 z5 z6 z7 h) = [z0, z1, z2, z3, z4, z5, z6, z7] ∧
    e8UnpackCoset (e8PackWord z0 z1 z2 z3 z4 z5 z6 z7 h) = h := by
  unfold e8ParityValid at heven
  simp only [sumInt] at heven
  have hpack :
      e8PackWord z0 z1 z2 z3 z4 z5 z6 z7 h =
      packNibblesRec [(z0 + 8).toNat, (z1 + 8).toNat, (z2 + 8).toNat, (z3 + 8).toNat,
                      (z4 + 8).toNat, (z5 + 8).toNat, (z6 + 8).toNat]
                     ((z7 + 8).toNat / 2 + 8 * h) := by
    unfold e8PackWord
    rw [int8_toNat_mod16 z0 h0, int8_toNat_mod16 z1 h1, int8_toNat_mod16 z2 h2,
        int8_toNat_mod16 z3 h3, int8_toNat_mod16 z4 h4, int8_toNat_mod16 z5 h5,
        int8_toNat_mod16 z6 h6, int8_toNat_half_mod8 z7 h7, Nat.mod_eq_of_lt hh]
  have hz0 := int8_toNat_cast z0 h0.1
  have hz1 := int8_toNat_cast z1 h1.1
  have hz2 := int8_toNat_cast z2 h2.1
  have hz3 := int8_toNat_cast z3 h3.1
  have hz4 := int8_toNat_cast z4 h4.1
  have hz5 := int8_toNat_cast z5 h5.1
  have hz6 := int8_toNat_cast z6 h6.1
  have hz7 := int8_toNat_cast z7 h7.1
  have heven_nat :
      ((z0 + 8).toNat + (z1 + 8).toNat + (z2 + 8).toNat + (z3 + 8).toNat +
       (z4 + 8).toNat + (z5 + 8).toNat + (z6 + 8).toNat + (z7 + 8).toNat) % 2 = 0 := by
    have hsum :
        (((z0 + 8).toNat + (z1 + 8).toNat + (z2 + 8).toNat + (z3 + 8).toNat +
          (z4 + 8).toNat + (z5 + 8).toNat + (z6 + 8).toNat + (z7 + 8).toNat : Nat) : Int) =
        z0 + (z1 + (z2 + (z3 + (z4 + (z5 + (z6 + (z7 + 0))))))) + 64 := by
      simp only [Int.natCast_add, hz0, hz1, hz2, hz3, hz4, hz5, hz6, hz7]
      clear hpack heven h0 h1 h2 h3 h4 h5 h6 h7 hh hz0 hz1 hz2 hz3 hz4 hz5 hz6 hz7
      omega
    clear hpack h0 h1 h2 h3 h4 h5 h6 h7 hh hz0 hz1 hz2 hz3 hz4 hz5 hz6 hz7
    generalize ((z0 + 8).toNat + (z1 + 8).toNat + (z2 + 8).toNat + (z3 + 8).toNat +
                (z4 + 8).toNat + (z5 + 8).toNat + (z6 + 8).toNat + (z7 + 8).toNat) = S at hsum ⊢
    generalize (z0 + (z1 + (z2 + (z3 + (z4 + (z5 + (z6 + (z7 + 0)))))))) = Z at hsum heven
    omega
  rw [hpack]
  have hres := e8_pack_unpack_nat
    (z0 + 8).toNat (z1 + 8).toNat (z2 + 8).toNat (z3 + 8).toNat
    (z4 + 8).toNat (z5 + 8).toNat (z6 + 8).toNat (z7 + 8).toNat h
    (int8_toNat_lt16 z0 h0) (int8_toNat_lt16 z1 h1) (int8_toNat_lt16 z2 h2) (int8_toNat_lt16 z3 h3)
    (int8_toNat_lt16 z4 h4) (int8_toNat_lt16 z5 h5) (int8_toNat_lt16 z6 h6) (int8_toNat_lt16 z7 h7)
    heven_nat hh
  simp only [hz0, hz1, hz2, hz3, hz4, hz5, hz6, hz7] at hres
  have hsub : ∀ z : Int, z + 8 - 8 = z := fun _ => by omega
  simpa only [hsub] using hres

/-- Metric-Value Folding theorem (doubled integer coordinates `2*v_i = 2*z_i + h`):
    folding the coset shift `h` into the activation block sum `sumInt a` yields
    exact inner-product equivalence with zero dequantization of lattice coordinates. -/
theorem e8_metric_value_folding (h : Int) (zs a : List Int) (hlen : zs.length = a.length) :
    dotInt (zs.map (fun z => 2 * z + h)) a = 2 * dotInt zs a + h * sumInt a := by
  have hzip :
      zs.map (fun z => 2 * z + h) =
      List.zipWith (· + ·) (zs.map (fun z => 2 * z)) (List.replicate a.length h) := by
    induction zs generalizing a with
    | nil =>
        cases a with
        | nil => rfl
        | cons _ _ => cases hlen
    | cons z zs' ih =>
        cases a with
        | nil => cases hlen
        | cons a0 as' =>
            have hlen' : zs'.length = as'.length := by simpa using hlen
            simp [List.replicate_succ, ih as' hlen']
  rw [hzip]
  have hlen_l : (zs.map (fun z => 2 * z)).length = (List.replicate a.length h).length := by
    simp [hlen]
  rw [dotInt_add_left _ _ a hlen_l, dotInt_scale_left, dotInt_const_left]

def ez_lattice_e8_spec : CodecSpec :=
  { id := .ez_lattice_e8
    quantizer := { symmetric := true, hasMinOffset := false, usesCoset := true,
                   usesLut := false, hasSafetyFiber := false }
    intRepr := { bits := 4, minVal := -8, maxVal := 7, range_valid := by omega }
    packer := { blockElems := 8, packedBytes := 4, headerBytes := 0, payloadBytes := 4,
                block_pos := by omega, budget_exact := rfl }
    layout := { tileElems := 32, alignBytes := 4, tile_pos := by omega } }

theorem ez_lattice_e8_budget_exact : ByteBudgetExact ez_lattice_e8_spec.packer 4 := by
  exact ⟨rfl, rfl⟩

/-! ## 2. SPHERELUT_K4 (B = 4 tiled 32, 1 B / 4-dim exact payload = 2.0 bpd) -/

/-- Dual-bent `K(4)` symmetric 2-bit codebook levels: `{0,1,2,3} ↦ {-3, -1, +1, +3}`. -/
def k4Level (b : Nat) : Int :=
  2 * ((b % 4 : Nat) : Int) - 3

/-- Pack 4 two-bit K(4) indices into 1 byte (`lo` nibble = `(b0, b1)`, `hi` nibble = `(b2, b3)`). -/
def k4PackByte (b0 b1 b2 b3 : Nat) : Nat :=
  (b0 % 4) + 4 * (b1 % 4) + 16 * ((b2 % 4) + 4 * (b3 % 4))

/-- Unpack 4 signed K(4) levels from 1 byte. -/
def k4UnpackGroup (byte : Nat) : List Int :=
  let lo := byte % 16
  let hi := (byte / 16) % 16
  [k4Level (lo % 4), k4Level (lo / 4), k4Level (hi % 4), k4Level (hi / 4)]

/-- 16-entry activation partial-sum LUT entry for a 2-element pair `(a0, a1)` at 4-bit index `idx`. -/
def k4LutEntry (a0 a1 : Int) (idx : Nat) : Int :=
  k4Level (idx % 4) * a0 + k4Level ((idx / 4) % 4) * a1

/-- Sign-folded 8-entry LUT evaluation using dual-bent symmetry `LUT[15 - idx] = -LUT[idx]`. -/
def k4LutFolded (a0 a1 : Int) (idx : Nat) : Int :=
  let i := idx % 16
  if i < 8 then k4LutEntry a0 a1 i else -k4LutEntry a0 a1 (15 - i)

theorem k4PackByte_lt_256 (b0 b1 b2 b3 : Nat) : k4PackByte b0 b1 b2 b3 < 256 := by
  unfold k4PackByte
  omega

theorem k4_level_antisymmetric (b : Nat) (hb : b < 4) :
    k4Level (3 - b) = -k4Level b := by
  unfold k4Level
  omega

/-- Exact dual-bent sign-fold involution: `LUT[15 - idx] = -LUT[idx]` for all `idx < 16`. -/
theorem k4_lut_sign_fold (a0 a1 : Int) (idx : Nat) (hidx : idx < 16) :
    k4LutEntry a0 a1 (15 - idx) = -k4LutEntry a0 a1 idx := by
  unfold k4LutEntry
  have hq : (15 - idx) / 4 % 4 = 3 - idx / 4 := by omega
  have hr : (15 - idx) % 4 = 3 - idx % 4 := by omega
  have hq' : idx / 4 % 4 = idx / 4 := by omega
  rw [hq, hr, hq',
      k4_level_antisymmetric (idx % 4) (by omega),
      k4_level_antisymmetric (idx / 4) (by omega),
      Int.neg_mul, Int.neg_mul, ← Int.neg_add]

/-- Sign-folded 8-entry LUT evaluation is identically equal to the full 16-entry LUT. -/
theorem k4_lut_folded_eq_full (a0 a1 : Int) (idx : Nat) :
    k4LutFolded a0 a1 idx = k4LutEntry a0 a1 (idx % 16) := by
  unfold k4LutFolded
  dsimp only
  split
  · rfl
  · rename_i hge
    have hi : idx % 16 < 16 := Nat.mod_lt idx (by omega)
    have hinv : 15 - (15 - idx % 16) = idx % 16 := by omega
    have hfold := k4_lut_sign_fold a0 a1 (15 - idx % 16) (by omega)
    rw [hinv] at hfold
    omega

/-- Pack/unpack bijection for `SPHERELUT_K4` 4-element byte groups. -/
theorem k4_pack_unpack_roundtrip (b0 b1 b2 b3 : Nat)
    (h0 : b0 < 4) (h1 : b1 < 4) (h2 : b2 < 4) (h3 : b3 < 4) :
    k4UnpackGroup (k4PackByte b0 b1 b2 b3) =
    [k4Level b0, k4Level b1, k4Level b2, k4Level b3] := by
  unfold k4UnpackGroup k4PackByte
  dsimp only
  have e0 : (b0 % 4 + 4 * (b1 % 4) + 16 * (b2 % 4 + 4 * (b3 % 4))) % 16 % 4 = b0 := by omega
  have e1 : (b0 % 4 + 4 * (b1 % 4) + 16 * (b2 % 4 + 4 * (b3 % 4))) % 16 / 4 = b1 := by omega
  have e2 : (b0 % 4 + 4 * (b1 % 4) + 16 * (b2 % 4 + 4 * (b3 % 4))) / 16 % 16 % 4 = b2 := by omega
  have e3 : (b0 % 4 + 4 * (b1 % 4) + 16 * (b2 % 4 + 4 * (b3 % 4))) / 16 % 16 / 4 = b3 := by omega
  rw [e0, e1, e2, e3]

/-- Dequantization-free LUT dot-product identity:
    summing two 16-entry LUT lookups equals the exact dot product with decoded K(4) weights. -/
theorem k4_dequant_free_lut_dot (byte : Nat) (a0 a1 a2 a3 : Int) :
    k4LutFolded a0 a1 (byte % 16) + k4LutFolded a2 a3 ((byte / 16) % 16) =
    dotInt (k4UnpackGroup byte) [a0, a1, a2, a3] := by
  rw [k4_lut_folded_eq_full, k4_lut_folded_eq_full]
  unfold k4LutEntry k4UnpackGroup
  have hm1 : (byte % 16) % 16 = byte % 16 := Nat.mod_mod _ _
  have hm2 : ((byte / 16) % 16) % 16 = (byte / 16) % 16 := Nat.mod_mod _ _
  have hd1 : (byte % 16) / 4 % 4 = (byte % 16) / 4 := by omega
  have hd2 : ((byte / 16) % 16) / 4 % 4 = ((byte / 16) % 16) / 4 := by omega
  rw [hm1, hm2, hd1, hd2]
  simp only [dotInt]
  omega

def spherelut_k4_spec : CodecSpec :=
  { id := .spherelut_k4
    quantizer := { symmetric := true, hasMinOffset := false, usesCoset := false,
                   usesLut := true, hasSafetyFiber := false }
    intRepr := { bits := 2, minVal := -3, maxVal := 3, range_valid := by omega }
    packer := { blockElems := 4, packedBytes := 1, headerBytes := 0, payloadBytes := 1,
                block_pos := by omega, budget_exact := rfl }
    layout := { tileElems := 32, alignBytes := 1, tile_pos := by omega } }

theorem spherelut_k4_budget_exact : ByteBudgetExact spherelut_k4_spec.packer 1 := by
  exact ⟨rfl, rfl⟩

/-! ## 3. FIBER_SAFEKV_CONE (B = 32: d_s = 8 safety + d_b = 24 bulk, 8 B / 32-dim = 2.000 bpd exact) -/

/-- Orthogonal safety-fiber projector `P_S`: retains first `ds` coordinates, zeros bulk coordinates. -/
def projSafety : Nat → List Int → List Int
  | _, [] => []
  | 0, _ :: xs => 0 :: projSafety 0 xs
  | ds + 1, x :: xs => x :: projSafety ds xs

/-- Orthogonal bulk-cone projector `P_B`: zeros first `ds` safety coordinates, retains bulk coordinates. -/
def projBulk : Nat → List Int → List Int
  | _, [] => []
  | 0, x :: xs => x :: projBulk 0 xs
  | ds + 1, _ :: xs => 0 :: projBulk ds xs

theorem projSafety_length (ds : Nat) (xs : List Int) : (projSafety ds xs).length = xs.length := by
  induction xs generalizing ds with
  | nil => simp [projSafety]
  | cons _ xs ih =>
      cases ds with
      | zero => simp [projSafety, ih]
      | succ d => simp [projSafety, ih]

theorem projBulk_length (ds : Nat) (xs : List Int) : (projBulk ds xs).length = xs.length := by
  induction xs generalizing ds with
  | nil => simp [projBulk]
  | cons _ xs ih =>
      cases ds with
      | zero => simp [projBulk, ih]
      | succ d => simp [projBulk, ih]

/-- Orthogonal safety-subspace zero-bleed theorem:
    `⟨P_S x, P_B e⟩ = 0` for all vectors `x, e` (zero bulk quantization bleed into safety fiber). -/
theorem fiber_orthogonal_zero_bleed (ds : Nat) :
    ∀ (x e : List Int), dotInt (projSafety ds x) (projBulk ds e) = 0 := by
  induction ds with
  | zero =>
      intro x e
      induction x generalizing e with
      | nil => simp [projSafety, dotInt]
      | cons _ xs ih =>
          cases e with
          | nil => simp [projSafety, projBulk, dotInt]
          | cons _ es => simp [projSafety, projBulk, dotInt, ih es]
  | succ d ih =>
      intro x e
      cases x with
      | nil => simp [projSafety, dotInt]
      | cons _ xs =>
          cases e with
          | nil => simp [projSafety, projBulk, dotInt]
          | cons _ es => simp [projSafety, projBulk, dotInt, ih xs es]

/-- Exact safety-fiber invariance under arbitrary bulk quantization error `P_B e`:
    `P_S (x + P_B e) = P_S x`. -/
theorem fiber_safety_invariant_under_bulk_error (ds : Nat) :
    ∀ (x e : List Int), x.length = e.length →
      projSafety ds (List.zipWith (· + ·) x (projBulk ds e)) = projSafety ds x := by
  induction ds with
  | zero =>
      intro x e hlen
      induction x generalizing e with
      | nil => simp [projSafety]
      | cons x0 xs ih =>
          cases e with
          | nil => cases hlen
          | cons e0 es =>
              have hlen' : xs.length = es.length := by simpa using hlen
              simp [projSafety, projBulk, ih es hlen']
  | succ d ih =>
      intro x e hlen
      cases x with
      | nil => simp [projSafety]
      | cons x0 xs =>
          cases e with
          | nil => cases hlen
          | cons e0 es =>
              have hlen' : xs.length = es.length := by simpa using hlen
              simp [projSafety, projBulk, ih xs es hlen']

/-- Exact orthogonal fiber-split inner-product identity:
    `⟨w, a⟩ = ⟨P_S w, P_S a⟩ + ⟨P_B w, P_B a⟩`. -/
theorem fiber_split_dot_exact (ds : Nat) :
    ∀ (w a : List Int),
      dotInt w a = dotInt (projSafety ds w) (projSafety ds a) +
                   dotInt (projBulk ds w) (projBulk ds a) := by
  induction ds with
  | zero =>
      intro w a
      induction w generalizing a with
      | nil => simp [projSafety, projBulk, dotInt]
      | cons w0 ws ih =>
          cases a with
          | nil => simp [projSafety, projBulk, dotInt]
          | cons a0 as =>
              simp only [projSafety, projBulk, dotInt]
              have h := ih as
              omega
  | succ d ih =>
      intro w a
      cases w with
      | nil => simp [projSafety, projBulk, dotInt]
      | cons w0 ws =>
          cases a with
          | nil => simp [projSafety, projBulk, dotInt]
          | cons a0 as =>
              simp only [projSafety, projBulk, dotInt]
              have h := ih ws as
              omega

/-- Pack 1-byte fiber/cone header: `alphaS ∈ [1, 16]` (4 bits as `alphaS - 1`) and `betaB ∈ [0, 15]` (4 bits). -/
def packFiberScaleByte (alphaS betaB : Nat) : Nat :=
  ((alphaS - 1) % 16) + 16 * (betaB % 16)

def unpackFiberAlphaS (byte : Nat) : Nat :=
  (byte % 16) + 1

def unpackFiberBetaB (byte : Nat) : Nat :=
  (byte / 16) % 16

theorem fiber_scale_byte_roundtrip (alphaS betaB : Nat)
    (ha : 1 ≤ alphaS ∧ alphaS ≤ 16) (hb : betaB < 16) :
    unpackFiberAlphaS (packFiberScaleByte alphaS betaB) = alphaS ∧
    unpackFiberBetaB (packFiberScaleByte alphaS betaB) = betaB := by
  unfold unpackFiberAlphaS unpackFiberBetaB packFiberScaleByte
  omega

/-- Exact 2.000 bpd accounting: 4 B safety (8×4b) + 3 B bulk (24×1b) + 1 B scales = 8 B / 32-dim. -/
def fiber_safekv_cone_spec : CodecSpec :=
  { id := .fiber_safekv_cone
    quantizer := { symmetric := true, hasMinOffset := false, usesCoset := false,
                   usesLut := false, hasSafetyFiber := true }
    intRepr := { bits := 2, minVal := -8, maxVal := 7, range_valid := by omega }
    packer := { blockElems := 32, packedBytes := 8, headerBytes := 1, payloadBytes := 7,
                block_pos := by omega, budget_exact := rfl }
    layout := { tileElems := 32, alignBytes := 8, tile_pos := by omega } }

theorem fiber_safekv_budget_exact :
    ByteBudgetExact fiber_safekv_cone_spec.packer 8 ∧ 8 * 8 = 32 * 2 := by
  exact ⟨⟨rfl, rfl⟩, rfl⟩

end CodecCert.Geometric
