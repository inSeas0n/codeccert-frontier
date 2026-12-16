/-!
# CodecAlgebra — Pure-Init Lean 4.37.0 Composable Quantization Codec Algebra

Defines the 4-tuple algebraic codec abstraction
`C = (Quantizer, IntRepr, BitPacker, TileLayout)`,
exact rational arithmetic for outward roundoff envelopes,
buffer-bounds safety for arbitrary (including non-multiple) inner widths `K`,
and compositional closure theorems.

Zero Mathlib, zero `sorryAx`, zero `native_decide`, zero `bv_decide`, zero `grind`.
-/

namespace CodecCert

/-- Canonical identifiers for the 6 unified codecs in CodecCert v1.0.0. -/
inductive CodecId where
  | q4_0
  | q4_k_m
  | q8_0
  | ez_lattice_e8
  | spherelut_k4
  | fiber_safekv_cone
  deriving DecidableEq, Repr

/-- Integer representation specification (bit width, signedness, bias, range). -/
structure IntReprSpec where
  bits : Nat
  minVal : Int
  maxVal : Int
  range_valid : minVal ≤ maxVal

/-- Bit-packer specification mapping a logical block of `blockElems` values to `packedBytes`. -/
structure BitPackerSpec where
  blockElems : Nat
  packedBytes : Nat
  headerBytes : Nat
  payloadBytes : Nat
  block_pos : 0 < blockElems
  budget_exact : packedBytes = headerBytes + payloadBytes

/-- Tile layout specification for SIMD / GPU scheduling. -/
structure TileLayoutSpec where
  tileElems : Nat
  alignBytes : Nat
  tile_pos : 0 < tileElems

/-- Quantizer metadata specification. -/
structure QuantizerSpec where
  symmetric : Bool
  hasMinOffset : Bool
  usesCoset : Bool
  usesLut : Bool
  hasSafetyFiber : Bool

/-- Full 4-tuple composable codec specification. -/
structure CodecSpec where
  id : CodecId
  quantizer : QuantizerSpec
  intRepr : IntReprSpec
  packer : BitPackerSpec
  layout : TileLayoutSpec

/-- Exact number of blocks required to cover `K` elements with block size `B > 0`. -/
def numBlocks (K B : Nat) : Nat :=
  (K + B - 1) / B

/-- Exact total encoded byte size for `K` elements under block size `B` and stride `nC`. -/
def totalBytes (K B nC : Nat) : Nat :=
  numBlocks K B * nC

/-- Number of active (non-padded) lanes in the final block for `K > 0`, `B > 0`. -/
def tailActive (K B : Nat) : Nat :=
  let r := K % B
  if r = 0 then B else r

/-- Generic round-trip law on a codec domain predicate `P`. -/
def RoundTripLaw {α β : Type} (P : α → Prop) (enc : α → β) (dec : β → α) : Prop :=
  ∀ x, P x → dec (enc x) = x

/-- Exact byte-budget predicate for a codec packer. -/
def ByteBudgetExact (p : BitPackerSpec) (expected : Nat) : Prop :=
  p.packedBytes = expected ∧ p.headerBytes + p.payloadBytes = expected

/-- Buffer-bounds safety predicate for accessing byte `off` inside block `b`. -/
def BufferBoundsSafe (K B nC : Nat) : Prop :=
  ∀ b off, b < numBlocks K B → off < nC → b * nC + off < totalBytes K B nC

/-- Compositional closure of round-trip laws across two staged encoders/decoders. -/
theorem compose_roundtrip {α β γ : Type}
    {P : α → Prop} {Q : β → Prop}
    {enc1 : α → β} {dec1 : β → α}
    {enc2 : β → γ} {dec2 : γ → β}
    (h1 : RoundTripLaw P enc1 dec1)
    (h2 : RoundTripLaw Q enc2 dec2)
    (hPQ : ∀ x, P x → Q (enc1 x)) :
    RoundTripLaw P (fun x => enc2 (enc1 x)) (fun z => dec1 (dec2 z)) := by
  intro x hx
  dsimp only
  have hq : Q (enc1 x) := hPQ x hx
  rw [h2 (enc1 x) hq]
  exact h1 x hx

/-- Every byte offset within a valid block stays strictly inside `totalBytes`. -/
theorem buffer_bounds_safe (K B nC : Nat) : BufferBoundsSafe K B nC := by
  intro b off hb hoff
  unfold totalBytes
  have hle : b + 1 ≤ numBlocks K B := hb
  have hmul : (b + 1) * nC ≤ numBlocks K B * nC := Nat.mul_le_mul_right nC hle
  have hdist : (b + 1) * nC = b * nC + nC := by rw [Nat.add_mul, Nat.one_mul]
  omega

/-- Compositional bounds closure for two concatenated encoded buffers. -/
theorem compose_bounds {len1 len2 idx1 idx2 : Nat}
    (h1 : idx1 < len1) (h2 : idx2 < len2) :
    idx1 < len1 + len2 ∧ len1 + idx2 < len1 + len2 := by
  omega

/-- `numBlocks K B * B` always covers `K` elements (including non-multiple tails like `K = 120`). -/
theorem numBlocks_cover (K B : Nat) (hB : 0 < B) : K ≤ numBlocks K B * B := by
  unfold numBlocks
  have hdiv := Nat.div_add_mod (K + B - 1) B
  have hmod : (K + B - 1) % B < B := Nat.mod_lt (K + B - 1) hB
  have hcomm : B * ((K + B - 1) / B) = ((K + B - 1) / B) * B := Nat.mul_comm _ _
  omega

/-- Tail active lane count is strictly positive and at most `B` for `K > 0`, `B > 0`. -/
theorem tailActive_bounds (K B : Nat) (hB : 0 < B) :
    0 < tailActive K B ∧ tailActive K B ≤ B := by
  unfold tailActive
  dsimp only
  by_cases h0 : K % B = 0
  · simp [h0, hB]
  · simp only [h0, ↓reduceIte]
    have hlt : K % B < B := Nat.mod_lt K hB
    omega

/-- Concrete non-multiple inner width `K = 120` cover witness across block sizes 32 and 256. -/
theorem k120_block_counts :
    numBlocks 120 32 = 4 ∧ tailActive 120 32 = 24 ∧
    numBlocks 120 256 = 1 ∧ tailActive 120 256 = 120 ∧
    numBlocks 120 8 = 15 ∧ tailActive 120 8 = 8 := by
  decide

/-! ## Exact Integer Inner Product & Algebraic Linearity -/

/-- Exact integer inner product of two equal-length (or zip-truncated) integer lists. -/
def dotInt : List Int → List Int → Int
  | [], _ => 0
  | _, [] => 0
  | x :: xs, y :: ys => x * y + dotInt xs ys

/-- Exact integer sum of a list. -/
def sumInt : List Int → Int
  | [] => 0
  | x :: xs => x + sumInt xs

/-- Scalar left-factoring out of `dotInt`. -/
theorem dotInt_scale_left (c : Int) :
    ∀ (xs ys : List Int), dotInt (xs.map (c * ·)) ys = c * dotInt xs ys
  | [], _ => by simp [dotInt]
  | _ :: _, [] => by simp [dotInt]
  | x :: xs, y :: ys => by
      simp only [List.map_cons, dotInt, dotInt_scale_left c xs ys]
      rw [Int.mul_add, Int.mul_assoc]

/-- Scalar right-factoring out of `dotInt`. -/
theorem dotInt_scale_right (c : Int) :
    ∀ (xs ys : List Int), dotInt xs (ys.map (c * ·)) = c * dotInt xs ys
  | [], _ => by simp [dotInt]
  | _ :: _, [] => by simp [dotInt]
  | x :: xs, y :: ys => by
      simp only [List.map_cons, dotInt, dotInt_scale_right c xs ys]
      rw [Int.mul_add]
      have h : x * (c * y) = c * (x * y) := by
        rw [← Int.mul_assoc, Int.mul_comm x c, Int.mul_assoc]
      rw [h]

/-- Bilinear addition in the left argument of `dotInt`. -/
theorem dotInt_add_left :
    ∀ (xs1 xs2 ys : List Int), xs1.length = xs2.length →
      dotInt (List.zipWith (· + ·) xs1 xs2) ys = dotInt xs1 ys + dotInt xs2 ys
  | [], [], _, _ => by simp [dotInt]
  | _ :: _, _ :: _, [], _ => by simp [dotInt]
  | x1 :: xs1, x2 :: xs2, y :: ys, hlen => by
      have hlen' : xs1.length = xs2.length := by simpa using hlen
      simp only [List.zipWith_cons_cons, dotInt, dotInt_add_left xs1 xs2 ys hlen']
      rw [Int.add_mul]
      omega

/-- Bilinear subtraction in the left argument of `dotInt`. -/
theorem dotInt_sub_left :
    ∀ (xs1 xs2 ys : List Int), xs1.length = xs2.length →
      dotInt (List.zipWith (· - ·) xs1 xs2) ys = dotInt xs1 ys - dotInt xs2 ys
  | [], [], _, _ => by simp [dotInt]
  | _ :: _, _ :: _, [], _ => by simp [dotInt]
  | x1 :: xs1, x2 :: xs2, y :: ys, hlen => by
      have hlen' : xs1.length = xs2.length := by simpa using hlen
      simp only [List.zipWith_cons_cons, dotInt, dotInt_sub_left xs1 xs2 ys hlen']
      rw [Int.sub_mul]
      omega

/-- Constant vector inner product reduces to `c * sumInt ys` when `xs` has length `ys.length`. -/
theorem dotInt_const_left (c : Int) :
    ∀ (ys : List Int), dotInt (List.replicate ys.length c) ys = c * sumInt ys
  | [] => by simp [dotInt, sumInt]
  | y :: ys => by
      simp only [List.length_cons, List.replicate_succ, dotInt, sumInt, dotInt_const_left c ys]
      rw [Int.mul_add]

/-- Block-tiled append additivity for `dotInt`. -/
theorem dotInt_append :
    ∀ (xs1 xs2 ys1 ys2 : List Int), xs1.length = ys1.length →
      dotInt (xs1 ++ xs2) (ys1 ++ ys2) = dotInt xs1 ys1 + dotInt xs2 ys2
  | [], xs2, [], ys2, _ => by simp [dotInt]
  | x :: xs1, xs2, y :: ys1, ys2, hlen => by
      have hlen' : xs1.length = ys1.length := by simpa using hlen
      simp only [List.cons_append, dotInt, dotInt_append xs1 xs2 ys1 ys2 hlen']
      omega

/-- Masked tail padding with zeros preserves exact `dotInt`. -/
theorem dotInt_zero_pad_right (xs ys : List Int) (pad : Nat) (hlen : xs.length = ys.length) :
    dotInt (xs ++ List.replicate pad 0) (ys ++ List.replicate pad 0) = dotInt xs ys := by
  rw [dotInt_append xs _ ys _ hlen]
  have hz : dotInt (List.replicate pad 0) (List.replicate pad 0) = 0 := by
    induction pad with
    | zero => simp [dotInt]
    | succ n ih => simp [List.replicate_succ, dotInt, ih]
  rw [hz, Int.add_zero]

/-! ## Pure-Init Exact Rational Arithmetic (`RatExact`) for Outward Roundoff Envelopes -/

/-- Pure-Init exact rational `num / den` with positive denominator `den > 0`. -/
structure RatExact where
  num : Int
  den : Nat
  den_pos : 0 < den
  deriving Repr

namespace RatExact

def ofInt (z : Int) : RatExact := ⟨z, 1, by omega⟩

def add (a b : RatExact) : RatExact :=
  ⟨a.num * (b.den : Int) + b.num * (a.den : Int), a.den * b.den, Nat.mul_pos a.den_pos b.den_pos⟩

def sub (a b : RatExact) : RatExact :=
  ⟨a.num * (b.den : Int) - b.num * (a.den : Int), a.den * b.den, Nat.mul_pos a.den_pos b.den_pos⟩

def mul (a b : RatExact) : RatExact :=
  ⟨a.num * b.num, a.den * b.den, Nat.mul_pos a.den_pos b.den_pos⟩

def absVal (a : RatExact) : RatExact :=
  ⟨Int.ofNat a.num.natAbs, a.den, a.den_pos⟩

/-- Semantic equality of exact rationals via cross-multiplication. -/
def eqv (a b : RatExact) : Prop :=
  a.num * (b.den : Int) = b.num * (a.den : Int)

/-- Semantic `≤` on exact rationals via cross-multiplication (since denominators are positive). -/
def le (a b : RatExact) : Prop :=
  a.num * (b.den : Int) ≤ b.num * (a.den : Int)

theorem eqv_refl (a : RatExact) : eqv a a := rfl

theorem le_refl (a : RatExact) : le a a := Int.le_refl _

theorem absVal_nonneg (a : RatExact) : le (ofInt 0) (absVal a) := by
  unfold le ofInt absVal
  simp only [Int.zero_mul]
  exact Int.natCast_nonneg _

/-- Outward triangle inequality for exact rational error envelopes:
    if `|x - y| ≤ e1` and `|y - z| ≤ e2`, then `|x - z| ≤ e1 + e2`. -/
theorem triangle_envelope (x y z e1 e2 : RatExact)
    (h1 : le (absVal (sub x y)) e1)
    (h2 : le (absVal (sub y z)) e2) :
    le (absVal (sub x z)) (add e1 e2) := by
  unfold le absVal sub add at *
  have hdx : (0 : Int) < x.den := Int.natCast_pos.mpr x.den_pos
  have hdy : (0 : Int) < y.den := Int.natCast_pos.mpr y.den_pos
  have hdz : (0 : Int) < z.den := Int.natCast_pos.mpr z.den_pos
  have hde1 : (0 : Int) < e1.den := Int.natCast_pos.mpr e1.den_pos
  have hde2 : (0 : Int) < e2.den := Int.natCast_pos.mpr e2.den_pos
  have hA : Int.ofNat (x.num * (y.den : Int) - y.num * (x.den : Int)).natAbs * (e1.den : Int) ≤
      e1.num * ((x.den : Int) * (y.den : Int)) := by
    simpa [Int.natCast_mul] using h1
  have hB : Int.ofNat (y.num * (z.den : Int) - z.num * (y.den : Int)).natAbs * (e2.den : Int) ≤
      e2.num * ((y.den : Int) * (z.den : Int)) := by
    simpa [Int.natCast_mul] using h2
  have hdecomp :
      (x.num * (z.den : Int) - z.num * (x.den : Int)) * (y.den : Int) =
      (x.num * (y.den : Int) - y.num * (x.den : Int)) * (z.den : Int) +
      (y.num * (z.den : Int) - z.num * (y.den : Int)) * (x.den : Int) := by
    have t1 : (x.num * (z.den : Int) - z.num * (x.den : Int)) * (y.den : Int) =
        x.num * (z.den : Int) * (y.den : Int) - z.num * (x.den : Int) * (y.den : Int) :=
      Int.sub_mul _ _ _
    have t2 : (x.num * (y.den : Int) - y.num * (x.den : Int)) * (z.den : Int) =
        x.num * (y.den : Int) * (z.den : Int) - y.num * (x.den : Int) * (z.den : Int) :=
      Int.sub_mul _ _ _
    have t3 : (y.num * (z.den : Int) - z.num * (y.den : Int)) * (x.den : Int) =
        y.num * (z.den : Int) * (x.den : Int) - z.num * (y.den : Int) * (x.den : Int) :=
      Int.sub_mul _ _ _
    rw [t1, t2, t3]
    have c1 : x.num * (z.den : Int) * (y.den : Int) = x.num * (y.den : Int) * (z.den : Int) := by ac_rfl
    have c2 : y.num * (x.den : Int) * (z.den : Int) = y.num * (z.den : Int) * (x.den : Int) := by ac_rfl
    have c3 : z.num * (x.den : Int) * (y.den : Int) = z.num * (y.den : Int) * (x.den : Int) := by ac_rfl
    omega
  have habs_add : ∀ (u v : Int), Int.ofNat (u + v).natAbs ≤ Int.ofNat u.natAbs + Int.ofNat v.natAbs := by
    intro u v
    have hnat : (u + v).natAbs ≤ u.natAbs + v.natAbs := Int.natAbs_add_le u v
    exact Int.ofNat_le.mpr hnat
  have habs_mul_pos : ∀ (u : Int) (d : Nat),
      Int.ofNat (u * (d : Int)).natAbs = Int.ofNat u.natAbs * (d : Int) := by
    intro u d
    have hm : (u * (d : Int)).natAbs = u.natAbs * d := by
      rw [Int.natAbs_mul, Int.natAbs_natCast]
    rw [hm]
    exact Int.natCast_mul u.natAbs d
  have htri :
      Int.ofNat (x.num * (z.den : Int) - z.num * (x.den : Int)).natAbs * (y.den : Int) ≤
      Int.ofNat (x.num * (y.den : Int) - y.num * (x.den : Int)).natAbs * (z.den : Int) +
      Int.ofNat (y.num * (z.den : Int) - z.num * (y.den : Int)).natAbs * (x.den : Int) := by
    rw [← habs_mul_pos, hdecomp]
    have hstep := habs_add
      ((x.num * (y.den : Int) - y.num * (x.den : Int)) * (z.den : Int))
      ((y.num * (z.den : Int) - z.num * (y.den : Int)) * (x.den : Int))
    rw [habs_mul_pos, habs_mul_pos] at hstep
    exact hstep
  have he12_pos : (0 : Int) < (e1.den : Int) * (e2.den : Int) := Int.mul_pos hde1 hde2
  have hscaled :
      (Int.ofNat (x.num * (z.den : Int) - z.num * (x.den : Int)).natAbs * (y.den : Int)) *
        ((e1.den : Int) * (e2.den : Int)) ≤
      (Int.ofNat (x.num * (y.den : Int) - y.num * (x.den : Int)).natAbs * (z.den : Int) +
       Int.ofNat (y.num * (z.den : Int) - z.num * (y.den : Int)).natAbs * (x.den : Int)) *
        ((e1.den : Int) * (e2.den : Int)) :=
    Int.mul_le_mul_of_nonneg_right htri (Int.le_of_lt he12_pos)
  have h1_scaled :
      Int.ofNat (x.num * (y.den : Int) - y.num * (x.den : Int)).natAbs * (z.den : Int) *
        ((e1.den : Int) * (e2.den : Int)) ≤
      e1.num * (e2.den : Int) * ((x.den : Int) * (z.den : Int)) * (y.den : Int) := by
    have hnonneg : (0 : Int) ≤ (z.den : Int) * (e2.den : Int) :=
      Int.le_of_lt (Int.mul_pos hdz hde2)
    have hm := Int.mul_le_mul_of_nonneg_right hA hnonneg
    have hlhs :
        Int.ofNat (x.num * (y.den : Int) - y.num * (x.den : Int)).natAbs * (e1.den : Int) *
          ((z.den : Int) * (e2.den : Int)) =
        Int.ofNat (x.num * (y.den : Int) - y.num * (x.den : Int)).natAbs * (z.den : Int) *
          ((e1.den : Int) * (e2.den : Int)) := by ac_rfl
    have hrhs :
        e1.num * ((x.den : Int) * (y.den : Int)) * ((z.den : Int) * (e2.den : Int)) =
        e1.num * (e2.den : Int) * ((x.den : Int) * (z.den : Int)) * (y.den : Int) := by ac_rfl
    rw [hlhs, hrhs] at hm
    exact hm
  have h2_scaled :
      Int.ofNat (y.num * (z.den : Int) - z.num * (y.den : Int)).natAbs * (x.den : Int) *
        ((e1.den : Int) * (e2.den : Int)) ≤
      e2.num * (e1.den : Int) * ((x.den : Int) * (z.den : Int)) * (y.den : Int) := by
    have hnonneg : (0 : Int) ≤ (x.den : Int) * (e1.den : Int) :=
      Int.le_of_lt (Int.mul_pos hdx hde1)
    have hm := Int.mul_le_mul_of_nonneg_right hB hnonneg
    have hlhs :
        Int.ofNat (y.num * (z.den : Int) - z.num * (y.den : Int)).natAbs * (e2.den : Int) *
          ((x.den : Int) * (e1.den : Int)) =
        Int.ofNat (y.num * (z.den : Int) - z.num * (y.den : Int)).natAbs * (x.den : Int) *
          ((e1.den : Int) * (e2.den : Int)) := by ac_rfl
    have hrhs :
        e2.num * ((y.den : Int) * (z.den : Int)) * ((x.den : Int) * (e1.den : Int)) =
        e2.num * (e1.den : Int) * ((x.den : Int) * (z.den : Int)) * (y.den : Int) := by ac_rfl
    rw [hlhs, hrhs] at hm
    exact hm
  have hcombined :
      Int.ofNat (x.num * (z.den : Int) - z.num * (x.den : Int)).natAbs *
        ((e1.den : Int) * (e2.den : Int)) * (y.den : Int) ≤
      (e1.num * (e2.den : Int) + e2.num * (e1.den : Int)) *
        ((x.den : Int) * (z.den : Int)) * (y.den : Int) := by
    have hl :
        Int.ofNat (x.num * (z.den : Int) - z.num * (x.den : Int)).natAbs *
          ((e1.den : Int) * (e2.den : Int)) * (y.den : Int) =
        (Int.ofNat (x.num * (z.den : Int) - z.num * (x.den : Int)).natAbs * (y.den : Int)) *
          ((e1.den : Int) * (e2.den : Int)) := by ac_rfl
    rw [hl]
    rw [Int.add_mul] at hscaled
    have hsum := Int.add_le_add h1_scaled h2_scaled
    have hchain := Int.le_trans hscaled hsum
    have hr :
        e1.num * (e2.den : Int) * ((x.den : Int) * (z.den : Int)) * (y.den : Int) +
        e2.num * (e1.den : Int) * ((x.den : Int) * (z.den : Int)) * (y.den : Int) =
        (e1.num * (e2.den : Int) + e2.num * (e1.den : Int)) *
          ((x.den : Int) * (z.den : Int)) * (y.den : Int) := by
      rw [← Int.add_mul, ← Int.add_mul]
    rw [hr] at hchain
    exact hchain
  have hfinal := Int.le_of_mul_le_mul_right hcombined hdy
  simpa [Int.natCast_mul] using hfinal

end RatExact

end CodecCert
