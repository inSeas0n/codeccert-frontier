import CodecCert

/-!
# The Theorems of CodecCert, Restated, and Their Axioms (`Challenge.lean`)

`lake build` builds this file. Structured after the Palomar / minimal-import `Challenge.lean`
convention (Pure `Init`-only Lean 4.37.0, `0` Mathlib):
- Each definitional `example` shows by `rfl` how every predicate and operator used by the main
  theorems unfolds into primitive Lean `Init` types (`Nat`, `Int`, `Bool`, `List`, `Fin`).
- Each theorem `example` restates all 28 audited headline theorems across all five core paper
  theorem families (`T1`–`T5`: `CodecAlgebra`, `IncumbentCodecs`, `GeometricCodecs`,
  `FusedMatMulSoundness`, `KernelScheduleCert`) with their full un-abbreviated types.
- Every `#guard_msgs` block fails the build unless every audited theorem matches its exact live
  axiom footprint strictly within `{propext, Classical.choice, Quot.sound}` (`4` zero-axiom,
  `2` `[propext]`-only, `5` `[propext, Classical.choice]`, `17`
  `[propext, Classical.choice, Quot.sound]`; `0` `sorryAx`, `0` `Lean.ofReduceBool`,
  `0` `Lean.trustCompiler`, `0` custom axioms).
-/

open CodecCert
open CodecCert.Incumbent
open CodecCert.Geometric
open CodecCert.Fusion
open CodecCert.KernelGuard

namespace CodecCert.Challenge

/-! ## Definitions (Definitional Unfolding Checks) -/

example (K B : Nat) : numBlocks K B = (K + B - 1) / B := rfl

example (K B nC : Nat) : totalBytes K B nC = numBlocks K B * nC := rfl

example (K B : Nat) :
    tailActive K B = (let r := K % B; if r = 0 then B else r) := rfl

example {α β : Type} (P : α → Prop) (enc : α → β) (dec : β → α) :
    RoundTripLaw P enc dec = (∀ x, P x → dec (enc x) = x) := rfl

example (K B nC : Nat) :
    BufferBoundsSafe K B nC =
      (∀ b off, b < numBlocks K B → off < nC → b * nC + off < totalBytes K B nC) := rfl

example (ys : List Int) : dotInt [] ys = 0 := rfl
example (x : Int) (xs : List Int) : dotInt (x :: xs) [] = 0 := rfl
example (x : Int) (xs : List Int) (y : Int) (ys : List Int) :
    dotInt (x :: xs) (y :: ys) = x * y + dotInt xs ys := rfl

example : sumInt [] = 0 := rfl
example (x : Int) (xs : List Int) : sumInt (x :: xs) = x + sumInt xs := rfl

example (a b : RatExact) :
    RatExact.add a b =
      ⟨a.num * (b.den : Int) + b.num * (a.den : Int), a.den * b.den,
       Nat.mul_pos a.den_pos b.den_pos⟩ := rfl

example (a b : RatExact) :
    RatExact.sub a b =
      ⟨a.num * (b.den : Int) - b.num * (a.den : Int), a.den * b.den,
       Nat.mul_pos a.den_pos b.den_pos⟩ := rfl

example (a : RatExact) :
    RatExact.absVal a = ⟨Int.ofNat a.num.natAbs, a.den, a.den_pos⟩ := rfl

example (a b : RatExact) :
    RatExact.le a b = (a.num * (b.den : Int) ≤ b.num * (a.den : Int)) := rfl

example (lo hi : Nat) : packNibble lo hi = (lo % 16) + 16 * (hi % 16) := rfl
example (byte : Nat) : unpackLo byte = byte % 16 := rfl
example (byte : Nat) : unpackHi byte = (byte / 16) % 16 := rfl
example (u : Nat) : q4SignedBias u = (u : Int) - 8 := rfl
example (q : Int) : q4EncodeSigned q = (q + 8).toNat := rfl

example (q : Int) :
    encodeInt8 q = (if 0 ≤ q then q.toNat else (q + 256).toNat) := rfl

example (b : Nat) :
    decodeInt8 b = (let u := b % 256; if u < 128 then (u : Int) else (u : Int) - 256) := rfl

example (zs : List Int) : e8ParityValid zs = (sumInt zs % 2 = 0) := rfl

example (rem : Nat) : packNibblesRec [] rem = rem := rfl
example (u : Nat) (us : List Nat) (rem : Nat) :
    packNibblesRec (u :: us) rem = (u % 16) + 16 * packNibblesRec us rem := rfl

example (w : Nat) : unpackNibblesRec 0 w = ([], w) := rfl
example (n w : Nat) :
    unpackNibblesRec (n + 1) w =
      (let (rest, rem) := unpackNibblesRec n (w / 16); (w % 16 :: rest, rem)) := rfl

example (z0 z1 z2 z3 z4 z5 z6 z7 : Int) (h : Nat) :
    e8PackWord z0 z1 z2 z3 z4 z5 z6 z7 h =
      packNibblesRec
        [(z0 + 8).toNat % 16, (z1 + 8).toNat % 16, (z2 + 8).toNat % 16,
         (z3 + 8).toNat % 16, (z4 + 8).toNat % 16, (z5 + 8).toNat % 16,
         (z6 + 8).toNat % 16]
        (((z7 + 8).toNat / 2) % 8 + 8 * (h % 2)) := rfl

example (b : Nat) : k4Level b = 2 * ((b % 4 : Nat) : Int) - 3 := rfl
example (a0 a1 : Int) (idx : Nat) :
    k4LutEntry a0 a1 idx = k4Level (idx % 4) * a0 + k4Level ((idx / 4) % 4) * a1 := rfl
example (a0 a1 : Int) (idx : Nat) :
    k4LutFolded a0 a1 idx =
      (let i := idx % 16; if i < 8 then k4LutEntry a0 a1 i else -k4LutEntry a0 a1 (15 - i)) := rfl

example (ds : Nat) : projSafety ds [] = [] := rfl
example (x : Int) (xs : List Int) : projSafety 0 (x :: xs) = 0 :: projSafety 0 xs := rfl
example (ds : Nat) (x : Int) (xs : List Int) :
    projSafety (ds + 1) (x :: xs) = x :: projSafety ds xs := rfl

example (ds : Nat) : projBulk ds [] = [] := rfl
example (x : Int) (xs : List Int) : projBulk 0 (x :: xs) = x :: projBulk 0 xs := rfl
example (ds : Nat) (x : Int) (xs : List Int) :
    projBulk (ds + 1) (x :: xs) = 0 :: projBulk ds xs := rfl

example : allCodecs = [.q4_0, .q4_k_m, .q8_0, .ez_lattice_e8, .spherelut_k4, .fiber_safekv_cone] :=
  rfl

example :
    allPairs36 = allCodecs.flatMap (fun cw => allCodecs.map (fun ca => (cw, ca))) := rfl

example (as_ : List Int) : lutAccumList [] as_ = 0 := rfl
example (b : Nat) (bs : List Nat) (a0 a1 a2 a3 : Int) (rest : List Int) :
    lutAccumList (b :: bs) (a0 :: a1 :: a2 :: a3 :: rest) =
      (k4LutFolded a0 a1 (b % 16) + k4LutFolded a2 a3 ((b / 16) % 16)) + lutAccumList bs rest := rfl

example : k4UnpackList [] = [] := rfl
example (b : Nat) (bs : List Nat) :
    k4UnpackList (b :: bs) = k4UnpackGroup b ++ k4UnpackList bs := rfl

example (s : KernelSchedule) :
    KernelGuardDRF s = (WF1 s ∧ WF2 s ∧ WF3 s ∧ WF4 s ∧ WF5 s) := rfl

example (s : KernelSchedule) :
    WF1 s = (wf1Ops s.ops = true ∧ 0 < s.blockDim ∧ s.blockDim % 32 = 0) := rfl

example (s : KernelSchedule) :
    WF2 s = (wf2Step { pendingWrites := [], pendingReads := [] } s.ops = true) := rfl

example (s : KernelSchedule) :
    WF3 s = (wf3Step { pendingWrites := [], pendingReads := [] } s.ops = true) := rfl

example (s : KernelSchedule) :
    WF4 s = (wf4Ops s.sharedSlots s.ops = true ∧ s.sharedSlots * 4 ≤ 49152) := rfl

example (s : KernelSchedule) :
    WF5 s = (wf5Ops s.ops = true ∧ 32 ≤ s.blockDim ∧ s.blockDim ≤ 1024) := rfl

/-! ## Theorem Family T1: Composable 4-Tuple Codec Algebra, Buffer Bounds & Non-Multiple Tails -/

example {α β γ : Type}
    {P : α → Prop} {Q : β → Prop}
    {enc1 : α → β} {dec1 : β → α}
    {enc2 : β → γ} {dec2 : γ → β}
    (h1 : RoundTripLaw P enc1 dec1)
    (h2 : RoundTripLaw Q enc2 dec2)
    (hPQ : ∀ x, P x → Q (enc1 x)) :
    RoundTripLaw P (fun x => enc2 (enc1 x)) (fun z => dec1 (dec2 z)) :=
  compose_roundtrip h1 h2 hPQ

example (K B nC : Nat) : BufferBoundsSafe K B nC :=
  buffer_bounds_safe K B nC

example (K B : Nat) (hB : 0 < B) : K ≤ numBlocks K B * B :=
  numBlocks_cover K B hB

example :
    numBlocks 120 32 = 4 ∧ tailActive 120 32 = 24 ∧
    numBlocks 120 256 = 1 ∧ tailActive 120 256 = 120 ∧
    numBlocks 120 8 = 15 ∧ tailActive 120 8 = 8 :=
  k120_block_counts

/-! ## Theorem Family T2: Incumbent GGML Codecs (`Q4_0`, `Q4_K_M`, `Q8_0`) & VNNI Overflow Bounds -/

example (lo hi : Nat) (hlo : lo < 16) :
    unpackLo (packNibble lo hi) = lo :=
  nibble_pack_unpack_lo lo hi hlo

example (q : Int) (hlo : -8 ≤ q) (hhi : q ≤ 7) :
    q4SignedBias (q4EncodeSigned q) = q :=
  q4_signed_roundtrip q hlo hhi

example (sc m : Fin 8 → Nat)
    (hsc : ∀ i : Fin 8, sc i < 64) (hm : ∀ i : Fin 8, m i < 64)
    (j : Fin 8) :
    getScaleMinK4 j (packScalesK4 sc m) = (sc j, m j) :=
  q4km_scale_min_roundtrip sc m hsc hm j

example (q : Int) (hlo : -128 ≤ q) (hhi : q ≤ 127) :
    decodeInt8 (encodeInt8 q) = q :=
  int8_roundtrip q hlo hhi

example (w a : List Int)
    (hK : w.length ≤ 65536)
    (hw : ∀ x ∈ w, -128 ≤ x ∧ x ≤ 127)
    (ha : ∀ y ∈ a, -128 ≤ y ∧ y ≤ 127) :
    (dotInt w a).natAbs ≤ 1073741824 ∧ (dotInt w a).natAbs < 2147483647 :=
  vnni_i32_no_overflow_q8_q8 w a hK hw ha

example : (255 : Int) * 127 + (255 : Int) * 127 > 32767 :=
  vnni_maddubs_i16_u8_overflow_witness

/-! ## Theorem Family T3: Geometric/Lattice Codecs (`EZ_LATTICE_E8`, `SPHERELUT_K4`, `FIBER_SAFEKV_CONE`) -/

example (word : Nat) : e8ParityValid (e8UnpackCoords word) :=
  e8_unpack_always_even_parity word

example (z0 z1 z2 z3 z4 z5 z6 z7 : Int) (h : Nat)
    (h0 : -8 ≤ z0 ∧ z0 ≤ 7) (h1 : -8 ≤ z1 ∧ z1 ≤ 7)
    (h2 : -8 ≤ z2 ∧ z2 ≤ 7) (h3 : -8 ≤ z3 ∧ z3 ≤ 7)
    (h4 : -8 ≤ z4 ∧ z4 ≤ 7) (h5 : -8 ≤ z5 ∧ z5 ≤ 7)
    (h6 : -8 ≤ z6 ∧ z6 ≤ 7) (h7 : -8 ≤ z7 ∧ z7 ≤ 7)
    (heven : e8ParityValid [z0, z1, z2, z3, z4, z5, z6, z7])
    (hh : h < 2) :
    e8UnpackCoords (e8PackWord z0 z1 z2 z3 z4 z5 z6 z7 h) = [z0, z1, z2, z3, z4, z5, z6, z7] ∧
    e8UnpackCoset (e8PackWord z0 z1 z2 z3 z4 z5 z6 z7 h) = h :=
  e8_pack_unpack_roundtrip z0 z1 z2 z3 z4 z5 z6 z7 h h0 h1 h2 h3 h4 h5 h6 h7 heven hh

example (h : Int) (zs a : List Int) (hlen : zs.length = a.length) :
    dotInt (zs.map (fun z => 2 * z + h)) a = 2 * dotInt zs a + h * sumInt a :=
  e8_metric_value_folding h zs a hlen

example (a0 a1 : Int) (idx : Nat) (hidx : idx < 16) :
    k4LutEntry a0 a1 (15 - idx) = -k4LutEntry a0 a1 idx :=
  k4_lut_sign_fold a0 a1 idx hidx

example (ds : Nat) (x e : List Int) :
    dotInt (projSafety ds x) (projBulk ds e) = 0 :=
  fiber_orthogonal_zero_bleed ds x e

/-! ## Theorem Family T4: 36-Pair Algebraic Fusion Lowering & Outward Roundoff Envelope -/

example : allPairs36.length = 36 :=
  matrix36_cardinality

example (dw da : Int) (qw qa : List Int) :
    dotInt (qw.map (dw * ·)) (qa.map (da * ·)) = (dw * da) * dotInt qw qa :=
  vnni_factored_tile_sound dw da qw qa

example (d sc dmin m da : Int) (qs a : List Int) (hlen : qs.length = a.length) :
    dotInt (qs.map (fun q => d * sc * q - dmin * m)) (a.map (da * ·)) =
    (d * sc * da) * dotInt qs a - (dmin * m * da) * sumInt a :=
  vnni_q4km_factored_sound d sc dmin m da qs a hlen

example (dw da : Int) (bs : List Nat) (as_ : List Int)
    (hlen : as_.length = 4 * bs.length) :
    dotInt ((k4UnpackList bs).map (dw * ·)) (as_.map (da * ·)) =
    (dw * da) * lutAccumList bs as_ :=
  lut_gather_tile_sound dw da bs as_ hlen

example (dw da h : Int) (zs as_ : List Int) (hlen : zs.length = as_.length) :
    dotInt (zs.map (fun z => dw * (2 * z + h))) (as_.map (da * ·)) =
    (dw * da) * (2 * dotInt zs as_ + h * sumInt as_) :=
  metric_folded_e8_tile_sound dw da h zs as_ hlen

example (ds : Nat) (alphaS betaB : Int) (w a : List Int) :
    dotInt (projSafety ds w |>.map (alphaS * ·)) a +
    dotInt (projBulk ds w |>.map (betaB * ·)) a =
    alphaS * dotInt (projSafety ds w) (projSafety ds a) +
    betaB * dotInt (projBulk ds w) (projBulk ds a) :=
  fiber_split_tile_sound ds alphaS betaB w a

example (yFused yExact yRef epsFuse epsRef : RatExact)
    (h1 : RatExact.le (RatExact.absVal (RatExact.sub yFused yExact)) epsFuse)
    (h2 : RatExact.le (RatExact.absVal (RatExact.sub yExact yRef)) epsRef) :
    RatExact.le (RatExact.absVal (RatExact.sub yFused yRef)) (RatExact.add epsFuse epsRef) :=
  differential_roundoff_envelope yFused yExact yRef epsFuse epsRef h1 h2

/-! ## Theorem Family T5: Static CUDA `sm_89` `KernelGuard` `WF1`–`WF5` DRF Certificates -/

example (s : KernelSchedule) (h : checkKernelGuardDRF s = true) :
    KernelGuardDRF s :=
  checkKernelGuardDRF_sound s h

example : KernelGuardDRF sched_vnni_tile_sm89 :=
  cert_vnni_tile_sm89

example : KernelGuardDRF sched_lut_k4_sm89 :=
  cert_lut_k4_sm89

example : KernelGuardDRF sched_e8_metric_sm89 :=
  cert_e8_metric_sm89

example : KernelGuardDRF sched_fiber_safekv_sm89 :=
  cert_fiber_safekv_sm89

example : ¬ WF3 sched_buggy_war_race_sm89 :=
  buggy_war_race_rejected

/-! ## Strict Exact Axiom Pinning (`⊆ {propext, Classical.choice, Quot.sound}`, `0 sorryAx`) -/

/-- info: 'CodecCert.compose_roundtrip' does not depend on any axioms -/
#guard_msgs (whitespace := lax) in
#print axioms CodecCert.compose_roundtrip

/-- info: 'CodecCert.buffer_bounds_safe' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms CodecCert.buffer_bounds_safe

/-- info: 'CodecCert.numBlocks_cover' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms CodecCert.numBlocks_cover

/-- info: 'CodecCert.k120_block_counts' does not depend on any axioms -/
#guard_msgs (whitespace := lax) in
#print axioms CodecCert.k120_block_counts

/-- info: 'CodecCert.Incumbent.nibble_pack_unpack_lo' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms CodecCert.Incumbent.nibble_pack_unpack_lo

/-- info: 'CodecCert.Incumbent.q4_signed_roundtrip' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms CodecCert.Incumbent.q4_signed_roundtrip

/-- info: 'CodecCert.Incumbent.q4km_scale_min_roundtrip' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms CodecCert.Incumbent.q4km_scale_min_roundtrip

/-- info: 'CodecCert.Incumbent.int8_roundtrip' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms CodecCert.Incumbent.int8_roundtrip

/-- info: 'CodecCert.Incumbent.vnni_i32_no_overflow_q8_q8' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms CodecCert.Incumbent.vnni_i32_no_overflow_q8_q8

/-- info: 'CodecCert.Incumbent.vnni_maddubs_i16_u8_overflow_witness' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms CodecCert.Incumbent.vnni_maddubs_i16_u8_overflow_witness

/-- info: 'CodecCert.Geometric.e8_unpack_always_even_parity' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms CodecCert.Geometric.e8_unpack_always_even_parity

/-- info: 'CodecCert.Geometric.e8_pack_unpack_roundtrip' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms CodecCert.Geometric.e8_pack_unpack_roundtrip

/-- info: 'CodecCert.Geometric.e8_metric_value_folding' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms CodecCert.Geometric.e8_metric_value_folding

/-- info: 'CodecCert.Geometric.k4_lut_sign_fold' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms CodecCert.Geometric.k4_lut_sign_fold

/-- info: 'CodecCert.Geometric.fiber_orthogonal_zero_bleed' depends on axioms: [propext] -/
#guard_msgs (whitespace := lax) in
#print axioms CodecCert.Geometric.fiber_orthogonal_zero_bleed

/-- info: 'CodecCert.Fusion.matrix36_cardinality' does not depend on any axioms -/
#guard_msgs (whitespace := lax) in
#print axioms CodecCert.Fusion.matrix36_cardinality

/-- info: 'CodecCert.Fusion.vnni_factored_tile_sound' depends on axioms: [propext] -/
#guard_msgs (whitespace := lax) in
#print axioms CodecCert.Fusion.vnni_factored_tile_sound

/-- info: 'CodecCert.Fusion.vnni_q4km_factored_sound' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms CodecCert.Fusion.vnni_q4km_factored_sound

/-- info: 'CodecCert.Fusion.lut_gather_tile_sound' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms CodecCert.Fusion.lut_gather_tile_sound

/-- info: 'CodecCert.Fusion.metric_folded_e8_tile_sound' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms CodecCert.Fusion.metric_folded_e8_tile_sound

/-- info: 'CodecCert.Fusion.fiber_split_tile_sound' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms CodecCert.Fusion.fiber_split_tile_sound

/-- info: 'CodecCert.Fusion.differential_roundoff_envelope' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms CodecCert.Fusion.differential_roundoff_envelope

/-- info: 'CodecCert.KernelGuard.checkKernelGuardDRF_sound' depends on axioms: [propext, Classical.choice] -/
#guard_msgs (whitespace := lax) in
#print axioms CodecCert.KernelGuard.checkKernelGuardDRF_sound

/-- info: 'CodecCert.KernelGuard.cert_vnni_tile_sm89' depends on axioms: [propext, Classical.choice] -/
#guard_msgs (whitespace := lax) in
#print axioms CodecCert.KernelGuard.cert_vnni_tile_sm89

/-- info: 'CodecCert.KernelGuard.cert_lut_k4_sm89' depends on axioms: [propext, Classical.choice] -/
#guard_msgs (whitespace := lax) in
#print axioms CodecCert.KernelGuard.cert_lut_k4_sm89

/-- info: 'CodecCert.KernelGuard.cert_e8_metric_sm89' depends on axioms: [propext, Classical.choice] -/
#guard_msgs (whitespace := lax) in
#print axioms CodecCert.KernelGuard.cert_e8_metric_sm89

/-- info: 'CodecCert.KernelGuard.cert_fiber_safekv_sm89' depends on axioms: [propext, Classical.choice] -/
#guard_msgs (whitespace := lax) in
#print axioms CodecCert.KernelGuard.cert_fiber_safekv_sm89

/-- info: 'CodecCert.KernelGuard.buggy_war_race_rejected' does not depend on any axioms -/
#guard_msgs (whitespace := lax) in
#print axioms CodecCert.KernelGuard.buggy_war_race_rejected

end CodecCert.Challenge
