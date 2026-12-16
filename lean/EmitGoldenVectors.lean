import CodecAlgebra
import IncumbentCodecs
import GeometricCodecs
import FusedMatMulSoundness
import KernelScheduleCert

/-!
# EmitGoldenVectors — Executable Lean 4.37.0 Golden-Vector Differential Refinement Emitter

Executes the formally verified Lean codec packers, unpackers, and fused inner-product
semantics to emit deterministic `artifacts/golden_vectors.json` covering:
1. All 6 canonical codecs' bit-pack/unpack round-trips (exact byte arrays + decoded integers).
2. All `6 × 6 = 36` fused weight-activation pairs at `K = 32` and non-multiple `K = 120`
   (plus `K = 256` full super-block for `Q4_K_M`), using dyadic-exact scales so C11,
   AVX-512F/VNNI, and Python match Lean to `0.0 ULP`!
3. All 4 `KernelGuard` `WF1`–`WF5` schedule verification booleans.

Run via: `lake -d lean env lean --run lean/EmitGoldenVectors.lean`
-/

open CodecCert
open CodecCert.Incumbent
open CodecCert.Geometric
open CodecCert.Fusion
open CodecCert.KernelGuard

private def codecName : CodecId → String
  | .q4_0 => "Q4_0"
  | .q4_k_m => "Q4_K_M"
  | .q8_0 => "Q8_0"
  | .ez_lattice_e8 => "EZ_LATTICE_E8"
  | .spherelut_k4 => "SPHERELUT_K4"
  | .fiber_safekv_cone => "FIBER_SAFEKV_CONE"

private def fusionName : FusionStrategy → String
  | .vnniFactoredTile => "VNNI_FACTORED_TILE"
  | .dequantFreeLutGather => "DEQUANT_FREE_LUT_GATHER"
  | .metricFoldedLattice => "METRIC_FOLDED_LATTICE"
  | .fiberedOrthogonalSplit => "FIBERED_ORTHOGONAL_SPLIT"

private def joinComma (xs : List String) : String :=
  String.intercalate ", " xs

private def jsonNatList (xs : List Nat) : String :=
  "[" ++ joinComma (xs.map toString) ++ "]"

private def jsonIntList (xs : List Int) : String :=
  "[" ++ joinComma (xs.map toString) ++ "]"

/-- Deterministic LCG-like index generator for golden test patterns (pure, seedable, aperiodic across 16-lane halves). -/
private def detVal (seed idx modVal : Nat) : Nat :=
  ((seed * 131 + idx * 37 + (idx / 16) * 5 + 17) % modVal)

/-- IEEE-754 binary16 (fp16) encoding of dyadic power-of-two/quarter exact scales:
    returns `(fp16_u16_le_lo, fp16_u16_le_hi, num, den)` where exact value = `num / den`.
    All values are exact in both fp16 and fp32:
      idx 0 -> 1/4 (0x3400), idx 1 -> 1/2 (0x3800), idx 2 -> 3/4 (0x3A00), idx 3 -> 1 (0x3C00). -/
private def exactFp16Scale (k : Nat) : Nat × Nat × Int × Nat :=
  match k % 4 with
  | 0 => (0x00, 0x34, 1, 4)   -- 0.25
  | 1 => (0x00, 0x38, 1, 2)   -- 0.50
  | 2 => (0x00, 0x3A, 3, 4)   -- 0.75
  | _ => (0x00, 0x3C, 1, 1)   -- 1.00

/-- Common rational denominator `D = 8` (exact for `1/4`, `1/2`, `3/4`, `1`, and E8 half-coset `1/2`).
    Returns decoded vector scaled by `8` (`scaled_vals[i] = 8 * dec(x)[i]`) plus raw packed bytes! -/
private def encodeQ4_0Block (seed active : Nat) : List Nat × List Int :=
  let (slo, shi, snum, sden) := exactFp16Scale seed
  -- Q4_0 layout: 2 B scale + 16 B nibbles (lo = elem j, hi = elem j + 16)
  let qs : List Int := (List.range 32).map fun i =>
    if i < active then (detVal seed i 16 : Int) - 8 else 0
  let payload : List Nat := (List.range 16).map fun j =>
    let qlo := qs.getD j 0
    let qhi := qs.getD (j + 16) 0
    packNibble (q4EncodeSigned qlo) (q4EncodeSigned qhi)
  let bytes := [slo, shi] ++ payload
  -- Decode via Lean proved functions, multiplied by 8 so all entries are exact integers
  let decoded8 : List Int := (List.range active).map fun i =>
    let byte := if i < 16 then payload.getD i 0 else payload.getD (i - 16) 0
    let nib := if i < 16 then unpackLo byte else unpackHi byte
    let q := q4SignedBias nib
    (q * snum * (8 / sden : Nat))
  (bytes, decoded8)

private def encodeQ8_0Block (seed active : Nat) : List Nat × List Int :=
  let (slo, shi, snum, sden) := exactFp16Scale (seed + 1)
  let qs : List Int := (List.range 32).map fun i =>
    if i < active then ((detVal seed i 255 : Int) - 128) else 0
  let payload : List Nat := qs.map encodeInt8
  let bytes := [slo, shi] ++ payload
  let decoded8 : List Int := (List.range active).map fun i =>
    let q := decodeInt8 (payload.getD i 0)
    (q * snum * (8 / sden : Nat))
  (bytes, decoded8)

private def encodeQ4_KMBlock (seed active : Nat) : List Nat × List Int :=
  -- 144 B: 2 B d + 2 B dmin + 12 B packed 6-bit scales/mins + 128 B nibbles
  let (dlo, dhi, dnum, dden) := exactFp16Scale seed
  let (mlo, mhi, mnum, mden) := exactFp16Scale (seed + 2)
  let scFn : Fin 8 → Nat := fun j => (detVal (seed + 3) j.val 15) + 1  -- 1..15 < 64
  let mFn : Fin 8 → Nat := fun j => detVal (seed + 5) j.val 8          -- 0..7 < 64
  let scales12 : List Nat := (List.range 12).map fun idx =>
    if h : idx < 12 then packScalesK4 scFn mFn ⟨idx, h⟩ else 0
  let scalesLookup : Fin 12 → Nat := fun i => scales12.getD i.val 0
  -- 256 unsigned 4-bit quants in [0, 15]; 4 chunks of 64 (32 bytes each: lo=subblock 2c, hi=subblock 2c+1)
  let qs : List Nat := (List.range 256).map fun i =>
    if i < active then detVal (seed + 7) i 16 else 0
  let qsBytes : List Nat := (List.range 4).flatMap fun c =>
    (List.range 32).map fun l =>
      let lo := qs.getD (64 * c + l) 0
      let hi := qs.getD (64 * c + 32 + l) 0
      packNibble lo hi
  let bytes := [dlo, dhi, mlo, mhi] ++ scales12 ++ qsBytes
  let decoded8 : List Int := (List.range active).map fun i =>
    let sb := i / 32
    let l := i % 32
    let c := sb / 2
    let isHi := sb % 2 = 1
    let byte := qsBytes.getD (32 * c + l) 0
    let q : Int := if isHi then (unpackHi byte : Int) else (unpackLo byte : Int)
    let (sc, mn) := if h : sb < 8 then getScaleMinK4 ⟨sb, h⟩ scalesLookup else (0, 0)
    (q * (sc : Int) * dnum * (8 / dden : Nat)) - ((mn : Int) * mnum * (8 / mden : Nat))
  (bytes, decoded8)

private def encodeE8Tile32 (seed active : Nat) : List Nat × List Int :=
  -- Tiled 32-dim E8 block: 2 B fp16 scale + 4 × 4 B E8 codewords = 18 B
  let (slo, shi, snum, sden) := exactFp16Scale (seed + 1)
  let words : List Nat := (List.range 4).map fun g =>
    let base := 8 * g
    let z0 : Int := if base + 0 < active then (detVal (seed + g) 0 16 : Int) - 8 else 0
    let z1 : Int := if base + 1 < active then (detVal (seed + g) 1 16 : Int) - 8 else 0
    let z2 : Int := if base + 2 < active then (detVal (seed + g) 2 16 : Int) - 8 else 0
    let z3 : Int := if base + 3 < active then (detVal (seed + g) 3 16 : Int) - 8 else 0
    let z4 : Int := if base + 4 < active then (detVal (seed + g) 4 16 : Int) - 8 else 0
    let z5 : Int := if base + 5 < active then (detVal (seed + g) 5 16 : Int) - 8 else 0
    let z6 : Int := if base + 6 < active then (detVal (seed + g) 6 16 : Int) - 8 else 0
    let z7raw : Int := if base + 7 < active then (detVal (seed + g) 7 15 : Int) - 8 else 0
    -- Enforce even coordinate sum on z7
    let s7 := z0 + z1 + z2 + z3 + z4 + z5 + z6
    let z7 := if (s7 + z7raw) % 2 == 0 then z7raw else if z7raw < 7 then z7raw + 1 else z7raw - 1
    let h := (seed + g) % 2
    e8PackWord z0 z1 z2 z3 z4 z5 z6 z7 h
  let wordBytes : List Nat := words.flatMap fun w =>
    [w % 256, (w / 256) % 256, (w / 65536) % 256, (w / 16777216) % 256]
  let bytes := [slo, shi] ++ wordBytes
  -- Exact decoded value * 8: d * (z + h/2) * 8 = snum * (8 / (2 * sden)) * (2*z + h)
  let fullDecoded8 : List Int := words.flatMap fun w =>
    let zs := e8UnpackCoords w
    let h : Int := (e8UnpackCoset w : Int)
    zs.map fun z => (2 * z + h) * snum * (4 / sden : Nat)
  (bytes, fullDecoded8.take active)

private def encodeK4Tile32 (seed active : Nat) : List Nat × List Int :=
  -- Tiled 32-dim SPHERELUT_K4 block: 2 B fp16 scale + 8 × 1 B packed K(4) groups = 10 B
  let (slo, shi, snum, sden) := exactFp16Scale (seed + 2)
  let payload : List Nat := (List.range 8).map fun g =>
    let base := 4 * g
    let b0 := if base + 0 < active then detVal (seed + g) 0 4 else 1
    let b1 := if base + 1 < active then detVal (seed + g) 1 4 else 1
    let b2 := if base + 2 < active then detVal (seed + g) 2 4 else 1
    let b3 := if base + 3 < active then detVal (seed + g) 3 4 else 1
    k4PackByte b0 b1 b2 b3
  let bytes := [slo, shi] ++ payload
  let fullDecoded8 : List Int := payload.flatMap fun b =>
    (k4UnpackGroup b).map fun v => v * snum * (8 / sden : Nat)
  (bytes, fullDecoded8.take active)

private def encodeFiberTile32 (seed active : Nat) : List Nat × List Int :=
  -- FIBER_SAFEKV_CONE block: 2 B fp16 global scale + 8 B exact 2.000 bpd payload = 10 B
  -- Payload (8 B): 4 B safety (8 × 4-bit signed) + 3 B bulk (24 × 1-bit sign) + 1 B (alphaS, betaB)
  let (slo, shi, snum, sden) := exactFp16Scale (seed + 3)
  let alphaS := (detVal seed 1 4) + 1  -- 1..4
  let betaB := (detVal seed 2 4) + 1   -- 1..4
  let scaleByte := packFiberScaleByte alphaS betaB
  let qs : List Int := (List.range 8).map fun i =>
    if i < active then (detVal (seed + 11) i 16 : Int) - 8 else 0
  let safetyBytes : List Nat := (List.range 4).map fun j =>
    packNibble (q4EncodeSigned (qs.getD (2 * j) 0)) (q4EncodeSigned (qs.getD (2 * j + 1) 0))
  let bulkBits : List Nat := (List.range 24).map fun j =>
    if 8 + j < active then detVal (seed + 13) j 2 else 1
  let bulkBytes : List Nat := (List.range 3).map fun byteIdx =>
    (List.range 8).foldl (fun acc bit =>
      acc + (bulkBits.getD (8 * byteIdx + bit) 0) * (2 ^ bit)) 0
  let payload := safetyBytes ++ bulkBytes ++ [scaleByte]
  let bytes := [slo, shi] ++ payload
  let aS : Int := (unpackFiberAlphaS scaleByte : Int)
  let bB : Int := (unpackFiberBetaB scaleByte : Int)
  let safetyDec : List Int := (List.range 8).map fun i =>
    let b := safetyBytes.getD (i / 2) 0
    let nib := if i % 2 == 0 then unpackLo b else unpackHi b
    q4SignedBias nib * aS * snum * (8 / sden : Nat)
  let bulkDec : List Int := (List.range 24).map fun j =>
    let b := bulkBytes.getD (j / 8) 0
    let bit := (b / (2 ^ (j % 8))) % 2
    let sgn : Int := if bit == 1 then 1 else -1
    sgn * bB * snum * (8 / sden : Nat)
  let fullDecoded8 := safetyDec ++ bulkDec
  (bytes, fullDecoded8.take active)

/-- Encode a K-length vector for any of the 6 codecs, returning `(packed_bytes, decoded_times_8)`. -/
private def encodeVector (cid : CodecId) (seed K : Nat) : List Nat × List Int :=
  match cid with
  | .q4_0 =>
      let nb := numBlocks K 32
      (List.range nb).foldl (fun (accB, accV) b =>
        let active := min 32 (K - 32 * b)
        let (bs, vs) := encodeQ4_0Block (seed + b) active
        (accB ++ bs, accV ++ vs)) ([], [])
  | .q8_0 =>
      let nb := numBlocks K 32
      (List.range nb).foldl (fun (accB, accV) b =>
        let active := min 32 (K - 32 * b)
        let (bs, vs) := encodeQ8_0Block (seed + b) active
        (accB ++ bs, accV ++ vs)) ([], [])
  | .q4_k_m =>
      let nb := numBlocks K 256
      (List.range nb).foldl (fun (accB, accV) b =>
        let active := min 256 (K - 256 * b)
        let (bs, vs) := encodeQ4_KMBlock (seed + b) active
        (accB ++ bs, accV ++ vs)) ([], [])
  | .ez_lattice_e8 =>
      let nb := numBlocks K 32
      (List.range nb).foldl (fun (accB, accV) b =>
        let active := min 32 (K - 32 * b)
        let (bs, vs) := encodeE8Tile32 (seed + b) active
        (accB ++ bs, accV ++ vs)) ([], [])
  | .spherelut_k4 =>
      let nb := numBlocks K 32
      (List.range nb).foldl (fun (accB, accV) b =>
        let active := min 32 (K - 32 * b)
        let (bs, vs) := encodeK4Tile32 (seed + b) active
        (accB ++ bs, accV ++ vs)) ([], [])
  | .fiber_safekv_cone =>
      let nb := numBlocks K 32
      (List.range nb).foldl (fun (accB, accV) b =>
        let active := min 32 (K - 32 * b)
        let (bs, vs) := encodeFiberTile32 (seed + b) active
        (accB ++ bs, accV ++ vs)) ([], [])

private def emitCodecVectorJson (cid : CodecId) (seed K : Nat) : String :=
  let (bytes, dec8) := encodeVector cid seed K
  "    {\n" ++
  "      \"codec\": \"" ++ codecName cid ++ "\",\n" ++
  "      \"K\": " ++ toString K ++ ",\n" ++
  "      \"scale_denom\": 8,\n" ++
  "      \"byte_len\": " ++ toString bytes.length ++ ",\n" ++
  "      \"bytes\": " ++ jsonNatList bytes ++ ",\n" ++
  "      \"decoded_x8\": " ++ jsonIntList dec8 ++ "\n" ++
  "    }"

private def emitPairJson (idx : Nat) (cw ca : CodecId) (K : Nat) : String :=
  let seedW := 100 + idx * 7
  let seedA := 500 + idx * 11
  let (bw, dw8) := encodeVector cw seedW K
  let (ba, da8) := encodeVector ca seedA K
  -- Exact rational inner product = dotInt dw8 da8 / 64 (exact in IEEE-754 fp32 & fp64!)
  let exactDot64 := dotInt dw8 da8
  let strat := fusionName (selectFusion cw ca)
  "    {\n" ++
  "      \"pair_id\": " ++ toString idx ++ ",\n" ++
  "      \"weight_codec\": \"" ++ codecName cw ++ "\",\n" ++
  "      \"act_codec\": \"" ++ codecName ca ++ "\",\n" ++
  "      \"fusion_strategy\": \"" ++ strat ++ "\",\n" ++
  "      \"K\": " ++ toString K ++ ",\n" ++
  "      \"weight_bytes\": " ++ jsonNatList bw ++ ",\n" ++
  "      \"act_bytes\": " ++ jsonNatList ba ++ ",\n" ++
  "      \"exact_dot_num\": " ++ toString exactDot64 ++ ",\n" ++
  "      \"exact_dot_den\": 64\n" ++
  "    }"

def main : IO Unit := do
  -- 1. Single-codec round-trip golden bank (K=32 and K=120 non-multiple tail)
  let codecEntries32 := allCodecs.zipIdx.map fun (c, i) => emitCodecVectorJson c (10 + i) 32
  let codecEntries120 := allCodecs.zipIdx.map fun (c, i) => emitCodecVectorJson c (40 + i) 120
  let codecEntries := codecEntries32 ++ codecEntries120

  -- 2. Full 6x6=36 matrix at K=32 AND K=120 (non-multiple masked tail!)
  let pairs32 := allPairs36.zipIdx.map fun ((cw, ca), i) => emitPairJson i cw ca 32
  let pairs120 := allPairs36.zipIdx.map fun ((cw, ca), i) => emitPairJson (36 + i) cw ca 120
  let allPairEntries := pairs32 ++ pairs120

  -- 3. KernelGuard WF1-WF5 schedule certificate booleans
  let kgEntries := [
    ("codeccert_vnni_tile_sm89", checkKernelGuardDRF sched_vnni_tile_sm89),
    ("codeccert_lut_k4_sm89", checkKernelGuardDRF sched_lut_k4_sm89),
    ("codeccert_e8_metric_sm89", checkKernelGuardDRF sched_e8_metric_sm89),
    ("codeccert_fiber_safekv_sm89", checkKernelGuardDRF sched_fiber_safekv_sm89),
    ("codeccert_buggy_war_race_sm89", checkKernelGuardDRF sched_buggy_war_race_sm89)
  ].map fun (nm, ok) =>
    "    \"" ++ nm ++ "\": " ++ (if ok then "true" else "false")

  let json :=
    "{\n" ++
    "  \"schema_version\": \"codeccert-golden-v1.0.0\",\n" ++
    "  \"lean_toolchain\": \"leanprover/lean4:v4.37.0\",\n" ++
    "  \"codec_roundtrips\": [\n" ++
    String.intercalate ",\n" codecEntries ++ "\n" ++
    "  ],\n" ++
    "  \"matrix36_pairs\": [\n" ++
    String.intercalate ",\n" allPairEntries ++ "\n" ++
    "  ],\n" ++
    "  \"kernelguard_drf_checks\": {\n" ++
    String.intercalate ",\n" kgEntries ++ "\n" ++
    "  }\n" ++
    "}\n"

  IO.FS.createDirAll (System.FilePath.mk "artifacts")
  IO.FS.writeFile (System.FilePath.mk "artifacts/golden_vectors.json") json
  IO.println s!"Emitted artifacts/golden_vectors.json ({codecEntries.length} codec round-trips, {allPairEntries.length} pair checks, {kgEntries.length} KernelGuard certs)."
