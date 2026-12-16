import CodecAlgebra

/-!
# KernelScheduleCert — Pure-Init Lean 4.37.0 `KernelGuard` `WF1`–`WF5` DRF Schedule Certificates

Formalizes happens-before barrier discipline (`WF1`–`WF5`) for statically emitted
zero-header CUDA `sm_89` tiled quantization kernels:
- `WF1`: Zero `threadIdx`-divergent barriers (`uniformBarriers = true`, warp-multiple `blockDim`).
- `WF2`: Read-After-Write (RAW) shared-memory hazard freedom (barrier between write and subsequent read).
- `WF3`: Write-After-Read (WAR) shared-memory hazard freedom (post-broadcast `__syncthreads()` before slot reuse).
- `WF4`: Static shared-memory bounds safety (`slot < sharedSlots` and `sharedSlots * 4 ≤ 49152` bytes).
- `WF5`: Warp-shuffle active mask (`0xFFFFFFFF`) and CTA warp count bounds (`32 ≤ blockDim ≤ 1024`).

Certifies all 4 emitted `sm_89` kernel schedule templates statically (0 B GPU execution in Phase 1).
-/

namespace CodecCert.KernelGuard

/-- Abstract memory/barrier operations in a CUDA CTA schedule. -/
inductive ScheduleOp where
  | sharedWrite (slot : Nat)
  | sharedRead (slot : Nat)
  | syncThreads (uniform : Bool)
  | warpShuffleReduce (mask : Nat)
  deriving DecidableEq, Repr

/-- Static CUDA `sm_89` CTA schedule descriptor. -/
structure KernelSchedule where
  name : String
  blockDim : Nat
  sharedSlots : Nat
  ops : List ScheduleOp
  deriving DecidableEq, Repr

/-- Barrier-epoch state tracking pending writes (for RAW) and pending reads (for WAR) per slot. -/
structure EpochState where
  pendingWrites : List Nat
  pendingReads : List Nat
  deriving DecidableEq, Repr

/-- `WF1`: Every barrier is uniform (zero `threadIdx`-divergent `__syncthreads()`). -/
def wf1Ops : List ScheduleOp → Bool
  | [] => true
  | .syncThreads u :: rest => u && wf1Ops rest
  | _ :: rest => wf1Ops rest

def WF1 (s : KernelSchedule) : Prop :=
  wf1Ops s.ops = true ∧ 0 < s.blockDim ∧ s.blockDim % 32 = 0

/-- `WF2`: RAW hazard freedom — no `sharedRead slot` while `slot` has an unsynchronized write. -/
def wf2Step (st : EpochState) : List ScheduleOp → Bool
  | [] => true
  | .sharedWrite slot :: rest =>
      wf2Step { st with pendingWrites := slot :: st.pendingWrites } rest
  | .sharedRead slot :: rest =>
      if st.pendingWrites.contains slot then false
      else wf2Step { st with pendingReads := slot :: st.pendingReads } rest
  | .syncThreads true :: rest =>
      wf2Step { pendingWrites := [], pendingReads := [] } rest
  | .syncThreads false :: _ => false
  | .warpShuffleReduce _ :: rest => wf2Step st rest

def WF2 (s : KernelSchedule) : Prop :=
  wf2Step { pendingWrites := [], pendingReads := [] } s.ops = true

/-- `WF3`: WAR hazard freedom — no `sharedWrite slot` reusing a slot with an unsynchronized read
    (enforces mandatory post-broadcast `__syncthreads()` before next pass overwrites `s_red[0]`). -/
def wf3Step (st : EpochState) : List ScheduleOp → Bool
  | [] => true
  | .sharedWrite slot :: rest =>
      if st.pendingReads.contains slot then false
      else wf3Step { st with pendingWrites := slot :: st.pendingWrites } rest
  | .sharedRead slot :: rest =>
      wf3Step { st with pendingReads := slot :: st.pendingReads } rest
  | .syncThreads true :: rest =>
      wf3Step { pendingWrites := [], pendingReads := [] } rest
  | .syncThreads false :: _ => false
  | .warpShuffleReduce _ :: rest => wf3Step st rest

def WF3 (s : KernelSchedule) : Prop :=
  wf3Step { pendingWrites := [], pendingReads := [] } s.ops = true

/-- `WF4`: Shared-memory slot bounds safety (`slot < sharedSlots` and `≤ 48 KiB` static `sm_89` limit). -/
def wf4Ops (cap : Nat) : List ScheduleOp → Bool
  | [] => true
  | .sharedWrite slot :: rest => decide (slot < cap) && wf4Ops cap rest
  | .sharedRead slot :: rest => decide (slot < cap) && wf4Ops cap rest
  | _ :: rest => wf4Ops cap rest

def WF4 (s : KernelSchedule) : Prop :=
  wf4Ops s.sharedSlots s.ops = true ∧ s.sharedSlots * 4 ≤ 49152

/-- `WF5`: Warp-shuffle active mask is full `0xFFFFFFFF` (`4294967295`) and `32 ≤ blockDim ≤ 1024`. -/
def wf5Ops : List ScheduleOp → Bool
  | [] => true
  | .warpShuffleReduce mask :: rest => decide (mask = 4294967295) && wf5Ops rest
  | _ :: rest => wf5Ops rest

def WF5 (s : KernelSchedule) : Prop :=
  wf5Ops s.ops = true ∧ 32 ≤ s.blockDim ∧ s.blockDim ≤ 1024

/-- Combined `KernelGuard` `WF1`–`WF5` Data-Race-Free (DRF) certificate predicate. -/
def KernelGuardDRF (s : KernelSchedule) : Prop :=
  WF1 s ∧ WF2 s ∧ WF3 s ∧ WF4 s ∧ WF5 s

/-- Decidable `KernelGuard` `WF1`–`WF5` checker. -/
def checkKernelGuardDRF (s : KernelSchedule) : Bool :=
  wf1Ops s.ops &&
  decide (0 < s.blockDim) &&
  decide (s.blockDim % 32 = 0) &&
  wf2Step { pendingWrites := [], pendingReads := [] } s.ops &&
  wf3Step { pendingWrites := [], pendingReads := [] } s.ops &&
  wf4Ops s.sharedSlots s.ops &&
  decide (s.sharedSlots * 4 ≤ 49152) &&
  wf5Ops s.ops &&
  decide (32 ≤ s.blockDim) &&
  decide (s.blockDim ≤ 1024)

/-- Soundness of the executable `KernelGuard` checker with respect to `WF1`–`WF5`. -/
theorem checkKernelGuardDRF_sound (s : KernelSchedule)
    (h : checkKernelGuardDRF s = true) : KernelGuardDRF s := by
  unfold checkKernelGuardDRF at h
  simp only [Bool.and_eq_true, decide_eq_true_eq] at h
  rcases h with ⟨⟨⟨⟨⟨⟨⟨⟨⟨h1, h2⟩, h3⟩, h4⟩, h5⟩, h6⟩, h7⟩, h8⟩, h9⟩, h10⟩
  exact ⟨⟨h1, h2, h3⟩, h4, h5, ⟨h6, h7⟩, ⟨h8, h9, h10⟩⟩

/-! ## Certified `sm_89` Schedule Templates for All 4 CodecCert Lowering Families -/

/-- Template 1: VNNI/dp4a tiled `Q4_0`/`Q4_K_M`/`Q8_0` multi-pass broadcast + reduction schedule. -/
def sched_vnni_tile_sm89 : KernelSchedule :=
  { name := "codeccert_vnni_tile_sm89"
    blockDim := 128
    sharedSlots := 64
    ops := [
      .sharedWrite 0,
      .sharedWrite 1,
      .syncThreads true,
      .sharedRead 0,
      .sharedRead 1,
      .warpShuffleReduce 4294967295,
      .syncThreads true,
      .sharedWrite 0,
      .syncThreads true,
      .sharedRead 0
    ] }

/-- Template 2: Dequantization-free `SPHERELUT_K4` shared-LUT preload + warp-reduce schedule. -/
def sched_lut_k4_sm89 : KernelSchedule :=
  { name := "codeccert_lut_k4_sm89"
    blockDim := 128
    sharedSlots := 128
    ops := [
      .sharedWrite 0,
      .sharedWrite 1,
      .sharedWrite 2,
      .syncThreads true,
      .sharedRead 0,
      .sharedRead 1,
      .sharedRead 2,
      .warpShuffleReduce 4294967295,
      .syncThreads true,
      .sharedWrite 0,
      .syncThreads true,
      .sharedRead 0
    ] }

/-- Template 3: Metric-folded `EZ_LATTICE_E8` coset-sum preload + warp-reduce schedule. -/
def sched_e8_metric_sm89 : KernelSchedule :=
  { name := "codeccert_e8_metric_sm89"
    blockDim := 128
    sharedSlots := 64
    ops := [
      .sharedWrite 0,
      .syncThreads true,
      .sharedRead 0,
      .warpShuffleReduce 4294967295,
      .syncThreads true,
      .sharedWrite 0,
      .syncThreads true,
      .sharedRead 0
    ] }

/-- Template 4: Orthogonal fiber-split `FIBER_SAFEKV_CONE` dual-slot safety/bulk schedule. -/
def sched_fiber_safekv_sm89 : KernelSchedule :=
  { name := "codeccert_fiber_safekv_sm89"
    blockDim := 128
    sharedSlots := 96
    ops := [
      .sharedWrite 0,
      .sharedWrite 1,
      .syncThreads true,
      .sharedRead 0,
      .sharedRead 1,
      .warpShuffleReduce 4294967295,
      .syncThreads true,
      .sharedWrite 0,
      .sharedWrite 1,
      .syncThreads true,
      .sharedRead 0,
      .sharedRead 1
    ] }

/-- Adversarial buggy schedule omitting the post-broadcast `__syncthreads()` before slot-0 overwrite (WAR race). -/
def sched_buggy_war_race_sm89 : KernelSchedule :=
  { name := "codeccert_buggy_war_race_sm89"
    blockDim := 128
    sharedSlots := 64
    ops := [
      .sharedWrite 0,
      .syncThreads true,
      .sharedRead 0,
      .warpShuffleReduce 4294967295,
      -- MISSING `.syncThreads true` HERE -> WAR race on slot 0!
      .sharedWrite 0,
      .syncThreads true,
      .sharedRead 0
    ] }

theorem cert_vnni_tile_sm89 : KernelGuardDRF sched_vnni_tile_sm89 :=
  checkKernelGuardDRF_sound sched_vnni_tile_sm89 (by decide)

theorem cert_lut_k4_sm89 : KernelGuardDRF sched_lut_k4_sm89 :=
  checkKernelGuardDRF_sound sched_lut_k4_sm89 (by decide)

theorem cert_e8_metric_sm89 : KernelGuardDRF sched_e8_metric_sm89 :=
  checkKernelGuardDRF_sound sched_e8_metric_sm89 (by decide)

theorem cert_fiber_safekv_sm89 : KernelGuardDRF sched_fiber_safekv_sm89 :=
  checkKernelGuardDRF_sound sched_fiber_safekv_sm89 (by decide)

/-- Proves that omitting the post-broadcast `__syncthreads()` provably violates `WF3` (WAR hazard). -/
theorem buggy_war_race_rejected : ¬ WF3 sched_buggy_war_race_sm89 := by
  unfold WF3
  decide

end CodecCert.KernelGuard
