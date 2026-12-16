import KernelScheduleCert

/-!
Negative control 08 (MUST FAIL elaboration, `rc = 1`):
Omitting the post-broadcast `__syncthreads()` before overwriting reused `__shared__` slot 0
causes a WAR race that fails `KernelGuard` `WF3` / `KernelGuardDRF`.
-/

open CodecCert.KernelGuard

theorem neg_08_missing_war_barrier_race :
    KernelGuardDRF sched_buggy_war_race_sm89 := by
  exact checkKernelGuardDRF_sound sched_buggy_war_race_sm89 (by decide)
