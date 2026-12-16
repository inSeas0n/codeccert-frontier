import CodecAlgebra
import IncumbentCodecs
import GeometricCodecs
import FusedMatMulSoundness
import KernelScheduleCert

/-!
# VerifyAxioms — Complete Axiom Audit for CodecCert v1.0.0

Prints kernel axiom dependencies for every public theorem across all 5 modules.
Must report zero `sorryAx`, zero `Lean.ofReduceBool`, zero `Lean.trustCompiler`,
and zero custom axioms.
-/

-- Module 1: CodecAlgebra
#print axioms CodecCert.compose_roundtrip
#print axioms CodecCert.buffer_bounds_safe
#print axioms CodecCert.compose_bounds
#print axioms CodecCert.numBlocks_cover
#print axioms CodecCert.tailActive_bounds
#print axioms CodecCert.k120_block_counts
#print axioms CodecCert.dotInt_scale_left
#print axioms CodecCert.dotInt_scale_right
#print axioms CodecCert.dotInt_add_left
#print axioms CodecCert.dotInt_sub_left
#print axioms CodecCert.dotInt_const_left
#print axioms CodecCert.dotInt_append
#print axioms CodecCert.dotInt_zero_pad_right
#print axioms CodecCert.RatExact.eqv_refl
#print axioms CodecCert.RatExact.le_refl
#print axioms CodecCert.RatExact.absVal_nonneg
#print axioms CodecCert.RatExact.triangle_envelope

-- Module 2: IncumbentCodecs
#print axioms CodecCert.Incumbent.nibble_pack_range
#print axioms CodecCert.Incumbent.nibble_pack_unpack_lo
#print axioms CodecCert.Incumbent.nibble_pack_unpack_hi
#print axioms CodecCert.Incumbent.q4_signed_bounds
#print axioms CodecCert.Incumbent.q4_signed_roundtrip
#print axioms CodecCert.Incumbent.q4_encode_range
#print axioms CodecCert.Incumbent.q4_0_budget_exact
#print axioms CodecCert.Incumbent.packScalesK4_byte_range
#print axioms CodecCert.Incumbent.getScaleMinK4_range
#print axioms CodecCert.Incumbent.q4km_scale_min_roundtrip
#print axioms CodecCert.Incumbent.q4km_subblock_dot_factor
#print axioms CodecCert.Incumbent.q4_k_m_budget_exact
#print axioms CodecCert.Incumbent.encodeInt8_range
#print axioms CodecCert.Incumbent.decodeInt8_range
#print axioms CodecCert.Incumbent.int8_roundtrip
#print axioms CodecCert.Incumbent.q8_0_budget_exact
#print axioms CodecCert.Incumbent.dotInt_abs_bound
#print axioms CodecCert.Incumbent.vnni_i32_no_overflow_q8_q8
#print axioms CodecCert.Incumbent.vnni_i32_no_overflow_q4_q8
#print axioms CodecCert.Incumbent.vnni_maddubs_i16_safe_u4_i8
#print axioms CodecCert.Incumbent.vnni_maddubs_i16_u8_overflow_witness

-- Module 3: GeometricCodecs
#print axioms CodecCert.Geometric.unpackNibblesRec_packNibblesRec
#print axioms CodecCert.Geometric.packNibblesRec_bound
#print axioms CodecCert.Geometric.e8PackWord_lt_u32
#print axioms CodecCert.Geometric.e8_unpack_always_even_parity
#print axioms CodecCert.Geometric.e8_pack_unpack_roundtrip
#print axioms CodecCert.Geometric.e8_metric_value_folding
#print axioms CodecCert.Geometric.ez_lattice_e8_budget_exact
#print axioms CodecCert.Geometric.k4PackByte_lt_256
#print axioms CodecCert.Geometric.k4_level_antisymmetric
#print axioms CodecCert.Geometric.k4_lut_sign_fold
#print axioms CodecCert.Geometric.k4_lut_folded_eq_full
#print axioms CodecCert.Geometric.k4_pack_unpack_roundtrip
#print axioms CodecCert.Geometric.k4_dequant_free_lut_dot
#print axioms CodecCert.Geometric.spherelut_k4_budget_exact
#print axioms CodecCert.Geometric.projSafety_length
#print axioms CodecCert.Geometric.projBulk_length
#print axioms CodecCert.Geometric.fiber_orthogonal_zero_bleed
#print axioms CodecCert.Geometric.fiber_safety_invariant_under_bulk_error
#print axioms CodecCert.Geometric.fiber_split_dot_exact
#print axioms CodecCert.Geometric.fiber_scale_byte_roundtrip
#print axioms CodecCert.Geometric.fiber_safekv_budget_exact

-- Module 4: FusedMatMulSoundness
#print axioms CodecCert.Fusion.matrix36_cardinality
#print axioms CodecCert.Fusion.vnni_factored_tile_sound
#print axioms CodecCert.Fusion.vnni_q4km_factored_sound
#print axioms CodecCert.Fusion.lut_gather_stream_sound
#print axioms CodecCert.Fusion.lut_gather_tile_sound
#print axioms CodecCert.Fusion.metric_folded_e8_tile_sound
#print axioms CodecCert.Fusion.fiber_split_tile_sound
#print axioms CodecCert.Fusion.differential_roundoff_envelope
#print axioms CodecCert.Fusion.nonvacuity_q4_0
#print axioms CodecCert.Fusion.nonvacuity_q4_k_m
#print axioms CodecCert.Fusion.nonvacuity_ez_lattice_e8
#print axioms CodecCert.Fusion.nonvacuity_spherelut_k4
#print axioms CodecCert.Fusion.nonvacuity_fiber_safekv

-- Module 5: KernelScheduleCert
#print axioms CodecCert.KernelGuard.checkKernelGuardDRF_sound
#print axioms CodecCert.KernelGuard.cert_vnni_tile_sm89
#print axioms CodecCert.KernelGuard.cert_lut_k4_sm89
#print axioms CodecCert.KernelGuard.cert_e8_metric_sm89
#print axioms CodecCert.KernelGuard.cert_fiber_safekv_sm89
#print axioms CodecCert.KernelGuard.buggy_war_race_rejected
