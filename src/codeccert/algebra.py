"""Typed Composable Quantization Codec Algebra & 6x6=36 Fusion Planner.

Mirrors the formally verified Lean 4.37.0 specification in `lean/CodecAlgebra.lean`
and `lean/FusedMatMulSoundness.lean`.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum


class CodecId(StrEnum):
    Q4_0 = "Q4_0"
    Q4_K_M = "Q4_K_M"
    Q8_0 = "Q8_0"
    EZ_LATTICE_E8 = "EZ_LATTICE_E8"
    SPHERELUT_K4 = "SPHERELUT_K4"
    FIBER_SAFEKV_CONE = "FIBER_SAFEKV_CONE"


class FusionStrategy(StrEnum):
    VNNI_FACTORED_TILE = "VNNI_FACTORED_TILE"
    DEQUANT_FREE_LUT_GATHER = "DEQUANT_FREE_LUT_GATHER"
    METRIC_FOLDED_LATTICE = "METRIC_FOLDED_LATTICE"
    FIBERED_ORTHOGONAL_SPLIT = "FIBERED_ORTHOGONAL_SPLIT"


ALL_CODECS: tuple[CodecId, ...] = (
    CodecId.Q4_0,
    CodecId.Q4_K_M,
    CodecId.Q8_0,
    CodecId.EZ_LATTICE_E8,
    CodecId.SPHERELUT_K4,
    CodecId.FIBER_SAFEKV_CONE,
)


@dataclass(frozen=True)
class QuantizerSpec:
    symmetric: bool
    has_min_offset: bool
    uses_coset: bool
    uses_lut: bool
    has_safety_fiber: bool


@dataclass(frozen=True)
class IntReprSpec:
    bits: int
    min_val: int
    max_val: int


@dataclass(frozen=True)
class BitPackerSpec:
    block_elems: int
    packed_bytes: int
    header_bytes: int
    payload_bytes: int
    tile_packed_bytes: int  # Bytes per tiled SIMD block (32 or 256 elems)

    def __post_init__(self) -> None:
        if self.block_elems <= 0:
            raise ValueError("block_elems must be positive")
        if self.packed_bytes != self.header_bytes + self.payload_bytes:
            raise ValueError("packed_bytes must equal header_bytes + payload_bytes")


@dataclass(frozen=True)
class TileLayoutSpec:
    tile_elems: int
    align_bytes: int


@dataclass(frozen=True)
class CodecSpec:
    codec_id: CodecId
    family: str
    quantizer: QuantizerSpec
    int_repr: IntReprSpec
    packer: BitPackerSpec
    layout: TileLayoutSpec
    bits_per_dim_payload: float

    @property
    def tile_elems(self) -> int:
        return self.layout.tile_elems

    @property
    def tile_bytes(self) -> int:
        return self.packer.tile_packed_bytes


CODEC_SPECS: dict[CodecId, CodecSpec] = {
    CodecId.Q4_0: CodecSpec(
        codec_id=CodecId.Q4_0,
        family="incumbent_ggml",
        quantizer=QuantizerSpec(True, False, False, False, False),
        int_repr=IntReprSpec(4, -8, 7),
        packer=BitPackerSpec(32, 18, 2, 16, 18),
        layout=TileLayoutSpec(32, 2),
        bits_per_dim_payload=4.0,
    ),
    CodecId.Q4_K_M: CodecSpec(
        codec_id=CodecId.Q4_K_M,
        family="incumbent_ggml",
        quantizer=QuantizerSpec(False, True, False, False, False),
        int_repr=IntReprSpec(4, 0, 15),
        packer=BitPackerSpec(256, 144, 16, 128, 144),
        layout=TileLayoutSpec(256, 16),
        bits_per_dim_payload=4.0,
    ),
    CodecId.Q8_0: CodecSpec(
        codec_id=CodecId.Q8_0,
        family="incumbent_ggml",
        quantizer=QuantizerSpec(True, False, False, False, False),
        int_repr=IntReprSpec(8, -128, 127),
        packer=BitPackerSpec(32, 34, 2, 32, 34),
        layout=TileLayoutSpec(32, 2),
        bits_per_dim_payload=8.0,
    ),
    CodecId.EZ_LATTICE_E8: CodecSpec(
        codec_id=CodecId.EZ_LATTICE_E8,
        family="constellation_geometric",
        quantizer=QuantizerSpec(True, False, True, False, False),
        int_repr=IntReprSpec(4, -8, 7),
        # Core unit: 4 B / 8-dim (4.0 bpd); tiled 32-dim block: 2 B fp16 scale + 16 B = 18 B
        packer=BitPackerSpec(8, 4, 0, 4, 18),
        layout=TileLayoutSpec(32, 4),
        bits_per_dim_payload=4.0,
    ),
    CodecId.SPHERELUT_K4: CodecSpec(
        codec_id=CodecId.SPHERELUT_K4,
        family="constellation_geometric",
        quantizer=QuantizerSpec(True, False, False, True, False),
        int_repr=IntReprSpec(2, -3, 3),
        # Core unit: 1 B / 4-dim (2.0 bpd); tiled 32-dim block: 2 B fp16 scale + 8 B = 10 B
        packer=BitPackerSpec(4, 1, 0, 1, 10),
        layout=TileLayoutSpec(32, 1),
        bits_per_dim_payload=2.0,
    ),
    CodecId.FIBER_SAFEKV_CONE: CodecSpec(
        codec_id=CodecId.FIBER_SAFEKV_CONE,
        family="constellation_geometric",
        quantizer=QuantizerSpec(True, False, False, False, True),
        int_repr=IntReprSpec(2, -8, 7),
        # Core payload: 8 B / 32-dim = 2.000 bpd exact; tiled block with 2 B fp16 scale = 10 B
        packer=BitPackerSpec(32, 8, 1, 7, 10),
        layout=TileLayoutSpec(32, 8),
        bits_per_dim_payload=2.0,
    ),
}


def num_blocks(k: int, tile_elems: int) -> int:
    if k < 0:
        raise ValueError(f"k must be non-negative, got {k}")
    if tile_elems <= 0:
        raise ValueError(f"tile_elems must be positive, got {tile_elems}")
    if k == 0:
        return 0
    return (k + tile_elems - 1) // tile_elems


def tail_active(k: int, tile_elems: int) -> int:
    if k <= 0:
        return 0
    r = k % tile_elems
    return tile_elems if r == 0 else r


def total_tile_bytes(k: int, codec: CodecId) -> int:
    spec = CODEC_SPECS[codec]
    return num_blocks(k, spec.tile_elems) * spec.tile_bytes


def select_fusion(weight_codec: CodecId, act_codec: CodecId) -> FusionStrategy:
    """Total fusion strategy planner matching Lean `CodecCert.Fusion.selectFusion`."""
    if weight_codec == CodecId.SPHERELUT_K4 or act_codec == CodecId.SPHERELUT_K4:
        return FusionStrategy.DEQUANT_FREE_LUT_GATHER
    if weight_codec == CodecId.EZ_LATTICE_E8 or act_codec == CodecId.EZ_LATTICE_E8:
        return FusionStrategy.METRIC_FOLDED_LATTICE
    if weight_codec == CodecId.FIBER_SAFEKV_CONE or act_codec == CodecId.FIBER_SAFEKV_CONE:
        return FusionStrategy.FIBERED_ORTHOGONAL_SPLIT
    return FusionStrategy.VNNI_FACTORED_TILE


@dataclass(frozen=True)
class FusionPlan:
    weight_codec: CodecId
    act_codec: CodecId
    strategy: FusionStrategy
    lean_soundness_theorem: str
    kernelguard_schedule: str


_STRATEGY_THEOREM: dict[FusionStrategy, tuple[str, str]] = {
    FusionStrategy.VNNI_FACTORED_TILE: (
        "CodecCert.Fusion.vnni_factored_tile_sound",
        "codeccert_vnni_tile_sm89",
    ),
    FusionStrategy.DEQUANT_FREE_LUT_GATHER: (
        "CodecCert.Fusion.lut_gather_tile_sound",
        "codeccert_lut_k4_sm89",
    ),
    FusionStrategy.METRIC_FOLDED_LATTICE: (
        "CodecCert.Fusion.metric_folded_e8_tile_sound",
        "codeccert_e8_metric_sm89",
    ),
    FusionStrategy.FIBERED_ORTHOGONAL_SPLIT: (
        "CodecCert.Fusion.fiber_split_tile_sound",
        "codeccert_fiber_safekv_sm89",
    ),
}


def plan_fusion(weight_codec: CodecId, act_codec: CodecId) -> FusionPlan:
    strat = select_fusion(weight_codec, act_codec)
    thm, sched = _STRATEGY_THEOREM[strat]
    if weight_codec == CodecId.Q4_K_M and strat == FusionStrategy.VNNI_FACTORED_TILE:
        thm = "CodecCert.Fusion.vnni_q4km_factored_sound"
    return FusionPlan(
        weight_codec=weight_codec,
        act_codec=act_codec,
        strategy=strat,
        lean_soundness_theorem=thm,
        kernelguard_schedule=sched,
    )


def all_codec_pairs_36() -> list[tuple[CodecId, CodecId]]:
    return [(cw, ca) for cw in ALL_CODECS for ca in ALL_CODECS]
