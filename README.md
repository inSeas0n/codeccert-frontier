<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/hero-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="assets/hero-light.svg">
    <img alt="codeccert-frontier — Verified Results Overview" src="assets/hero-light.svg" width="100%">
  </picture>
</p>

<!-- fleet:constellation:start -->
> **[@inSeas0n Research Constellation](https://github.com/inSeas0n)** · [Pillar II · Silicon & ML](https://jordanendres.com/systems) · `Neural & Tensor Compilers` · Related: [`SphereLUT`](https://github.com/inSeas0n/SphereLUT) · [`ez-lattice`](https://github.com/inSeas0n/ez-lattice) · [`grassmann-lora`](https://github.com/inSeas0n/grassmann-lora) · [`einsumcert-frontier`](https://github.com/inSeas0n/einsumcert-frontier) · [Agent Index](llms.txt) · [Full Catalog](https://github.com/inSeas0n/inSeas0n/blob/main/docs/CATALOG.md)
<!-- fleet:constellation:end -->

> **Preprint (7 pp, CC-BY-4.0):** [Monograph & BibTeX](https://jordanendres.com/papers/codeccert-frontier) · [Preprint PDF](https://jordanendres.com/papers/codeccert-frontier.pdf) · TeX in [`paper/`](paper/main.tex)

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25314294.svg)](https://doi.org/10.5281/zenodo.25314294)

# CodecCert (`v1.0.0`)

**Proof-Carrying Composable Quantization Codec Compiler** — unifying incumbent GGML scalar block formats (`Q4_0`, `Q4_K_M`, `Q8_0`) and Constellation geometric/lattice formats (`EZ_LATTICE_E8`, `SPHERELUT_K4`, `FIBER_SAFEKV_CONE`) across all **`6 × 6 = 36`** weight-activation pairs under Pure-`Init` Lean `4.37.0`, Z3 (`QF_BV` + `QF_NRA`), native zero-FMA AVX-512F/VNNI, and static `KernelGuard` `WF1`–`WF5` CUDA `sm_89` certificates.

> **Affiliation Disclaimer:** This work is independent research by Jordan D. Endres and is not affiliated with, endorsed by, sponsored by, or officially connected to Google LLC, Google DeepMind, or Alphabet Inc. Any references to Gemini or Google products denote third-party tools used or evaluated; all trademarks belong to their respective owners.

## Why CodecCert

Quantized tensor runtimes suffer from an `M × N` kernel-explosion problem (e.g., GGML ships tiled matmul kernels for only a fraction of weight-activation pairs) and check format pack/unpack logic primarily via random tests. `CodecCert` compiles every quantization format from a typed 4-tuple algebra `(Quantizer, IntRepr, BitPacker, TileLayout)` and lowers all `36` weight-activation pairs via 4 formally proved algebraic fusion strategies without materializing FP32 weight tensors.

## Unified 6-Codec Matrix (`36` Fused Pairs)

| Codec ID | Family | Block Size | Byte Budget | Lowering Strategy | Proved Invariants (`Lean 4.37.0` + `Z3`) |
| :--- | :--- | :---: | :---: | :--- | :--- |
| `Q4_0` | Incumbent GGML | `32` | `18 B` (`2+16`) | `VNNI_FACTORED_TILE` | Nibble pack/unpack bijection, signed bias `[-8, 7]` |
| `Q4_K_M` | Incumbent GGML | `256` (`8×32`) | `144 B` (`4+12+128`) | `VNNI_FACTORED_TILE` | Exact 12-byte 6-bit scale/min round-trip (`j=0..7`), zero shift bleed |
| `Q8_0` | Incumbent GGML | `32` | `34 B` (`2+32`) | `VNNI_FACTORED_TILE` | `int8` two's-complement bijection, `int32` VNNI non-overflow (`K <= 65536`) |
| `EZ_LATTICE_E8` | Constellation | `8` (tiled `32`) | `4 B / 8-dim` (`4.0 bpd`) | `METRIC_FOLDED_LATTICE` | Even-coordinate-sum parity, half-integer coset bit, Metric-Value Folding |
| `SPHERELUT_K4` | Constellation | `4` (tiled `32`) | `1 B / 4-dim` (`2.0 bpd`) | `DEQUANT_FREE_LUT_GATHER` | Dual-bent sign-folded 16-entry LUT (`LUT[15-i] = -LUT[i]`), zero weight muls |
| `FIBER_SAFEKV_CONE` | Constellation | `32` (`8+24`) | `8 B / 32-dim` (`2.000 bpd`) | `FIBERED_ORTHOGONAL_SPLIT` | Orthogonal safety subspace zero bulk bleed (`<P_S x, P_B e> = 0`), masked sign-add |

## Verified Results (Phase 1 — Strictly `0 B` GPU)

- **Pure-`Init` Lean `4.37.0` Proof Tower (`lean/`):** `78` public theorems across 5 modules (`CodecAlgebra`, `IncumbentCodecs`, `GeometricCodecs`, `FusedMatMulSoundness`, `KernelScheduleCert`), `0` Mathlib, `0` `sorryAx`, `0` `native_decide`, `0` `bv_decide`, `0` `grind`, audited by `VerifyAxioms.lean` + **`8 / 8`** failing `lean/neg/*.lean` controls (`rc = 1`).
- **Z3 Symbolic Cross-Check (`proofs/symbolic/verify_codeccert_z3.py`):** **`10 / 10`** paired `SAT` anti-vacuity + `UNSAT` negation proofs (`QF_BV` + `QF_NRA`), catching `6 / 6` injected mutants.
- **Cohort A — Semantic Fidelity (`Lean -> C11 / AVX-512 / Python`):** **`12 / 12`** codec round-trips and **`72 / 72`** pair checks (`36/36` at `K=32` + `36/36` at non-multiple `K=120`) match Lean-emitted `artifacts/golden_vectors.json` with **`0.0` drift**; **`36 / 36`** randomized FP32 pairs pass with `0.0` C11-vs-AVX-512 drift.
- **Cohort B — Ryzen 7 9800X3D AVX-512F/VNNI Fused-vs-Dequant (`0 B` GPU):**
  - `36`-pair matrix `(256 × 1024)`: median **`3.13×`** speedup (up to **`12.28×`**).
  - LLM-scale decode GEMV `(2048 × 4096) × Q8_0`: **`15.68×`** (`Q4_0`), **`14.77×`** (`Q4_K_M`), **`14.71×`** (`Q8_0`), **`10.23×`** (`SPHERELUT_K4`, `12.80×` compression), **`3.48×`** (`FIBER_SAFEKV_CONE`, `12.80×` compression), **`2.86×`** (`EZ_LATTICE_E8`).
- **Cohort C — Adversarial Red-Team (`ATK-01`..`ATK-12`):** **`12 / 12`** attacks blocked fail-closed (nibble swap, `-8` clamp drift, `Q4_K_M` 6-bit shift off-by-one, truncated buffer overread, VNNI `int16` saturation overflow, `K=120` poisoned tail bleed, odd `E8` parity, `K(4)` sign-fold mismatch, non-orthogonal safety bleed, missing `sm_89` WAR barrier, tampered `golden_vectors.json`, and FMA contraction drift).
- **Static `sm_89` CUDA Emitter:** Zero-header `artifacts/emitted/codeccert_sm89_kernels.cu` (`0` `#include`, `0` Phase-1 GPU launches) paired with `4 / 4` `KernelGuard` `WF1`–`WF5` DRF schedule certificates.

## Quickstart

```powershell
$env:CUDA_VISIBLE_DEVICES='-1'; $env:HIPPO_TELEMETRY='0'; $env:PYTHONUTF8='1'
uv sync --python 3.14
lake -d lean build
lake -d lean env lean -D warningAsError=true -D warn.sorry=true lean/VerifyAxioms.lean
lake -d lean env lean -D warningAsError=true -D warn.sorry=true --run lean/EmitGoldenVectors.lean
uv run --no-sync python proofs/symbolic/verify_codeccert_z3.py
uv run --no-sync python -m bench.run_all_cohorts
uv run --no-sync pytest -v
```

### Drop-In Python / NumPy / GGUF API

```python
import numpy as np
from codeccert import CodecId, CodecKVCache, CodecLinear, approximate_by

W = np.random.default_rng(0).standard_normal((64, 120)).astype(np.float32)
x = np.random.default_rng(1).standard_normal(120).astype(np.float32)

layer = CodecLinear(W, weight_codec=CodecId.SPHERELUT_K4, act_codec=CodecId.Q8_0)
y = layer(x)  # Native AVX-512F/VNNI fused LUT gather, handles non-multiple K=120

kv = CodecKVCache(head_dim=120, key_codec=CodecId.FIBER_SAFEKV_CONE)
kv.append(x, x)
scores = kv.attention_scores(x)
```

## Author, Verification & Licensing

- **Author:** Jordan D. Endres — Independent Researcher ([ORCID 0009-0007-1081-324X](https://orcid.org/0009-0007-1081-324X), [jordanendres.com](https://jordanendres.com), [@inSeas0n](https://github.com/inSeas0n)).
- **AI Assistance Disclosure:** Built with assistance from Gemini 4 Neon xHigh; all proofs, symbolic checks, native binaries, and benchmark receipts are independently machine-verified via Lean `4.37.0`, Z3 `5.5.0`, MSVC AVX-512F/VNNI, and `pytest`.
- **Licensing:** Code is licensed under **MIT** ([LICENSE](LICENSE)); formal proofs, golden vectors, and benchmark artifacts are dedicated to the public domain under **CC0-1.0** ([LICENSE-DATA-CC0](LICENSE-DATA-CC0)).
