import CodecAlgebra
import IncumbentCodecs
import GeometricCodecs
import FusedMatMulSoundness
import KernelScheduleCert

/-!
# CodecCert Umbrella Library (`CodecCert.lean`)

Single-import umbrella module exporting all five core theorem modules (`T1`–`T5`):
- `CodecAlgebra` (`CodecCert`)
- `IncumbentCodecs` (`CodecCert.Incumbent`)
- `GeometricCodecs` (`CodecCert.Geometric`)
- `FusedMatMulSoundness` (`CodecCert.Fusion`)
- `KernelScheduleCert` (`CodecCert.KernelGuard`)

for minimal-import `Challenge.lean` verification and multi-kernel `leanexport` replay.
-/
