# mlx-direct3dv3-swift

This is a Swift and MLX port of [Direct3D-V3](https://github.com/DreamTechAI/Direct3D-V3), a sparse-SDF refiner. It
takes an RGBA reference image and a coarse mesh in Direct3D-V3's frame, and returns a detailed mesh. Each stage
(512, then 1024, then 1536) voxelizes the previous mesh, conditions on DINOv3 ViT-H/16+ features, samples the sparse
SDF with SparseDiT (15 x0 steps, CFG 4), and extracts the mesh with sparse marching cubes plus hole filling.

Phases P0 to P4 of `mlxengine-3d/DEV/Direct3DV3/PLAN.md` (task AB-T-0756) are done: the port is gated against CUDA, and
`Direct3DV3Kit` is an MLXEngine package that ran in the MLXEngine3D app. Garments are the target. In v1 the
coarse input is TRELLIS.2 output, used as it comes, with no VecShape (decision AB-D-0322).

## Layout

The files follow upstream's layout: `Models/` holds `SparseAtten`, `SparseDiT`, `Decoder`, `ImageEncoder` and
`Checkpoint`; `Schedulers/X0PredictionSampler`; `Utils/` holds `Voxelization`, `SparseMC`, `FillHoles`, `Image`
and `Mesh`; `Pipeline.swift` is the entry point.

`Direct3DV3Kit` is the MLXEngine package (configuration, lanes, footprint, `Direct3DV3Package`), and
`d3d-engine-gate` checks it offline and drives it through MLXServeEngine (`e2e`).

`d3d-gate` checks each part against the P1 CUDA goldens, which are on DEV_VOL1 under
`Evidence/direct3dv3-oracle-2026-12-12/`. Convert them first with `Tools/goldens_to_safetensors.py`.

```
swift build -c release
.build/release/d3d-gate --mode <partition|dino|forward|sample|mesh|image|pipeline|bench|simplify|tokens> --golden <run>/golden_st --stage 512
```

Every mode runs under a hard memory cap (`--max-gb`), because several sessions share this Mac (AB-L-0342).

## Status: the port against CUDA (AB-R-1274, AB-R-1275, AB-R-1276)

- **Gates against the CUDA goldens:** every stage passes. The dress golden replay at 1024 in bf16 gives F 0.9964
  at τ 0.001 against CUDA's mesh.
- **Default dtype:** bf16 (upstream's path). One 1024 forward pass (106k tokens) takes 18.4 s at a 14 GB MLX peak.
- **Garments at 1024 (TRELLIS.2 input):** about 5 to 11 min each, 10 to 16 GB MLX peak.
  - All four agree with CUDA within seed variance. The shoes golden replay gives F 0.9971 at one voxel
    (AB-R-1276).
- **1536:** runs, in 42 min at a 23 GB MLX peak for the dress. The 1536 stage matches a CUDA golden replay:
  F 0.9980 at one voxel (`--start-stage 1536`).
- **Output:** reduced to 4M faces with the pyfqmr port, which is bit-exact against `Simplify.h` without FMA
  (`Tools/simplify_harness.cpp`).

## Engine package: Direct3DV3Kit (P4)

`Direct3DV3Package` is an `imageTo3D` refiner on contract 1.71.0 (mlx-engine-swift 0.87.0+). Surface
`direct3dv3-refine`, modes `res512` / `res1024` / `res1536`.

- **Input:** the picture and a **required guide mesh in the shared `yUpFront` frame** (glTF Y-up, front toward
  +Z), declared as `ImageTo3DGuideMeshSupport(frames: [.yUpFront], required: true)`. The engine refuses a request
  with no guide mesh, or one in another frame, before admission. The package also refuses `additionalViews`.
  A picture with no usable alpha goes through the configuration's `matting` hook, and without one it is refused.
- **Output:** a GLB (positions and faces, no vertex colours) in `yUpFront`, reduced to `targetFaces` (4M by
  default). Upstream normalises the mesh to an extent of about 1.9, so a host that composites it with the guide
  mesh re-fits it.
- **metaData:** `seed` and `targetFaces` (0 means no reduction) only. Any other key is refused.
- **Where the guide mesh comes from:** TRELLIS.2 (mlx-trellis2-swift 0.20.0+) with `frame: .yUpFront`. A host
  chains the two as two calls, naming each package (default routing ignores declarations, AB-T-0750). The
  frame was checked by construction: upstream o_voxel `to_glb` and Trellis2Kit's `yUp` both swap axes to
  (x, z, -y), and the oracle showed Direct3D-V3 takes the CUDA TRELLIS.2 GLB as it is. A guide mesh in the
  wrong orientation fails silently (front detail on both sides), which is why the frame is named.
- **Guide-mesh bytes are caller input.** `loadCoarse(data:)` throws on malformed GLB and never traps.
  `d3d-engine-gate` checks every truncation, a byte flip at every offset, and hostile JSON.
- **Lanes:** `Direct3DV3Configuration.lane(mode)` keeps DINOv3 and the denoisers up to that tier resident.
  The engine fetches the weights from the pinned upstream snapshots (`WeightSourcing`):
  `wushuang98/Direct3D-V3-1.1` and the gated `facebook/dinov3-vith16plus-pretrain-lvd1689m`.
- **Cancellation:** polled at every sampler step and at each stage seam.

```
swift build -c release
.build/release/d3d-engine-gate                      # offline: C0-C13, refusals, malformed GLB, MAT, CAN
.build/release/d3d-engine-gate e2e --image <rgba.png> --guide <yUpFront.glb> --mode res1024 \
    --weights-dir <Direct3D-V3-1.1 snapshot> --dino-dir <dinov3 snapshot> --out out.glb --max-gb 40
```

**Footprint (measured through MLXServeEngine, phys_footprint, bf16):**

| Lane | Resident declared (measured after prepare) | Activation declared | Measured above prepare at the token ceiling |
|---|---|---|---|
| res512 | 5.75 GB (4.36) | 27 GB | 25.16 GB (40-shell guide, 175,616 tokens) |
| res1024 | 8.80 GB (7.41) | 27 GB | 25.73 GB (same guide) |
| res1536 | 11.85 GB (10.45) | 27 GB | 25.97 GB (TRELLIS.2 dress, 178,750 tokens at 1536) |

- **Activation is the same for every tier.** Each stage is capped at `maxTokens` (180,000) and stages run
  one after another. The peak is the denoiser's first CFG step at the cap; the CPU mesh stage stays near
  1.3 GB of heap. A garment well under the cap peaks lower: the shoes at 1024 rose 8.1 GB. Raising
  `maxTokens` scales the declared activation linearly; that scaling is unmeasured.
- **After evict,** MLX active and cache return to 0 and the heap to 0.1 GB, but the process keeps about
  20 GB of Metal pages mapped until the OS reclaims them or the process exits (AB-L-0081). A host
  planning co-residency after a ceiling run should not assume the floor is back.

**P4 results (task AB-T-0756):**
- **Engine path matches the direct path:** an engine-driven run writes the same mesh as `d3d-gate`, byte for byte, for the
  shoes at 1024 and the dress at 1536. Both also match P3's outputs byte for byte, so the P4 core changes
  (I/O from Data, resident denoisers, cancellation) leave the 1024 and 1536 paths unchanged.
- **In the MLXEngine3D app** (Release, sandboxed, driven with AppProbe), the dress ran as TRELLIS.2 in `yUpFront`
  (395 s, 437,524 faces, frame reported `yUpFront`), then eviction, then Direct3D-V3 res1024 (prepare 2.7 s).
  Front lacing is on the front only, with the lace hem and straps, matching the CUDA chain.

## Differences from upstream

- **Attention:** MLX's fused attention in place of flash-attn varlen, one call per window. MLX takes head_dim 96 (the
  NAX kernel in bf16 on M5), so nothing materialises the score matrix. `SparseAttentionOptions` can still split
  queries into chunks under a budget; the result is exact at any chunk size.
- **Decoder:** the 4-channel LayerNorm and pixel MLP are written over channel slices under `compile` (same math, but
  no row reductions or K = 4 matmuls over 512 rows per token).
- **Voxelizer:** on the CPU, with a 1-voxel bounding margin in place of the kernel's 9, and no dense grid. The
  output is the same voxel set.
- **Noise:** MLX's RNG cannot reproduce torch's generator. `NoiseSource.golden` replays the oracle's draws for
  gates.
- **Not ported:** BiRefNet (pass an RGBA cutout).

See `THIRD_PARTY_LICENSES.md`. DINOv3 is gated and its licence goes with any build that runs it.
