# mlx-direct3dv3-swift

This is a Swift and MLX port of [Direct3D-V3](https://github.com/DreamTechAI/Direct3D-V3), a sparse-SDF refiner. It
takes an RGBA reference image and a coarse mesh in Direct3D-V3's frame, and returns a detailed mesh. Each stage
(512, then 1024, then 1536) voxelizes the previous mesh, conditions on DINOv3 ViT-H/16+ features, samples the sparse
SDF with SparseDiT (15 x0 steps, CFG 4), and extracts the mesh with sparse marching cubes plus hole filling.

Work in progress: P2 of `mlxengine-3d/DEV/Direct3DV3/PLAN.md` (task AB-T-0756). Garments are the target. In v1 the
coarse input is TRELLIS.2 output, used as it comes, with no VecShape (decision AB-D-0322).

## Layout

The files follow upstream's layout: `Models/` holds `SparseAtten`, `SparseDiT`, `Decoder`, `ImageEncoder` and
`Checkpoint`; `Schedulers/X0PredictionSampler`; `Utils/` holds `Voxelization`, `SparseMC`, `FillHoles`, `Image`
and `Mesh`; `Pipeline.swift` is the entry point.

`d3d-gate` checks each part against the P1 CUDA goldens, which are on DEV_VOL1 under
`Evidence/direct3dv3-oracle-2026-12-12/`. Convert them first with `Tools/goldens_to_safetensors.py`.

```
swift build -c release
.build/release/d3d-gate --mode <partition|dino|forward|sample|mesh|image|pipeline> --golden <run>/golden_st --stage 512
```

Every mode runs under a hard memory cap (`--max-gb`), because several sessions share this Mac (AB-L-0342).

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
