# Third-party licences

The files under `Sources/Direct3DV3` are ports of Direct3D-V3, so they keep its MIT terms. The rest (`Direct3DV3Kit`,
the gates, `Tools/`) is Xocialize's, MIT (`LICENSE`). Its licence is in
`LICENSE-Direct3D-V3` (Copyright (c) 2026 Direct3D-V3 contributors) and must ship with any build.

| What | Licence | Where it enters |
|---|---|---|
| Direct3D-V3 (DreamTechAI/Direct3D-V3 @ 9429fd8), with its `third_party/voxelization` and `third_party/fill_holes` kernels | MIT | ported source: every file under `Sources/Direct3DV3` follows the upstream file of the same name |
| pyfqmr 0.5.0 `Simplify.h` (Kramer84, @ 5aee5c3), from Sven Forstmann's Fast-Quadric-Mesh-Simplification | MIT | ported source: `Utils/Simplify.swift`, bit-exact against `Simplify.h` built without FMA contraction |
| scikit-image `CASESCLASSIC` marching-cubes table | BSD-3-Clause | the data table in `Utils/MarchingCubesTable.swift` |
| `Utils/MemoryGuard.swift` | MIT (Xocialize, from mlx-ultratex-swift) | vendored source |
| mlx-swift | MIT (Apple / ml-explore) | package dependency |
| mlx-engine-swift 0.87.0+ (MLXToolKit, MLXServeCore, MLXServeConformance) | MIT (Xocialize) | package dependency: `Direct3DV3Kit` and `d3d-engine-gate` |
| Pillow (HPND), PyTorch (BSD-3-Clause) | — | `Utils/Image.swift` re-implements Pillow's 8-bit bilinear resample and torch's antialiased bicubic so that inputs match upstream's bytes. No code is copied from either. |

## Weights: not in this repository

A run needs these from their publishers:

- **Direct3D-V3-1.1** (`wushuang98/Direct3D-V3-1.1`): MIT.
- **DINOv3 ViT-H/16+** (`facebook/dinov3-vith16plus-pretrain-lvd1689m`): the gated **DINOv3 License**
  (`LicenseRef-DINOv3`). It is admitted under the same terms as TRELLIS.2 (decision AB-D-0322), so its notice
  goes with any build that runs it.

Not used: VecShape and its Tencent-licensed parts (route (a), AB-D-0322), BiRefNet (the pipeline takes an RGBA
cutout), Qwen (upstream's optional normal-map enhancer, research-only).
