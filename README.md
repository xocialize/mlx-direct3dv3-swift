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

`Training.swift` and `d3d-train` are the training-readiness code (P5, below); `Tools/regression.sh` replays the
CUDA goldens as a regression suite.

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
- **After evict,** MLX active and cache return to 0. Up to v0.3.0 the process could still keep 13-25 GB
  resident: libmalloc's large-allocation cache, holding the blocks the CPU mesh stage freed, resident and dirty,
  where phys_footprint and the engine count them (not Metal; corrected in AB-R-1277). Since v0.3.1 marching cubes,
  hole fill and the simplifier keep their large temporaries in mmap memory (`MappedBuffer`, sorted by a stable
  radix sort), which goes back to the system when freed. At the token cap, after evict went from 19.74 to 2.32 GB
  at res512 and from 25.65 to 3.89 GB at res1024, with byte-identical meshes; peak above prepare went from 25.73
  to 21.50 GB at res1024 (AB-T-0756). What is left (2-3.3 GB) is still libmalloc's cache; a host that wants it
  back too can set `MallocLargeCache=0` in its environment (an app can use `LSEnvironment`).
- **Diagnostics:** `D3D_FOOTPRINT=1` prints phys_footprint after each mesh step; `D3D_DUMP_MC=<dir>` writes the
  marching-cubes input of each stage, and `d3d-gate --mode replay --mc-in <file>` reruns the CPU tail from it
  without the model.

**P4 results (task AB-T-0756):**
- **Engine path matches the direct path:** an engine-driven run writes the same mesh as `d3d-gate`, byte for byte, for the
  shoes at 1024 and the dress at 1536. Both also match P3's outputs byte for byte, so the P4 core changes
  (I/O from Data, resident denoisers, cancellation) leave the 1024 and 1536 paths unchanged.
- **In the MLXEngine3D app** (Release, sandboxed, driven with AppProbe), the dress ran as TRELLIS.2 in `yUpFront`
  (395 s, 437,524 faces, frame reported `yUpFront`), then eviction, then Direct3D-V3 res1024 (prepare 2.7 s).
  Front lacing is on the front only, with the lace hem and straps, matching the CUDA chain.

## Training readiness (P5, AB-R-1278)

Upstream has not released its training code. `Training.swift` and `d3d-train` are what the inference code implies,
kept apart from the gated inference path (inference never sets `D3DTraining.active`).

**The objective.** x0-prediction: `x_t = t * x0 + (1 - t) * noise` with t in [0, 1], the model sees `1000 * t` and
returns x0. CFG drops the image to zeros. `d3d-train --mode objective` confirms it on the pretrained 1024 denoiser
(16k tokens of the dress golden):

| t | x0 MSE (after clip) | pre-clip MSE | read as noise | read as velocity | no image |
|---|---|---|---|---|---|
| 0.05 | 0.0128 | 0.0142 | 1.73 | 3.84 | 0.0131 |
| 0.50 | 0.00093 | 0.0036 | 1.77 | 3.93 | 0.00087 |
| 0.95 | 0.00004 | 0.0027 | 1.77 | 3.93 | 0.00004 |

- The target has variance 0.46, and 54% of it sits at the ±1 clamp.
- **Loss after the clip.** The model pushes saturated values out to about ±1.2. Its pre-clip error never falls below
  0.0027, so it was not trained with a pre-clip loss on targets clamped to ±1. `x0Loss` and
  `blockwiseX0LossAndGrad` therefore default to the loss after the clip; `clipPrediction: false` gives the smooth
  pre-clip loss.
- **The image barely matters at 1024.** The token set already carries the shape.
- **Still unknown:** the t distribution, the condition drop rate, loss weighting, and whether upstream's targets ran
  past ±1.

**Training code** (`Training.swift`):
- `trainingForward`: the same math as the forward pass, with the output before the clip.
- `blockwiseX0LossAndGrad`: a hand-driven backward. The forward stores each block's input and evaluates block by
  block. The backward walks the decoder, then the blocks in reverse, then the embedders, one `vjp` per segment,
  evaluated before the next. Use this one.
- `checkpointed`: gradient checkpointing through MLX's autograd. It is correct, but MLX schedules one large backward
  graph and keeps every block's recomputed activations alive for the weight gradients. A full fine-tune at 16k
  tokens passed 48 GB with it, against 17.9 GB blockwise.
- `LoRALinear` / `applyLoRA`: rank r on every block's attention and MLP projections (220 layers). LoRA math runs in fp32.

**Gradients are right.**
- **`d3d-train --mode gradcheck`** runs a tiny random SparseDiT in true fp32, depth 5, head dim 96 as released,
  4 heads, so two per window set.
  - With two heads per set, self-attention runs MLX's fused backward, as the released 8-per-set configs do.
    It built 45k fused calls and 21k written-out ones (windows of 8 queries or fewer).
  - Blockwise, checkpointed and plain autograd agree to 4.7e-7 over all 169 parameters.
  - LoRA gradients satisfy the chain rule against the base-weight gradient to 1e-6.
  - Finite differences on 14 tensors, one or more from every part of the model, match to 1.6e-3 or better; the gate is 1e-2.
  - `--tiny-heads 2` (one head per set, all written out) passes too, with finite differences up to 5.6e-3 on
    x_embedder.
- **On the real 1024 denoiser** (`--mode step --compare 1`, 4k tokens of the dress, TF32 off):
  - The blockwise backward equals checkpointed autograd bit for bit (fp32 full fine-tune, fp32 LoRA and bf16
    LoRA): both run the same recomputed kernels.
  - Against plain autograd, which runs a different graph, the worst difference is 9.3e-7 (fp32 LoRA).
- **Kernels on their own:** MLX's fused attention backward matches written-out attention to 5e-7
  (`--mode sdpa`); the fast layer-norm and RMS-norm backwards match to 1e-7 (`--mode norms`).

**Cost of a step** (`d3d-train --mode step`): the 1024 denoiser on the dress golden (coords, DINOv3 context, final
SDF as x0), bf16 weights, blockwise backward, one AdamW update. Times are forward plus backward per step; peaks are
MLX peaks. Single runs on a shared Mac, not timing receipts.

| Tokens | Full fine-tune (1.52 B) | LoRA rank 16 (16.6 M) |
|---|---|---|
| 8,000 | 7.3 s, 15.1 GB | 9.2 s, 7.4 GB |
| 16,000 | 16.3 s, 17.9 GB | 18.1 s, 10.7 GB |
| 32,000 | 38.9 s, 26.6 GB | 40.3 s, 17.7 GB |
| 64,641 (the whole dress) | 50.3 s, 44.4 GB | 59.0 s, 31.8 GB |

- The full fine-tune holds 11.6 GB between steps: bf16 weights, bf16 AdamW moments and the gradients. LoRA
  peaks 7.2 to 12.6 GB lower; about 8.6 GB of that is optimizer state and gradients it doesn't keep.
- LoRA steps were 1.4 to 8.7 s slower at every size (single runs). The cause wasn't measured.
- **A bf16 full fine-tune does not train.** After one AdamW step at lr 1e-5 (`--mode train --lora 0`), 84% of the
  update had rounded away: 15.6% of the weights changed, and each change was a whole bf16 step, larger than the update
  meant. Every fixed evaluation loss got worse; the dress at t 0.5 went from 0.0032 to 0.0061. The bf16 full fine-tune
  rows above therefore measure memory and time only. A real full fine-tune needs fp32 weights. Measured with `--dtype fp32`:
  - 22.9 GB held between steps;
  - 16k tokens: 33.9 GB MLX peak (36.6 GB phys), about 14 s per step;
  - 32k tokens: 47.1 GB MLX peak (50.7 GB phys), about 34 s per step.

  A whole garment in one fp32 step was not attempted: crop to about 32k tokens.
- **LoRA trains in bf16.** The adapters are fp32, so 42% of their elements changed on the first update (B starts at
  zero), and 70% of the merged weight change survives bf16 rounding.

**MLX traps found on the way** (all in the code comments):
- **TF32.** MLX runs fp32 matmuls as TF32 by default (`MLX_ENABLE_TF32=1`), giving about 1e-3 relative error. That
  is the size of the gradient bugs a check is looking for, so the check modes set `MLX_ENABLE_TF32=0`.
- **`Module.update(parameters:)` writes in place.** It overwrites the module's existing arrays, so a list taken from
  the module changes with it. Probes that nudge weights must work on copies.
- **Short queries under autograd.** Under autograd, attention with ≤ 8 queries throws, because MLX's vector kernel
  gives no logsumexp. Such windows are written out.
- **One head, a window at an offset.** With one head, a window's slice is a row-contiguous view at an offset, and
  MLX's fused attention backward ignores the offset (`--mode windows --heads 1 --lens 8,40`). Single-head attention
  is written out under training. The released configs use 8 heads per window set, which are copied and unaffected.

**Regression suite** (`Tools/regression.sh quick|full`):
- It replays CUDA goldens (the oracle's own noise and stage inputs) and gates on forward cosine ≥ 0.9995 and mesh
  F ≥ 0.99 at one voxel and ≥ 0.995 at τ 0.005, thresholds taken from the measured replays.
- A replay is the per-checkpoint gate because single CUDA runs differ across seeds far more (F 0.899–0.971 at
  τ 0.005, AB-R-1276).
- `quick` replays the dress at 1024, about 6 min. It reproduces P3's replay exactly: the same vertex counts at both
  stages, and the same F and chamfer. `full` adds the shoes, example 6 and the 1536 stage, about 50 min in all
  (the 1536 stage is 34 min at a 25.4 GB MLX peak).
  - The full tier passes (AB-R-1278). The shoes and 1536 also give exactly P3's replay scores.
  - Example 6's s512 F is 0.9909, close to the 0.99 gate.
- The skirt, top and hair have no noise goldens; they are covered only by seed-variance bands.

**Weights out** (`Export.swift`, `exportDenoiser`):
- Writes a snapshot-shaped folder: `shape_transformers_1024/{config.json, model.safetensors}`, the other stages
  symlinked to the base, `model_index.json` and `LICENSE` copied. `--weights`, the engine package and the oracle job
  load it unchanged. It refuses to write inside a Hugging Face snapshot.
- Keys go back to upstream's names, and tensors are fp32 with the release's keys, shapes and dtypes, or nothing is written.
- **LoRA is merged against the base file's own fp32 tensors**, so every tensor the adapter doesn't touch is copied bit
  for bit. The adapter is also saved on its own (`adapter.safetensors`, `adapter.json` with rank, base revision and
  the merge report).
- **`d3d-train --mode export-check`:**
  - Exporting the unchanged model is bit-exact (664 of 664 tensors).
  - Its regression replay gives a byte-identical GLB.
  - With a non-zero adapter, the merged model's prediction matches the adapter model's to 4.4e-7.

**Training loop** (`d3d-train --mode train`):
- Contiguous slab crops of the oracle goldens' 1024 tokens, with CUDA's final latents as targets. Assumed: t ~ U(0, 1),
  the image dropped 10% of the time.
- It tracks one fixed (noise, t) batch per golden, with ex6 held out, then exports.
- These targets are CUDA's own samples, so a run is a mechanics test, not a fine-tune that teaches anything.
- 60 LoRA steps at 16k tokens took 613 s at a 10.8 GB MLX peak. The fixed-batch losses moved a little and noisily:
  shoes at t 0.05 went from 0.0528 to 0.0427, and the held-out ex6 from 0.0686 to 0.0653.
- **Judged by `Tools/regression.sh full1024 --weights <export>`:** the 512 stage is untouched and replays identically.
  The 1024 stage fails every one-voxel gate (F 0.80 to 0.92), while F at τ 0.005 stays at 0.994 or better.
  - The image-free prediction moved most, with cos 0.962 against 0.993 for the conditioned one. That fits training
    with a guessed 10% image drop.
  - So the gates see even a short fine-tune on the model's own outputs. A real fine-tune must be judged against goldens
    made from itself.

**Not done yet, for when the training materials land:**
- **Goldens from a fine-tuned checkpoint.** Replays against the released goldens measure drift from base, not quality.
  `launch.sh` forwards `D3D_WEIGHTS_REPO` / `D3D_WEIGHTS_REV` to the oracle job, which swaps the denoiser download only;
  re-sync the script with `./launch.sh inputs` first.
  - Doing this means uploading a checkpoint to Hugging Face and paying for a job: untried.
- **Real data and recipe.** SDF targets from watertight garment meshes (truncation and sign convention unknown), the t
  distribution, the drop rate, a schedule.

## Garment training samples from VRoid avatars (`Tools/garments`)

Turns rigged VRM avatars into training samples: one per garment, with its shell targets in the 1024 stage's token
layout and its picture. Scripts only; no meshes, renders or avatars are in this repo. Respect each avatar's own
licence: the pilot used only VRMs whose terms allow modification.

**1. Extract** (`vroid_garments_blender.py`, Blender 5, headless, with the VRM add-on enabled):
```
Blender -b -noaudio --python-exit-code 1 -P Tools/garments/vroid_garments_blender.py -- LIST.json OUT_DIR [--res 1024] [--subdivide N]
```
- Imports each VRM in its rest pose, without the MToon outline modifiers.
- VRoid keeps garments as material slots on the `Body` mesh: `*_Tops_NN_CLOTH`, `*_Bottoms_NN_CLOTH`,
  `*_Onepiece_NN_CLOTH`. Each found category becomes its own mesh.
- Renders it alone from the front at 1024 px with a transparent background (`render.png`), and writes a multilayer
  EXR with the normal pass (`render.exr`).
- `garment.npz`: Blender-world vertices, triangles, per-corner UVs, material per triangle, each slot's alpha mask, and
  the camera.
- `--subdivide N` adds a Catmull-Clark Subdivision Surface modifier (N levels, limit surface, smooth shading, UVs
  smoothed with boundaries kept) before rendering and exporting, so the render and the exported mesh are the same
  smooth surface. VRoid garments are low-poly and their renders shade them smooth; without it the targets keep the
  facets the picture doesn't show. Level 2 turns a median 1,600-triangle garment into about 39,000 triangles.
- **Slot names don't reliably name the garment.** A "tops" slot can hold a whole dress, and a "onepiece" slot can be
  just arm warmers. Filter by size and silhouette, not by name.

**2. Build targets** (`garment_samples.py build OUT_DIR [--shard i/n] [--only NAME] [--force]`):
- Cuts away the parts the texture's alpha mask hides (VRoid draws frills and hems with alpha, at cutoff 0.5).
- Moves the mesh to the pipeline's frame, yUpFront (Blender (x, y, z) to (x, z, -y)), and normalises it as the
  pipeline does: centred, largest extent 1.9, times 0.5.
- **Shell targets:** `clamp(K * (udf - h) * (V - 1), -1, 1)`, where udf is the unsigned distance to the garment
  surface, h = 1/512 of the unit cube (2 voxels at 1024), and **K = 0.5**. Tokens are the patches whose cubes cross
  the surface, dilated as the inference voxelizer dilates them.
  - K comes from rebuilding CUDA's own final latents from its decoded mesh (`garment_samples.py gate-golden`):
    on the dress golden, K = 0.5 gives MSE 0.0055 at 512 and 0.0051 at 1024, sign agreement 0.999.
  - h comes from the dress golden: its shells are about 2 voxels thick at 1024 (63% of runs saturate) and about
    1 voxel at 512.
- Checks per garment:
  - the kept surface points' silhouette against the render's alpha (IoU, precision, recall);
  - marching cubes on the 512 targets gives the garment back (F at h + 1 voxel).
- Writes `sample.safetensors` (`s512_coords`, `s512_x0`, `s1024_coords`, `s1024_x0`), `sample.json` (the checks), a
  normal map in the model's convention (`normal.png`: OpenGL camera space, colour (n + 1) / 2), and `shell.glb`.

**3. Encode and train** (`d3d-train`):
- `--mode context --garments ROOT`: DINOv3 contexts for `render.png` and `normal.png`
  (`context_rgb.safetensors`, `context_normal.safetensors`), with inference's preprocessing.
- `--mode sanity --garments ROOT --names ... --cond rgb|normal [--noises N]`: x0 loss with the sample's own image,
  no image, another sample's image, the target mirrored and the target turned 180°, plus the shell bias at t 0.3.
- `--mode train --garments ROOT --train @list --holdout @list --cond rgb|normal [--eval-train N]`: the training
  loop on garment samples.

**Pilot results (AB-R-1280), 94 garments from 50 avatars:**
- The alpha cut raises the median silhouette IoU from 0.943 to 0.976. Marching cubes gives every garment back
  (F ≥ 0.971). 84 of 94 pass a size and silhouette filter.
- **The raw targets are faceted.** VRoid garments are low-poly and the renders shade them smooth: the target
  surface's normals miss the render's normal map by a median 6.0° (90th percentile 14°) across the 94 garments.
  On those targets, garment images make the released model's prediction worse at the 1024 stage, even an exact
  orthographic normal render of the true shell: per-run means of 1.1% to 5.5% worse than no image at t 0.3 (6–9% on
  the three garments of the orthographic test).
- **Subdivided (`--subdivide 2`), the targets match the render and the model reads the normal map.**
  - The normal error drops to a median 1.1° (90th percentile 3.4°), better on all 94 garments.
  - The same 84 garments pass the filter. Outline overlap against the original render rises from a median 0.976 to
    0.981; the worst garment loses 0.029.
  - Normal maps, 16 garments, 3 noises each, against no image:

    | Targets | Own image better (t 0.3) | Own image better (t 0.05) | Mean change, t 0.05 / 0.3 / 0.5 |
    |---|---|---|---|
    | Faceted | 0 of 16 | 2 of 16 | +3.0% / +4.1% / +5.7% |
    | Subdivided | 9 of 16 | 12 of 16 | −5.8% / 0.0% / +2.7% |

    t is the clean fraction (`x_t = t · x0 + (1 − t) · ε`), so t 0.05 is the noisiest level, where a model that
    reads its image gains most. The own image also beats another garment's on 11 of 16 (was 1) and the target
    turned 180° on 13 of 16 (was 8). Relative to no image, 15 of 16 garments improve over their faceted version at
    t 0.05.
  - Still limited. The image doesn't help at t 0.5. At t 0.3 the own image wins on 8 of the 10 other garments but
    only 1 of the six held-out ones, which were hand-picked; why is not known.
  - Normal maps against RGB, same 12 garments and noise: normal −6.8 / −1.8 / +0.8%, RGB −0.2 / +0.5 / +1.7%
    (t 0.05 / 0.3 / 0.5). The refine lane feeds the RGB picture at inference and has no normal predictor (upstream
    uses Qwen, which is excluded), so conditioning on normal maps needs one.
  - The no-image loss changes too: mean 0.01186 / 0.00135 / 0.00050 faceted against 0.00965 / 0.00151 / 0.00062
    subdivided (t 0.05 / 0.3 / 0.5).
  - The rank-16 LoRA (`garments-lora16-300`) was trained on the faceted targets with RGB and hasn't been retested.
  - Smoothing in Python first didn't help as much. Normals from PN triangles still jump at the triangle edges, and
    an interpolating Loop surface overshoots. An approximating Loop surface came closest (a median of about 2° on
    4 garments), but it moves the outline away from a render of the original mesh. Subdividing in Blender keeps the
    render and the target the same surface.
- On upstream's example 6 our normal convention is read correctly and the palette doesn't matter. That test can't
  rank normal maps against RGB, because its target came from a run conditioned on the normal map.
- A rank-16 LoRA, 300 steps on 76 garments, halves the held-out loss at t 0.5. It is mostly a shape prior: another
  garment's image works about as well as the right one.

**TRELLIS.2 training data** (for fine-tuning the image-to-mesh stage):
- `vroid_garments_blender.py ... --views 16` renders 16 condition views per garment the way TRELLIS.2's
  `data_toolkit/render_cond.py` samples cameras (Hammersley directions, field of view 10–70°), with the garment's own
  toon materials, and writes upstream's `transforms.json`. Run `garment_samples.py cutmesh` first: the views frame
  on the alpha-cut garment's box (`cut_bbox.json`), because some garments hide most of their mesh with alpha.
- `garment_samples.py cutmesh OUT_DIR` cuts the texture's alpha into the triangles (split up to three times along
  the cut), for tools that take a mesh rather than surface points.
- `trellis2_dataset.py OUT_DIR DATASET_DIR --avatars LIST.json` lays the garments out as data_toolkit does after its
  mesh and render stages, so upstream's dual-grid and latent stages run on it unchanged. The held-out split groups
  near-copies: VRoid garments are often one template mesh with another texture.

**4. Judge** (`judge_garment.py SAMPLE_DIR MESH.glb ...`): Chamfer, F at 2 and 4 voxels and the front-view normal
error against the true shell, after a bounding-box alignment.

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
