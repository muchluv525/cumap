# Dense reconstruction

cuMAP uses the COLMAP dense workspace and existing commands. CUDA PatchMatch runs after image undistortion. The CPU fuses depth maps, and the mesh texturer selects views and bakes an atlas. These stages do not depend on which bundle adjustment solver produced the sparse model.

## What changed

- **CUDA PatchMatch** samples the same views with replacement. Within a batch of up to 16 draws, it computes the matching cost once per distinct view and replays all contributions in their original order. Candidates at the same depth share their geometric check. Very small windows with at most three sampled pixels per side retain the original per-draw path to preserve numerical results. Each sweep now reads the random states from the corresponding edge of the original map, avoiding a full random-state allocation and rotation.
- **Stereo fusion** reuses scratch buffers per worker and skips invalid depth seeds in preloaded maps. The bounded cache still resolves maps on demand so eviction cannot invalidate a retained pointer.
- **Texture mapping** compares projected areas before running CGAL occlusion tests. Smoothing rechecks proposed views against the same projection and occlusion criteria. This removes the table that previously took one byte per face per image.

## CUDA sweep and memory optimization

On the 12-image South Building subset below, the two-pass PatchMatch command took **44.94 s**. The baseline was cuMAP [6da86fe](https://github.com/muchluv525/cumap/commit/6da86fe4edaf96ab14bd7a76aa2b081702e2d65a), which already reuses repeated view samples. Both builds ran sequentially on the same RTX 4070 Ti SUPER, each with fresh output directories.

| Measurement | 6da86fe | Optimized | Speedup |
|:--|--:|--:|--:|
| PatchMatch command, wall time | 133.38 s | 44.94 s | 2.97× |
| Photometric pass, CUDA timers | 59.50 s | 19.87 s | 2.99× |
| Geometric pass, CUDA timers | 69.57 s | 20.77 s | 3.35× |

The [per-image CUDA times](patch-match.csv) cover initialization and the sweeps inside each PatchMatch run. The wall clock also includes application startup, workspace preparation inside the command and output files. The two pass times are parts of that total. This is one paired run at 1024 × 766 with 11 source views, radius 5, step 1, 15 draws and 5 iterations.

Peak sampled dedicated GPU memory was **429.3 MiB** before and **371.3 MiB** after (13.5% lower). We sampled the Windows GPU Process Memory dedicated usage counter for each PatchMatch process (603 and 203 observations). Short allocation peaks may fall between samples. These numbers include the GPU runtime.

- **Concurrent proposals.** A control warp performs the random draws and accumulates costs in their original order. Four other warps score the candidate depth and normal pairs in parallel. Tiny windows retain a single warp. Backward probability updates run independently per source view, with consecutive lanes accessing consecutive columns.
- **Volume rotation.** A padded 32 × 32 tile gives consecutive global reads and writes. One kernel launch rotates the layers together. The sweep rotates the current selection probabilities into the previous volume, freeing the current selection buffer to receive the rotated costs. The next backward pass overwrites the old costs. This keeps the three full-size volumes in use throughout the sweeps.
- **Random state.** The initialization kernel draws the original depths and normals in the same sequence. Only edge states survive across sweeps, including shared corners. The 1024 × 766 workspace now reserves 3,580 states per reference image, down from 784,384.

All **76 files** matched by SHA-256, including the depth and normal maps, consistency graphs, single-worker fused point cloud and visibility file, and the textured mesh and atlas from a fixed mesh. Eight additional tests covered partial tiles, one-source views, both window steps, and samples on either side of the 16-draw batch boundary. Results are specific to these builds, inputs and hardware.

## Earlier comparison on the South Building subset

This comparison uses cuMAP [bdb8eb9](https://github.com/muchluv525/cumap/commit/bdb8eb911619294cb4553be153fc0df55fd5edaa) as the baseline. The [incremental SfM measurements](benchmarks.md) use a separate protocol. This is a small Windows test on an RTX 4070 Ti SUPER with a native Release build, CUDA 12.8, CGAL and OpenMP. It covers 12 images from [South Building](https://colmap.github.io/datasets.html), `P1180141.JPG` through `P1180152.JPG`. The sparse model contains 2,244 points and one shared `SIMPLE_RADIAL` camera. `image_undistorter --max_image_size 1024` produced a `PINHOLE` workspace at 1024 × 766. All times start after undistortion.

| Operation | Before | After | Speedup |
|:--|--:|--:|--:|
| CUDA PatchMatch | 195.59 s | 149.22 s | 1.31× |
| Single-thread fusion | 4.296 s | 4.008 s | 1.07× |
| Mesh texturing | 0.606 s | 0.555 s | 1.09× |
| View selection within texturing | 65.48 ms | 27.18 ms | 2.41× |

[Raw times](dense-measurements.csv) include the command wall times and the measured portions of fusion and texturing. The two inner intervals run from the start of fusion to its point count and from the start of view selection to the assigned-face count.

PatchMatch runs both passes once in a fresh workspace for each executable. The reference image has 11 source views, a window radius of 5, step 1, 15 samples and 5 iterations. Whole-command times include process startup and file I/O. The two executables ran sequentially, with no build or other benchmark running at the same time. Fusion and texturing use five alternating pairs after one warm-up per build. The two medians use identical depth maps and a fixed 18,150-face Poisson mesh respectively. View selection is timed separately from log timestamps inside the texture command. The mesh came from `poisson_mesher --PoissonMeshing.depth 9`. Both texturing runs assigned views to 17,539 faces and produced a 2048 × 728 atlas. The mesh generation algorithm is unchanged.

The SHA-256 checks matched for 24 depth maps, 24 normal maps, 24 consistency graphs, the 123,797-point cloud, its visibility file, the textured mesh and the PNG atlas. Fusion uses a single worker for this test because parallel visitation order can change which pixels get merged. Byte equality applies to this workload and build. The proportion of repeated draws varies with view overlap, and performance can change with the GPU, image size and number of source views.

## Compare two local builds

Use a complete COLMAP workspace produced by `image_undistorter`. Both executables must have their runtime libraries available. Supply the same triangle mesh to measure texturing. Omit `--mesh` to stop after fusion.

```powershell
python -B tools/cumap/compare_dense.py --baseline old/cumap.exe --candidate studio/cumap.exe --workspace dense --mesh meshed.ply --output comparison
```

The [comparison script](../../tools/cumap/compare_dense.py) copies the undistorted images, sparse model and two configuration files into fresh directories. It skips existing depth maps when copying inputs, records times and SHA-256 hashes in `results.json`, and exits with a failure if outputs differ. Choose a new output directory each time. A smaller test with `--maps-only --samples 17 --iterations 2 --max-image-size 193` crosses a sampling batch boundary and exercises partial thread blocks.
