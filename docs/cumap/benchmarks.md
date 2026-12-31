# Incremental SfM benchmarks

On three complete [COLMAP datasets](https://colmap.github.io/datasets.html), cuMAP achieved a **2.854× geometric mean speedup from photographs to a sparse model**. Both programs registered every input image in every measured end-to-end run. The largest difference between their scene-level median reprojection errors was **0.00056 px**.

[Per-seed measurements](benchmark-summary.csv) · [Test harness](../../tools/benchmark/) · [Quality thresholds](../../tools/benchmark/thresholds.yaml) · [Graham Hall](#graham-hall)

## End-to-end results

Each cell reports the median wall time in seconds, with the minimum and maximum in brackets. Each program ran five times per scene after one warm-up. Speedups divide the upstream median by the cuMAP median before rounding.

| Scene | Images | COLMAP (s) | cuMAP (s) | Speedup |
| --- | ---: | ---: | ---: | ---: |
| South Building | 128 | 241.750 [235.563–261.688] | 90.281 [89.391–91.344] | **2.678×** |
| Gerrard Hall | 100 | 195.188 [187.453–197.953] | 77.921 [74.907–85.234] | **2.505×** |
| Person Hall | 330 | 1776.078 [1752.266–1806.750] | 512.250 [509.000–519.203] | **3.467×** |

### What the three tests measure

| Test | Timed work | South Building | Gerrard Hall | Person Hall | Geometric mean |
| --- | --- | ---: | ---: | ---: | ---: |
| T3 | CUDA SIFT, exhaustive matching and incremental mapping, starting with an empty database | 2.678× | 2.505× | 3.467× | **2.854×** |
| T2 | Incremental mapping from the same upstream database, excluding the time to copy it | 5.539× | 4.585× | 6.817× | **5.573×** |
| T1 | Standalone bundle adjustment (BA) from the same perturbed model | 4.609× | 5.047× | 18.197× | **7.509×** |

Each scene has equal weight. The three tests are separate experiments. T3 includes the cost of extracting and matching features, which both programs perform on the GPU. T1 measures a single optimization problem. Its speedup alone cannot predict the total time to reconstruct a scene.

<details>
<summary>Mapper and standalone BA times, with cuNLS call counts</summary>

| Test | Scene | COLMAP median (s) | cuMAP median (s) | Accelerated / selected calls |
| --- | --- | ---: | ---: | ---: |
| T2 | South Building | 184.422 | 33.297 | 2,114 / 2,114 |
| T2 | Gerrard Hall | 153.813 | 33.547 | 1,784 / 1,784 |
| T2 | Person Hall | 1508.047 | 221.234 | 5,649 / 5,649 |
| T1 | South Building | 5.328 | 1.156 | 5 / 5 |
| T1 | Gerrard Hall | 4.891 | 0.969 | 5 / 5 |
| T1 | Person Hall | 61.125 | 3.359 | 5 / 5 |

The Person Hall T2 warm-up and part of the first upstream measurement (seed 42) overlapped with a low-priority Studio build, packaging and desktop checks. That run took 1498.047 s and remains in the sample. The size of any timing effect is unknown.

</details>

## Reconstruction quality

The table shows T3 medians for the primary sparse model. Paired numbers list COLMAP first and cuMAP second. Camera centers were aligned by a similarity transform and normalized by the upstream trajectory’s RMS radius. Reprojection errors measure image fit, and pose differences measure agreement with the reference. The datasets provide no independent survey measurements for these comparisons.

| Scene | Registered images | Reprojection RMSE (px) | Camera center RMSE / radius | Rotation difference, p95 | Accelerated / selected calls |
| --- | ---: | ---: | ---: | ---: | ---: |
| South Building | 128 / 128 | 0.8519 / 0.8521 | 0.0121% | 0.0157° | 2,116 / 2,116 |
| Gerrard Hall | 100 / 100 | 1.3761 / 1.3755 | 0.0357% | 0.0642° | 1,776 / 1,776 |
| Person Hall | 330 / 330 | 1.5818 / 1.5816 | 0.1394% | 0.1403° | 5,640 / 5,640 |

Across those three scenes and all three tests, **90 measured runs** passed the individual model checks and **45 pairs** passed comparison. The runner used upstream `model_analyzer` and `model_comparer` alongside independent geometry checks, all outside the timed intervals. cuMAP reported **19,094 of 19,094** selected calls accelerated, with zero fallbacks or solver failures. This count covers the requested solver stages only.

The [evaluation code](../../tools/benchmark/report.py) checks the following scene-level criteria, among others.

- **T2 and T3** require at least 99% of the reference registration count, 98% of the observation count and 99% median retention of registered image names. The allowed RMSE increase is the larger of 0.02 px and 3% of the reference RMSE. The p95 error allowance is the larger of 0.05 px and 5% of the reference p95.
- **Pose review** is triggered above 0.5% for normalized camera center RMSE or 0.5° for the 95th percentile of rotation differences.
- **T1** requires equal median observation counts. The allowed RMSE increase is the larger of 0.01 px and 2% of the reference RMSE.

## Graham Hall

The original four-scene campaign remains **inconclusive**. Ten of twelve scene/test combinations completed five paired rounds and passed. To keep the populations comparable, all geometric means above use only the three scenes that finished every test.

| Test | Outcome |
| --- | --- |
| T1 | Five pairs passed on the official sparse model with 1,249 registered images. Median time fell from 68.859 s to 8.390 s (**8.207×**). All five selected calls used cuNLS. |
| T2 | The upstream mapper reached the 7,200 s limit in the warm-up and seed 42. Seed 43 was stopped manually. cuMAP finished seeds 42 and 43 in 626.250 s and 625.218 s. Both passed individual checks. No paired speedup is available. |
| T3 | The campaign stopped before this test started. |

The 1,273 input photographs include landscape and portrait images. The shared Graham Hall database used `AUTO` camera grouping. The timeout is a harness limit. No external timings or estimates enter the results.

## Test configuration

| Component | Configuration |
| --- | --- |
| Host | Windows 11 x64, AMD Ryzen Threadripper PRO 5955WX, 64 GiB RAM |
| GPU | NVIDIA GeForce RTX 4070 Ti SUPER, 16 GiB, driver 610.88 |
| Build | Release CLI executables, MSVC 14.44, CUDA 12.8, SM 89. Studio was built separately. |
| Upstream (U) | [COLMAP 3efac24](https://github.com/colmap/colmap/commit/3efac2478a5158fc6fe53c5eac5ad63d04e81ba0), CUDA feature processing and CPU Ceres |
| Candidate (D) | Same COLMAP base, cuNLS Windows port based on `43bb332` with local changes, plus general pipeline optimizations |
| Parallelism | 12 mapper and feature processing threads, `OMP_NUM_THREADS=12`, `OPENBLAS_NUM_THREADS=1` |
| Features | `SIMPLE_RADIAL`, `SINGLE` for the three complete scenes, maximum image dimension 3,200 px, at most 8,192 SIFT features per image |
| Paired runs | One warm-up per executable followed by seeds 42–46. Even seeds ran U then D, odd seeds D then U. |

T2 and T3 use `--CuMap.mode strict --CuMap.stages ba_local,ba_global,pose` for mapping. These select local BA, global BA within the incremental pipeline and camera pose refinement. T3 sets `--CuMap.mode off` during extraction and matching. The measurements capture the combined effect of the candidate changes. They do not isolate the solver’s contribution or evaluate global SfM, dense reconstruction or texturing.

T1 uses `--CuMap.mode strict --CuMap.stages ba_global` and a 100-iteration cap. The harness perturbs the official sparse models for South Building, Gerrard Hall and Graham Hall. For Person Hall, it first builds a reference model using the upstream mapper. A fixed seed of 42 generates Gaussian noise with standard deviations of 0.02 for point coordinates and 0.01 for camera translations in model units. The first image translation stays fixed during perturbation. Both executables receive the same initialization for all five rounds.

<details>
<summary>Executable SHA-256 fingerprints</summary>

| Program | SHA-256 |
| --- | --- |
| U | `c54e7efad004c34c58ed355c579661250b570c2507b0e7c6b7f56df236e61729` |
| D | `020b9d2ec93ce31a66d3e2c8a665d8f2523689f7efc261274b46bb71713043de` |

</details>

## Check the numbers

The [CSV](benchmark-summary.csv) contains one row for each of the 50 completed pairs, excluding warm-ups. The `u_` and `d_` prefixes identify upstream and candidate measurements. Gate A covers a single reconstruction and Gate B compares the pair. Peak VRAM is sampled device-wide with a 200 ms polling interval and may miss short peaks. The input digest identifies the initial `points3D.bin` in T1, the database in T2 and the list of relative image paths in T3.

Run this snippet from the repository root with Python 3.8 or later to recompute the common-scene geometric means without a GPU.

```python
import csv
from pathlib import Path
from statistics import geometric_mean, median

with Path("docs/cumap/benchmark-summary.csv").open(encoding="utf-8") as f:
    rows = list(csv.DictReader(f))

for tier in ("T3", "T2", "T1"):
    ratios = []
    for scene in ("south-building", "gerrard-hall", "person-hall"):
        pairs = [r for r in rows if r["tier"] == tier and r["dataset"] == scene]
        assert sorted(int(r["seed"]) for r in pairs) == list(range(42, 47))
        upstream = median(float(r["u_wall_seconds"]) for r in pairs)
        candidate = median(float(r["d_wall_seconds"]) for r in pairs)
        ratios.append(upstream / candidate)
    print(tier, f"{geometric_mean(ratios):.3f}×")
```
