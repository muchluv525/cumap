<h1 align="center">
  <img src="docs/cumap/assets/cumap.svg" alt="cuMAP" width="246" />
</h1>

<p align="center"><strong>CUDA-accelerated Structure from Motion (SfM) for Windows</strong></p>

<p align="center">
  <b>English</b> · <a href="README.zh-CN.md">简体中文</a> &nbsp; | &nbsp;
  <a href="docs/cumap/building-windows.md">Build</a> ·
  <a href="#camera-models">360° panoramas &amp; fisheye</a> ·
  <a href="#quick-start">Quick start</a> ·
  <a href="docs/cumap/benchmarks.md">Benchmarks</a> ·
  <a href="#star-history">Star History</a>
</p>

**cuMAP** is a native Windows fork of [COLMAP](https://github.com/colmap/colmap) that uses [NVIDIA cuNLS](https://github.com/nvidia-isaac/cuNLS) for local and global bundle adjustment and camera pose refinement. Keep your existing COLMAP database, camera models and sparse reconstruction files. Choose the solver in Studio or select individual stages on the command line.

**cuNLS is the default solver** for new Studio projects, incremental mapping and standalone BA in cuNLS builds. It supports **seven fisheye models** and **360° panoramas** as well as perspective cameras. [Choose a camera model](#camera-models).

[![cuMAP Studio displaying the South Building sparse model, reconstructed camera positions and scene controls](docs/cumap/studio/model-en.png)](docs/cumap/studio/model-en.png)

<p align="center"><em>South Building · 128 registered images · 61,514 points in the official sample model</em></p>

## Performance

**Zero registration loss on three [COLMAP datasets](https://colmap.github.io/datasets.html).** Both programs registered the same **558 of 558 input images** in every end-to-end round. The geometric mean speedup was **2.854×** from photos to a sparse model. On Person Hall, the median time fell from **29 min 36 s** to **8 min 32 s**.

![Geometric mean speedup over COLMAP. Images to model 2.854×, fixed-database mapping 5.573×, standalone bundle adjustment 7.509×.](docs/cumap/assets/speedup.svg)

| Scene | Images | COLMAP | cuMAP | Speedup | Reprojection RMSE · COLMAP / cuMAP |
|:--|--:|--:|--:|--:|--:|
| South Building | 128 | 241.75 s | 90.28 s | **2.678×** | 0.8519 / 0.8521 px |
| Gerrard Hall | 100 | 195.19 s | 77.92 s | **2.505×** | 1.3761 / 1.3755 px |
| Person Hall | 330 | 1,776.08 s | 512.25 s | **3.467×** | 1.5818 / 1.5816 px |

These are five-run medians from the Windows CLI on one RTX 4070 Ti SUPER. Both builds used CUDA SIFT and exhaustive matching. The baseline used CPU Ceres. The comparison includes cuMAP's other pipeline optimizations. “Zero registration loss” refers to the set of registered images in these tests. All 45 paired comparisons on the three scenes passed the quality checks. Point counts and coordinates can differ, and the largest difference in median end-to-end reprojection RMSE was 0.00056 px. Absolute 3D accuracy requires independent ground truth.

The fourth dataset, **Graham Hall**, completed standalone BA only. The upstream mapper hit the two-hour limit, so all three averages above use the same three complete scenes. See [test conditions and limitations](docs/cumap/benchmarks.md) and the [50 paired measurements](docs/cumap/benchmark-summary.csv).

## Dense reconstruction

CUDA PatchMatch took **44.94 s** on 12 undistorted South Building images, down from 133.38 s in cuMAP `6da86fe` (**2.97×**). The measured peak dedicated GPU memory fell by 13.5%. All 76 outputs matched byte for byte, including the 123,797-point cloud from single-thread fusion and the texture atlas from a fixed mesh. See [measurements and test conditions](docs/cumap/dense.md) and the [comparison script](tools/cumap/compare_dense.py).

## Camera models

In Studio, choose the camera model under **Processing → Feature extraction**. On the CLI, set `--ImageReader.camera_model` during `feature_extractor` and choose the solver when running `mapper`. Existing databases already store the camera model.

| Input | Camera model | Bundle adjustment and pose refinement |
|:--|:--|:--|
| Stitched 360° × 180° panorama, usually 2:1 | `EQUIRECTANGULAR` | cuNLS or Ceres |
| Equidistant and radial fisheye | `SIMPLE_FISHEYE`, `FISHEYE`, `SIMPLE_RADIAL_FISHEYE`, `RADIAL_FISHEYE`, `OPENCV_FISHEYE` | cuNLS or Ceres |
| Thin-prism fisheye | `THIN_PRISM_FISHEYE`, `RAD_TAN_THIN_PRISM_FISHEYE` | cuNLS or Ceres |
| Perspective images | `SIMPLE_PINHOLE`, `PINHOLE`, `SIMPLE_RADIAL`, `RADIAL`, `OPENCV` | cuNLS or Ceres |

**Panoramas.** Use the full panorama without cutting it into perspective views. The [cuNLS projection](src/cumap/factors/pixel_projection.cuh) uses fixed image dimensions and wraps horizontal errors across the seam. With `pose` enabled in strict mode, the [incremental mapper](src/colmap/sfm/incremental_mapper.cc) can also try GPU PnP RANSAC. It uses CPU PnP when the GPU estimate is unavailable or fails the inlier checks.

**Fisheye.** For an OpenCV fisheye calibration, pass `fx,fy,cx,cy,k1,k2,k3,k4` in that order via `--ImageReader.camera_params`. For a raw dual-fisheye frame, split and calibrate the two views or stitch the frame into a full panorama first. The [CUDA projection and analytic Jacobians](src/cumap/factors/fisheye.cuh) support up to 16 calibration parameters. For other wide-angle models such as `EUCM` and `FOV`, select Ceres.

All seven fisheye models passed [synthetic BA comparisons against Ceres and single-image pose tests](src/cumap/scene/adapter_test.cc), plus [finite-difference Jacobian checks](src/cumap/solver/tests/solve_session_test.cu). The three-scene speedups above cover perspective photos only.

## Quick start

This repository ships source. Follow the [Windows build guide](docs/cumap/building-windows.md) for the cuNLS SDK, the CLI and the optional Qt desktop application. The tested configuration uses **Windows 11 x64, MSVC 2022, CUDA 12.8 and SM 89**. Set the GPU architecture for your card before building.

```powershell
git clone https://github.com/muchluv525/cumap.git
cd cumap
```

### Open a project in Studio

After packaging, start `studio\cuMAP-Studio.exe`. Open a COLMAP project, drag in a sparse model or PLY file, or choose **File → New project**. Use **Processing** for extraction and matching, then choose **Ceres** or **cuNLS** and start reconstruction. The language switch preserves the current scene.

<details>
<summary>Studio gallery · Start screen, Chinese interface and reconstruction settings</summary>

![cuMAP Studio start screen](docs/cumap/studio/welcome-zh.png)

![Chinese interface with the same South Building model](docs/cumap/studio/model-zh.png)

<p align="center">
  <img src="docs/cumap/studio/auto-zh.png" alt="Automatic reconstruction options" width="45%" />
  <img src="docs/cumap/studio/options-zh.png" alt="Incremental mapper settings" width="48%" />
</p>

</details>

### Map an existing database

Use an extracted [South Building](https://colmap.github.io/datasets.html) directory containing `images/` and `database.db` with verified matches. Run from the repository root after packaging Studio, or substitute the path to your CLI build. Choose a fresh output directory.

```powershell
$scene = ".\south-building"
$out = ".\runs\south-building"
New-Item -ItemType Directory -Path "$out\sparse" | Out-Null

& .\studio\cumap.exe mapper `
    --database_path "$scene\database.db" `
    --image_path "$scene\images" `
    --output_path "$out\sparse" `
    --CuMap.mode strict `
    --CuMap.stages ba_local,ba_global,pose `
    --CuMap.report "$out\mapper.json"
```

The sparse models appear under `$out\sparse`. Inspect `mapper.json` to check which stages actually ran on the GPU. The command starts from existing matches, so its timing corresponds to mapping alone.

| Mode | Behavior |
|:--|:--|
| `off` | Selects the standard COLMAP solver path. Use this for Ceres. |
| `strict` | Default for `mapper` and `bundle_adjuster` in cuNLS builds. Requires acceleration for the selected stages and reports unsupported cases. |
| `auto` | Currently keeps the standard path until device and problem-size thresholds are validated. |

With cuNLS enabled, `mapper` selects `ba_local,ba_global,pose` and `bundle_adjuster` selects `ba_global`. You can omit the two solver flags in the example. Explicit solver settings and position priors take precedence. Other commands keep their own defaults. Check the [camera model and solver notes](docs/cumap/solver.md) before enabling strict mode. The performance results cover incremental SfM only.

## Development

The [cuMAP sources](src/cumap/) contain the scene adapter, camera factors, solver and runtime counters. The [Qt interface](src/colmap/ui/) uses COLMAP's existing actions. [Benchmark scripts](tools/benchmark/) and [regression tools](tools/cumap/) are included.

Run the CPU-only Python checks from the repository root with Python 3.10 or later.

```powershell
python -m pip install numpy pyyaml pillow psutil
python -m unittest discover -s tools/cumap -p "test_*.py"
python -m unittest discover -s tools/benchmark -p "test_*.py"
```

Please include the GPU, driver, build options, command and a minimal reproducer when [reporting a problem](https://github.com/muchluv525/cumap/issues).

## Credits and license

cuMAP is an independent fork based on [COLMAP 3efac24](https://github.com/colmap/colmap/commit/3efac2478a5158fc6fe53c5eac5ad63d04e81ba0). The [BSD 3-Clause license](LICENSE) and upstream attribution are retained. The [Windows SDK patch](third_party/cuNLS-Windows/) targets [cuNLS 43bb332](https://github.com/nvidia-isaac/cuNLS/tree/43bb3322832896be9223388e3232f91c69658ec0). Third-party components retain their own licenses.

For research, please cite [COLMAP and the underlying methods](https://github.com/colmap/colmap/blob/3efac2478a5158fc6fe53c5eac5ad63d04e81ba0/README.md#citation) you use. The South Building photographs were provided by Christopher Zach and distributed through [COLMAP Datasets](https://colmap.github.io/datasets.html).

## Star History

<a href="https://www.star-history.com/#muchluv525/cumap&amp;Date">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://api.star-history.com/svg?repos=muchluv525/cumap&amp;type=Date&amp;legend=top-left&amp;theme=dark" />
    <source media="(prefers-color-scheme: light)" srcset="https://api.star-history.com/svg?repos=muchluv525/cumap&amp;type=Date&amp;legend=top-left" />
    <img width="100%" alt="GitHub stars over time for muchluv525/cumap" src="https://api.star-history.com/svg?repos=muchluv525/cumap&amp;type=Date&amp;legend=top-left" />
  </picture>
</a>
