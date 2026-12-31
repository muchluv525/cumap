# Reproduce the incremental SfM comparison

Read the [measured results](../../docs/cumap/benchmarks.md) or recompute their geometric means from the [paired CSV](../../docs/cumap/benchmark-summary.csv) without downloading the images.

## Inputs

Use separate Release installations of [upstream COLMAP](https://github.com/colmap/colmap/commit/3efac2478a5158fc6fe53c5eac5ad63d04e81ba0) and [cuMAP with cuNLS enabled](../../docs/cumap/building-windows.md). Both programs need the CUDA frontend. The two executable names produced by a single cuMAP build are aliases and cannot serve as the two baselines.

From the repository root, with Python 3.10+, 7-Zip and an NVIDIA driver available, create a local configuration.

```powershell
python -m pip install numpy pillow psutil pyyaml
$tool = "tools/benchmark/run.py"
$cfg = "tools/benchmark/benchmark.local.yaml"
Copy-Item tools/benchmark/benchmark.yaml $cfg
```

Edit every entry under `paths` in the copy. Choose new output and snapshot directories. Keep the configuration beside [thresholds.yaml](thresholds.yaml). To match the T1 inputs, place the official South Building and Gerrard Hall sparse models at `<reuse_official_dir>/<dataset>/sparse/`. The upstream mapper generates a reference when an official model is unavailable. Person Hall uses that path.

## Run the three complete scenes

```powershell
$env:PYTHONUTF8 = "1"
$scenes = "south-building,gerrard-hall,person-hall"
python -B $tool prepare --config $cfg --datasets $scenes
python -B $tool run --config $cfg --datasets $scenes --suite t1,t2,t3 --groups U,D --repeat 5 --warmup 1 --resume
python -B $tool report --config $cfg
```

Preparation downloads [COLMAP datasets](https://colmap.github.io/datasets.html), checks image decoding and stages fixed inputs. Each T3 trial starts with a fresh database. Keep enough free disk space for independent copies and avoid competing CPU and GPU workloads. Inspect the trial records, quality checks and paired comparisons even when the runner exits successfully. The original four-dataset acceptance criteria remain incomplete if one dataset is omitted.

| Group | Executable | Mapping |
| --- | --- | --- |
| U | Upstream | Ceres CPU |
| D | cuMAP | Strict cuNLS for local BA, global BA and pose refinement |
| O | cuMAP | Optional regression control with acceleration off |

The sample configuration limits each mapper process to 7,200 seconds. A timeout is recorded as a failed run. Graham Hall has both portrait and landscape images and requires a separate configuration with `matching.single_camera: false` to reproduce the AUTO grouping used for its partial results. The [Graham Hall notes](../../docs/cumap/benchmarks.md#graham-hall) explain the limits of that comparison.
