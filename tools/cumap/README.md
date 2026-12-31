# cuMAP 基准与 CLI 回归

这里是开发回归工具。正式五轮增量式 SfM 对照请使用 [v1.1 测试工具](../benchmark/) 并参阅 [结果与方法](../../docs/cumap/benchmarks.md)。

在工程根目录运行以下命令。需要 Python 3.10 及以上版本和 NumPy。输出目录必须是新目录。命令行只接受可执行文件的绝对路径，自动保存版本、SHA256、命令帮助和实际运行参数。不要将输出目录放进输入目录。

## Windows 复现

请先按照 [构建指南](../../docs/cumap/building-windows.md) 设置环境变量。下例假设已分别生成基线、cuNLS 和 CPU 三套程序。

```powershell
$work = (Resolve-Path ./work).Path
$env:PYTHONUTF8 = '1'
$env:PATH = "$work\diagnostics\tls-1\dist;$work\cudaext\bin;$env:CUMAP_CUDA\bin;$env:VCPKG_ROOT\installed\x64-windows\bin;$env:PATH"
$upstream = (Resolve-Path "$work\rebuild-base\src\colmap\exe\colmap.exe").Path
$gpu = (Resolve-Path "$work\rebuild-cunls\src\colmap\exe\cumap.exe").Path
$cpu = (Resolve-Path "$work\rebuild-cpu\src\colmap\exe\cumap.exe").Path
$runs = Join-Path $work ("check-" + (Get-Date -Format yyyyMMdd-HHmmss))

python -B tools/cumap/test_bench.py -v
python -B tools/cumap/test_cli.py --cpu $cpu --gpu $gpu --output "$runs\cli"
python -B tools/cumap/fixtures.py --seed 42 --output "$runs\data" --official "$work\official" --large
python -B tools/cumap/bench.py --baseline $upstream --candidate $gpu --data "$runs\data" --suite ba --datasets synthetic,south-building,gerrard-hall --methods baseline,ceres_cpu,ceres_gpu,caspar,strict,auto --repeat 5 --fixed-intrinsics --keep-inputs --output "$runs\ba"
python -B tools/cumap/compare.py --input "$runs\ba" --report "$runs\ba\report.md"
```

`test_cli.py` 只运行帮助、选项检查和合成小场景独立 BA。可只传 `--cpu` 或 `--gpu`。前者要求已加入 cuMAP 的无 cuNLS 构建，后者要求可用的 cuNLS 及显卡。原版 COLMAP 只用于 `bench.py --baseline`。每个用例保留日志和退出码，运行结果汇总在各构建的 `checks.json`。

`--official` 指向已解压的 [COLMAP 官方数据集](https://colmap.github.io/datasets.html) 根目录，亦可设置 `CUMAP_OFFICIAL`。每个数据集可以提供 `images/`、`database.db` 和 `sparse/` 或 `sparse/0/`。原始数据只被索引，每次执行复制后逐文件校验 SHA256。旧数据库仅在副本上由 COLMAP 迁移。若要追加本地序列，生成清单时加 `--source /path/to/sequence`。合成模型含针孔、简化针孔、双相机组及可选的十万点场景。合成模型只测 BA。

## 重建和分阶段对照

```powershell
python -B tools/cumap/bench.py --baseline $upstream --candidate $gpu --data "$runs\data" --datasets south-building --suite mapper,global_mapper,photos_mapper,photos_global_mapper --methods baseline,auto --num-threads 12 --repeat 5 --warmup 1 --keep-inputs --output "$runs\reconstruction"
python -B tools/cumap/compare.py --input "$runs\reconstruction" --report "$runs\reconstruction\report.md"
```

- `mapper` 和 `global_mapper` 使用固定数据库。两个 `photos_` 入口分别从所有原始照片生成全新数据库，使用默认特征提取、穷举匹配和几何验证。写盘结束停止计时，再用原版 `model_analyzer` 重读每个分量。
- `--keep-inputs` 保留每一轮的输入副本与新数据库。完整照片重复测试占用空间较大，请预留足够磁盘空间。省略后使用临时输入副本，输出模型、日志和观测统计仍保留。
- `--option Group.name=value` 追加适用于基线和候选的选项。`--cumap-option CuMap.cache=0` 禁用候选的拓扑复用。可在相同输入和运行条件下分别测试 `--stages ba_global`、`--stages ba_global,ba_local` 及新增阶段。strict 下选定阶段均须实际运行，未覆盖或回退时记录失败。仅增量式有局部 BA；`global_mapper` 仅加速 `ba_global`，旋转平均与 BATA 位置估计保留上游实现。
- `--methods ceres_gpu` 检查对应构建所用 Ceres 的 `internal/config.h`。存在 `CERES_NO_CUDA` 时只记录 SKIP。若已将二进制移出构建树，可显式传 `--baseline-ceres-config` 指向该头文件。单独启用 COLMAP CUDA 不能证明 Ceres 在 GPU 上求解。使用 `--methods gpu` 的完整照片流程仍可能受益于 COLMAP 原生 GPU 前端。
- 每份 `result.json` 记录硬件、构建、输入哈希、实际后端、阶段报告、墙钟与质量指标。不可获得的测量以 null 表示。全组 SKIP 时脚本正常退出，报告不算通过。失败返回非零，仍可使用 `compare.py` 生成报告。建议结合 `trials.csv`、`stages.csv`、`summary.json` 排查。
- 未达五次有效测量时不报告中位数或候选加速比。合成模型通过相机中心 Sim(3) 对齐报告 ATE。真实模型按输出最大注册分量统计，检查双向观测引用，并按图像名、二维点下标及精确像素坐标求共同观测。P95 与 RMSE 均使用二维欧氏像素误差，后者为平方均值开方。当前独立评估支持 SIMPLE_PINHOLE、PINHOLE、SIMPLE_RADIAL、RADIAL、OPENCV、OPENCV_FISHEYE、FULL_OPENCV、SIMPLE_RADIAL_FISHEYE、RADIAL_FISHEYE。遇到其他模型会明确报错。
