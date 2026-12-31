<h1 align="center">
  <img src="docs/cumap/assets/cumap.svg" alt="cuMAP" width="246" />
</h1>

<p align="center"><strong>CUDA 无损加速的 SfM · 三套实测场景注册图像零损失</strong></p>

<p align="center">
  <a href="README.md">English</a> · <b>简体中文</b> &nbsp; | &nbsp;
  <a href="docs/cumap/building-windows.md">编译指南</a> ·
  <a href="#相机模型">360° 全景与鱼眼</a> ·
  <a href="#快速开始">快速开始</a> ·
  <a href="docs/cumap/benchmarks.md">测试详情</a> ·
  <a href="#star-history">Star History</a>
</p>

**cuMAP** 在 [COLMAP](https://github.com/colmap/colmap) 的增量重建流程中接入 [NVIDIA cuNLS](https://github.com/nvidia-isaac/cuNLS)，用 GPU 加速局部和全局光束法平差（BA）以及相机位姿精化。已有的 COLMAP 数据库和稀疏模型可以直接使用。你可以在 Studio 里切换求解器，也可以在命令行指定加速阶段。

启用 cuNLS 的版本中，Studio 新项目、增量建图和独立平差**默认使用 cuNLS**。除普通透视相机外，GPU 平差和位姿精化还支持 **7 种鱼眼模型**和 **360° 全景图**。[如何选择相机模型和求解器](#相机模型)

[![cuMAP Studio 中文界面，显示 South Building 的稀疏点云、相机位置与场景控制面板](docs/cumap/studio/model-zh.png)](docs/cumap/studio/model-zh.png)

<p align="center"><em>South Building 官方示例模型 · 128 张已注册图像 · 61,514 个三维点</em></p>

## 性能实测

**“无损”指本次实测中注册图像零损失。** 在三套完整的 [COLMAP 官方数据集](https://colmap.github.io/datasets.html)上，两个版本每轮成功注册的图像集合完全一致，均为 **558 / 558 张**。从原图到稀疏模型，三个场景的加速比几何平均为 **2.854×**。其中 Person Hall 的中位耗时从 **29 分 36 秒**降到 **8 分 32 秒**。

![三套完整场景的加速比几何平均值。端到端重建 2.854×，固定数据库建图 5.573×，独立 BA 7.509×。](docs/cumap/assets/speedup-zh.svg)

| 场景 | 图像 | COLMAP | cuMAP | 加速比 | 重投影 RMSE · COLMAP / cuMAP |
|:--|--:|--:|--:|--:|--:|
| South Building | 128 | 241.75 秒 | 90.28 秒 | **2.678×** | 0.8519 / 0.8521 px |
| Gerrard Hall | 100 | 195.19 秒 | 77.92 秒 | **2.505×** | 1.3761 / 1.3755 px |
| Person Hall | 330 | 1,776.08 秒 | 512.25 秒 | **3.467×** | 1.5818 / 1.5816 px |

表中为同一台 RTX 4070 Ti SUPER 主机上 Windows 命令行版的五轮中位数。两版都使用 CUDA SIFT 和穷举匹配，原版使用 CPU Ceres。结果包含 cuMAP 的其他流程优化。三套场景的 45 组配对均通过质量检查。两版生成的点数和三维坐标可能不同，端到端重投影 RMSE 中位数最大差异为 0.00056 像素。绝对三维精度需要独立真值验证。

第四套数据 **Graham Hall** 完成了独立 BA 对照。原版建图触发两小时超时限制，端到端测试未运行。为保持可比性，上图三项均值只统计完整跑完的三个场景。[测试条件与限制](docs/cumap/benchmarks.md) · [50 组配对原始测量值](docs/cumap/benchmark-summary.csv)

## 稠密重建

在 South Building 的 12 张去畸变图像上，CUDA PatchMatch 耗时从 cuMAP `6da86fe` 的 133.38 秒降至 **44.94 秒（2.97×）**，采样到的进程专用显存峰值降低 13.5%。76 个文件逐字节一致，包括单线程融合得到的 123,797 个点、可见性记录，以及基于同一输入网格生成的纹理图和贴图网格。[测试条件与实测结果](docs/cumap/dense.md) · [双版本对照脚本](tools/cumap/compare_dense.py)

## 相机模型

在 Studio 的 **处理 → 特征提取** 中选择相机模型。使用命令行时，在 `feature_extractor` 阶段指定 `--ImageReader.camera_model`，运行 `mapper` 时再选择求解器。已有数据库会沿用其中记录的相机模型。

| 输入图像 | 相机模型 | 光束法平差与位姿精化 |
|:--|:--|:--|
| 已拼接的 360° × 180° 等距柱状全景图，通常为 2:1 | `EQUIRECTANGULAR` | cuNLS 或 Ceres |
| 等距与径向鱼眼 | `SIMPLE_FISHEYE`、`FISHEYE`、`SIMPLE_RADIAL_FISHEYE`、`RADIAL_FISHEYE`、`OPENCV_FISHEYE` | cuNLS 或 Ceres |
| 薄棱镜鱼眼 | `THIN_PRISM_FISHEYE`、`RAD_TAN_THIN_PRISM_FISHEYE` | cuNLS 或 Ceres |
| 普通透视照片 | `SIMPLE_PINHOLE`、`PINHOLE`、`SIMPLE_RADIAL`、`RADIAL`、`OPENCV` | cuNLS 或 Ceres |

**全景图**可以直接参与重建，无需切成多张透视图。[cuNLS 投影模型](src/cumap/factors/pixel_projection.cuh)固定图像宽高，计算水平误差时会处理左右接缝。在严格模式下启用 `pose` 后，[增量建图器](src/colmap/sfm/incremental_mapper.cc)还会在满足条件时尝试 GPU PnP RANSAC。若缺少初值或内点检查未通过，则使用 CPU PnP。

**鱼眼图像**应使用与标定一致的相机模型。对于 `OPENCV_FISHEYE`，请通过 `--ImageReader.camera_params` 按 `fx,fy,cx,cy,k1,k2,k3,k4` 的顺序传入标定参数。原始双鱼眼画面可先拆成两个视图分别标定，也可先拼接为完整全景图。[CUDA 鱼眼投影与解析雅可比](src/cumap/factors/fisheye.cuh)最多支持 16 个标定参数。`EUCM`、`FOV` 等其他广角模型请选 Ceres。

7 种鱼眼模型均通过了[合成场景下的 Ceres 平差对照与单图位姿精化测试](src/cumap/scene/adapter_test.cc)，以及[解析雅可比的数值差分检查](src/cumap/solver/tests/solve_session_test.cu)。上文三套场景的加速比只针对普通透视照片。

## 快速开始

本仓库提供源代码。请按照 [Windows 编译指南](docs/cumap/building-windows.md) 构建 cuNLS SDK、命令行程序和可选的 Qt 桌面版。已验证的环境为 **Windows 11 x64、MSVC 2022、CUDA 12.8、SM 89**。编译前请按显卡型号设置 CUDA 架构。

```powershell
git clone https://github.com/muchluv525/cumap.git
cd cumap
```

### 在 Studio 中打开项目

打包后双击 `studio\cuMAP-Studio.exe`。可以打开已有项目，直接拖入稀疏模型目录或 PLY 文件，也可以选择 **文件 → 新建项目**。在 **处理** 菜单完成特征提取和匹配后，选择 **Ceres** 或 **cuNLS**，点击 **开始重建**。右上角可随时切换中英文，当前场景和参数保持不变。

<details>
<summary>更多实机截图 · 启动页、英文界面与重建设置</summary>

![启动页](docs/cumap/studio/welcome-zh.png)

![同一模型的英文界面](docs/cumap/studio/model-en.png)

<p align="center">
  <img src="docs/cumap/studio/auto-zh.png" alt="自动重建" width="45%" />
  <img src="docs/cumap/studio/options-zh.png" alt="增量式重建参数" width="48%" />
</p>

[查看 Studio 操作说明](docs/cumap/studio.md)

</details>

### 从已匹配的数据库重建

将解压好的 [South Building](https://colmap.github.io/datasets.html) 放在仓库根目录，确认 `south-building` 下有 `images/` 和包含有效匹配的 `database.db`。以下命令使用 Studio 打包目录里的命令行程序。单独编译 CLI 时请替换程序路径，每次使用新的输出目录。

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

稀疏模型位于 `$out\sparse` 下。打开 `mapper.json` 可检查各阶段的 `actual_backend` 和 `accelerated_calls`。这个示例从已有匹配开始，对应固定数据库建图。

| 模式 | 行为 |
|:--|:--|
| `off` | 沿用 COLMAP 的标准求解路径，可切回 Ceres。 |
| `strict` | 启用 cuNLS 时，`mapper` 和 `bundle_adjuster` 默认采用该模式。所选阶段必须使用加速后端，遇到不支持的组合会报错。 |
| `auto` | 当前保留标准求解路径，待设备与规模阈值验证后再启用自动选择。 |

启用 cuNLS 后，`mapper` 默认加速 `ba_local,ba_global,pose`，独立 `bundle_adjuster` 默认加速 `ba_global`。因此示例中的两行求解器设置可以省略。显式求解器设置或位置先验优先，其他命令各自保留原有的选项。请先核对 [相机模型及求解器限制](docs/cumap/solver.md)。上述性能对比仅针对增量式 SfM。

## 开发与验证

[cuMAP 源码](src/cumap/)包含场景适配、相机投影、求解器和计时统计。[Qt 界面](src/colmap/ui/)沿用 COLMAP 原有菜单命令。另附 [对照测试脚本](tools/benchmark/) 和 [回归工具](tools/cumap/)。

在仓库根目录使用 Python 3.10 或更高版本运行以下单元测试，无需显卡。

```powershell
python -m pip install numpy pyyaml pillow psutil
python -m unittest discover -s tools/cumap -p "test_*.py"
python -m unittest discover -s tools/benchmark -p "test_*.py"
```

[提交问题](https://github.com/muchluv525/cumap/issues)时，请附上显卡、驱动、构建选项、执行命令和最小复现步骤。

## 致谢与许可

cuMAP 是基于 [COLMAP 3efac24](https://github.com/colmap/colmap/commit/3efac2478a5158fc6fe53c5eac5ad63d04e81ba0) 的独立分支，保留原项目的 [BSD 3-Clause 许可证](LICENSE)和署名。[Windows SDK 补丁](third_party/cuNLS-Windows/)基于 [cuNLS 43bb332](https://github.com/nvidia-isaac/cuNLS/tree/43bb3322832896be9223388e3232f91c69658ec0)，第三方依赖遵循各自许可。

研究使用请引用 [COLMAP 和实际使用的方法](https://github.com/colmap/colmap/blob/3efac2478a5158fc6fe53c5eac5ad63d04e81ba0/README.md#citation)。South Building 示例照片由 Christopher Zach 提供，来自 [COLMAP Datasets](https://colmap.github.io/datasets.html)。

## Star History

<a href="https://www.star-history.com/#muchluv525/cumap&amp;Date">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://api.star-history.com/svg?repos=muchluv525/cumap&amp;type=Date&amp;legend=top-left&amp;theme=dark" />
    <source media="(prefers-color-scheme: light)" srcset="https://api.star-history.com/svg?repos=muchluv525/cumap&amp;type=Date&amp;legend=top-left" />
    <img width="100%" alt="GitHub stars over time for muchluv525/cumap" src="https://api.star-history.com/svg?repos=muchluv525/cumap&amp;type=Date&amp;legend=top-left" />
  </picture>
</a>
