# A4 与 A5 的几何验证和三角化

本页说明两视图几何和多视图三角化的 CUDA 残差打分。这里的 GPU 归因是 **独立 CUDA**，与 cuNLS 求解器分开统计。当前自动模式沿用上游实现。只有显式选中 `strict` 和相应阶段才调用新内核。

## 调用路径与保留条件

| 阶段 | COLMAP 入口 | CUDA 计算 | 继续由 CPU 执行 |
|---|---|---|---|
| `two_view` | `estimators/two_view_geometry.cc` 中 E、F、H 及焦距分支的 LO-RANSAC | 当前候选对应的全部观测残差。E 额外对四个姿态假设进行正深度投票 | 最小求解器、E 分解、采样、局部优化、置信度与停止判断、几何分类、最终内点顺序 |
| `triangulation` | `estimators/triangulation.cc` 的 `EstimateTriangulation` | 同一条轨迹在当前候选三维点上的角度平方或像素重投影误差平方 | 双视图与多视图线性三角化、正深度与最小夹角、组合采样、内点重估、建轨、合并和回写 |

适配器位于 `src/cumap/geometry/scored_ransac.h`，GPU 实现位于 `residuals.cu`。每次拟合上传一次完整观测，每个候选批量打分一次，按原下标把残差传回 CPU。E 使用带反投影雅可比的切空间 Sampson 误差，投票平局时沿用上游后出现者优先的规则。F 使用像素 Sampson 误差。H 根据原分支选择像素传递误差或射线传递后投影到第二幅图像。上游阈值、采样次序和提前终止条件保持不变。

- 支持角度残差所使用的上游单位射线。需要 GPU 像素投影的路径当前覆盖 SIMPLE_PINHOLE、PINHOLE、SIMPLE_RADIAL、RADIAL、OPENCV 和 EQUIRECTANGULAR。球面 H 会环绕水平接缝，球面三角化使用换算到赤道像素的角度误差。
- 每次 RANSAC 采用单线程采样。多图像对可由上游不同工作线程并行处理。显式选用 DEGENSAC、未覆盖的投影、单次 RANSAC 内多线程、缺少 CUDA 或设备错误时，严格路径报错。水印检测、已知相对位姿的引导验证等额外路径仍按原实现运行。
- 每个工作线程复用流、事件和按容量增长的缓冲区。`--CuMap.cache 0` 可禁用复用。每次调用始终重新上传输入，避免同长度轨迹或图像对误用旧观测。最多 32、最多 128 和更长的输入分别使用 32、128 和 256 线程的块。当前按单个候选同步，尚未跨轨迹或图像对合并批次。
- 统计单位是一次模型拟合。一个图像对可能触发多个 E/F/H 拟合，`calls` 不能直接当成图像对数。严格模式下，若所有最小集都被几何条件拒绝，没有实际打分的调用不会计入 CUDA 覆盖。若所选阶段全未触发，退出值非零。
- `gpu_ms` 由 CUDA Event 测量打分内核区间，包含 E 投票。`wall_ms` 覆盖整次拟合，包含打包、主机求解器与同步。严格路径的 `residuals` 是所有候选打分的观测总次数，CPU 路径记录每次拟合的输入条数。二者不能直接相除求加速比。

## 已完成的局部验证

Windows x64、MSVC 2022、CUDA 12.8、RTX 4070 Ti SUPER，目标 `sm_89`，内核编译使用 `--fmad=false`。以下为开发阶段的独立测试和链接上游依赖的集成测试。它们只说明所测样例的数值一致性。

| 测试 | 观测结果 |
|---|---|
| `residuals_test.cc` | 11,737 个残差与解析参考比较，阈值内点判断差异 0，最大 `abs(GPU − CPU) / max(1, abs(CPU))` 为 1.58817 × 10⁻¹³ |
| `geometry_integration_test.cc` 三角化 | 含 1 个错误匹配的 8 观测轨迹，两种残差及缓存开关均与 CPU 掩码一致，三维点差的范数低于 10⁻⁹。夹角限制拒绝全部候选时输出保持原值，严格覆盖检查返回非零 |
| `geometry_integration_test.cc` 两视图 | 6 组各 80 对合成观测，覆盖普通场景、共面、纯旋转、畸变和未标定条件，均含错误对应。CPU 与 GPU 的几何类别及有序内点列表逐项一致，按测试顺序内点数为 70、73、72、70、70、73 |
| `test_geometry_regression.py` | 4 项单测通过，覆盖内点顺序、空控制组、掩码和分类改变、零覆盖及越界对应检查 |

在启用 `CUDA_ENABLED` 和 `TESTS_ENABLED` 的已配置构建目录中可复测。这里以 `build\gpu` 为例。

```powershell
cmake --build build/gpu --config Release --target cumap_geometry_test cumap_geometry_integration_test
ctest --test-dir build/gpu -C Release -R 'cumap/cumap_geometry(_integration)?_test$' --output-on-failure
python -B tools/cumap/test_geometry_regression.py -v
```

## 官方图像与掩码回归

先按 [数据集说明](datasets.md) 取得 South Building。`prepare` 从官方数据库的只读快照生成两个新输入，保留图像 ID、相机、原始特征和匹配序号。脚本核对原始 DB SHA-256，已迁移的副本不适合作为生成源。

1. `south-sequence/` 包含首 12 张连续原图 `P1180141.JPG` 至 `P1180152.JPG` 及对应的 66 个图像对，可用 `bench.py` 跑照片和固定数据库重建。
2. `unverified.db` 额外引入 `P1180190.JPG` 的原始特征和匹配。该输入清空了副本中的已验证几何结果，保留 78 对共 17,293 个原始匹配。其中 75 对达到上游默认的 15 个对应门槛。新增 12 个远距离控制对在原始官方库中均无已验证内点，其中 9 对达到门槛。官方零内点仅作为负例线索，无法据此断言物理视场绝对不重叠。

以下 PowerShell 示例从仓库根目录执行，按实际构建位置调整两个可执行文件路径，并确保配套 DLL 位于可执行文件目录或当前进程的 `PATH` 中。各次运行使用新的输出目录。

```powershell
$base = (Resolve-Path 'build\base\src\colmap\exe\colmap.exe').Path
$gpu = (Resolve-Path 'build\gpu\src\colmap\exe\cumap.exe').Path
python -B tools/cumap/geometry_regression.py prepare --source runs/official/south-building --output runs/sequence
python -B tools/cumap/geometry_regression.py verify --data runs/sequence --baseline $base --candidate $gpu --output runs/pairs
python -B tools/cumap/bench.py --data runs/sequence --datasets south-sequence --baseline $base --candidate $gpu --suite mapper --methods baseline,strict --stages triangulation --repeat 5 --keep-inputs --output runs/triangulation
```

`verify` 在独立副本上运行两次 `geometric_verifier`，固定单线程和种子 42。候选命令增加 `--CuMap.mode strict --CuMap.stages two_view`。`commands.json` 保存实际调用和耗时，`strict.json` 保存 CUDA 覆盖，`pair_masks.json` 保存逐对配置、按原始匹配顺序排列的完整 0/1 掩码、交集、并集和 IoU。双空集合的 IoU 记为 `null`，汇总 `micro_iou` 等于所有图像对的交集大小之和除以并集大小之和。

通过条件包括原始对应完全相同、类别无变化、全部非空并集中的内点一致、达到门槛的图像对均有验证记录，以及严格路径有实际 CUDA 调用且无回退。全部掩码为空时检查失败。脚本只验证几何一致性，单次运行耗时不用于性能验收。整条管线的加速结论需要独立的多次实测，短轨迹的传输和同步开销可能超过 CPU 打分成本。
