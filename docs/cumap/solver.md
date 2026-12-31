# cuMAP 的 BA 与单图位姿精化

本文记录 Windows x64、MSVC 2022、CUDA 12.8、RTX 4070 Ti SUPER 上的开发验证。单独检查求解器时可使用 `--CuMap.mode strict --CuMap.stages ba_local,ba_global,pose`。以运行报告中的 `actual_backend`、`accelerated_calls`、`failures` 和 `linear_solver` 判断实际执行路径。

## 像素残差与相机覆盖

[场景适配器](../../src/cumap/scene/adapter.cc) 按帧、传感器、相机和三维点建立紧凑索引。同一个相机 ID 共享内参。非参考传感器使用 `cam_from_world = cam_from_rig × rig_from_world`。局部 BA 为显式指定的点保留窗口外观测，冻结外部图像的组合位姿。轨迹只覆盖一部分时，三维点保持固定。

[像素因子](../../src/cumap/factors/pixel_projection.cuh) 按相机模型和是否带外参分批，逐观测计算预测像素减实测像素及其解析雅可比。无法投影的深度按上游 BA 约定产生两个零残差与零导数。仅凭代价下降不能判断相机前方的有效点数是否保持稳定。

| [上游模型 ID](../../src/colmap/sensor/models/base.h) | 模型 | BA 与单图精化的参数顺序 |
|---|---|---|
| 0 | SIMPLE_PINHOLE | `f cx cy` |
| 1 | PINHOLE | `fx fy cx cy` |
| 2 | SIMPLE_RADIAL | `f cx cy k1` |
| 3 | RADIAL | `f cx cy k1 k2` |
| 4 | OPENCV | `fx fy cx cy k1 k2 p1 p2` |
| 5 | OPENCV_FISHEYE | `fx fy cx cy k1 k2 k3 k4` |
| 8 | SIMPLE_RADIAL_FISHEYE | `f cx cy k1` |
| 9 | RADIAL_FISHEYE | `f cx cy k1 k2` |
| 10 | THIN_PRISM_FISHEYE | `fx fy cx cy k1 k2 p1 p2 k3 k4 sx1 sy1` |
| 11 | RAD_TAN_THIN_PRISM_FISHEYE | `fx fy cx cy k0 k1 k2 k3 k4 k5 p0 p1 s0 s1 s2 s3` |
| 14 | SIMPLE_FISHEYE | `f cx cy` |
| 15 | FISHEYE | `fx fy cx cy` |
| 6, 7, 12, 13, 16, 18 | FULL_OPENCV、FOV、SIMPLE_DIVISION、DIVISION、EUCM、SKEWED_PINHOLE | 请选 Ceres |
| 17 | EQUIRECTANGULAR | `w h`（固定宽高，水平接缝包裹，支持 BA 与 GPU PnP RANSAC） |

严格模式遇到未覆盖的相机、位置先验、需要相机参数边界的 BA 或 Geman–McClure 损失会报错。单图精化沿用上游内点掩码并固定三维点和主点，使用 Cauchy 损失，可优化焦距与畸变。请求位姿协方差或位置先验时需使用 Ceres。

BA 支持普通平方损失、Soft L1、Cauchy 和 Huber。像素损失乘以 `loss_function_weight`。每个可变畸变参数另加一行残差 `extra_params_weight × 参数值`，独立计算平方损失。COLMAP 默认权重为 5，设为 0 可关闭先验。

## 鱼眼投影与验证

[鱼眼投影](../../src/cumap/factors/fisheye.cuh)用 `atan2(hypot(X,Y), Z)` 计算入射角，在光轴上使用解析极限。两种薄棱镜模型的切向畸变顺序不同，分别按上游模型求导。每个相机参数块存储 8 个参数和 1 个掩码，12、16 参数的相机使用两个共享块。高阶参数也参与求导、先验、冻结和写回。

在 RTX 4070 Ti SUPER 上，7 种模型分别通过了[平差与单图精化测试](../../src/cumap/scene/adapter_test.cc)。每组平差用 COLMAP 双精度投影生成 4 个视图、121 个三维点和 484 条观测，与 Ceres 对照。[求解器测试](../../src/cumap/solver/tests/solve_session_test.cu)覆盖雅可比中心差分、光轴、接近零的正深度、无效深度、冻结参数、混合相机和缓存复用。上述测试验证了求解路径和数值行为，尚无真实鱼眼序列的端到端加速比。独立的 [GPU 几何打分](geometry.md) 有自己的模型范围。

另做了一组增量建图检查。取 South Building 的 12 张透视照片，沿用匹配关系，把数据库中的特征点按原内参还原成视线，再分别投影到 7 种鱼眼模型。对每个数据库副本运行 `mapper`，不传求解器参数。7 组均注册 12/12 张，局部 BA、全局 BA 和位姿精化合计 296 次调用均使用 cuNLS，失败和回退均为零。这组测试从特征和匹配开始，不覆盖真实鱼眼镜头的采集、标定或特征提取。

## 固定参数与求解路径

- [SolveSession](../../src/cumap/solver/solve_session.cu) 使用单精度 LM。旋转左乘 `Exp(δω)`，平移逐轴相加。旋转整体、三个平移分量和每个内参块中的八个参数槽分别由掩码控制。禁用列在雅可比和更新中均为零，整个块固定时也登记为 cuNLS 常量。参考传感器不另建外参。某个相机组缺少参考传感器观测时，其余传感器的外参固定。
- 底层支持固定单个平移分量作为尺度约束。当前 COLMAP 接口传入固定位姿、固定旋转、固定点及内参组。没有显式锚定时保留原问题的自由度，不自动固定首帧或逐连通分量选锚。单目场景的平移、旋转与尺度可能不唯一。比较两次重建时需要对齐共同注册的相机。
- 三维点和保留块同时可变时，用 Schur 消去三维点，再做块稀疏 Cholesky 分解。保留块统一用 9 维切向量，空列补零。仅位姿等问题直接用块稀疏 Cholesky。`--CuMap.iterative 1` 改用完整稀疏正规方程上的块预条件共轭梯度法。报告中会显示 `BlockSparsePCG`。
- 同一重建对象串行复用 BA 会话。观测索引、固定掩码、先验或求解选项改变时重建求解图。缓冲区按容量增长，只上传发生变化的连续范围。单图精化每次新建会话。`--CuMap.cache 0` 关闭跨次复用。上传字节数与分配次数仅统计适配层管理的缓冲区。
- GPU 只接受目标有限且未增加的收敛结果或达到迭代上限的结果。后者仍标为未收敛。原生值未变时，核心保留输入的双精度标量，旋转按整个矩阵判断。适配器用 COLMAP 相机和 Ceres 损失在 CPU 上双精度复算。只有代价不增加才写回。如果 GPU 已收敛且增量不超过 `max(1e-9, 初值 × 1e-5)`，保留原值。更大增量或未收敛时的增量均报错。

## 全局位置估计与旋转平均

已移除 `position`（BATA）与 `rotation`（旋转平均）cuNLS 集成，相关求解均保留上游实现；`global_mapper` 仅通过同一 BA 工厂保留 `ba_global` 加速。

## 开发验证

以下两个 CTest 目标均通过。可在启用 `CUDA_ENABLED`、`CUNLS_ENABLED` 与 `TESTS_ENABLED` 的构建目录复测。

```powershell
cmake --build build/gpu --config Release --target cumap_solver_test colmap_estimators_cumap_adapter_test
ctest --test-dir build/gpu -C Release -R '^(cumap|estimators)/cumap_(solver|adapter)_test$' --output-on-failure
```

| 目标 | 已检查的内容 |
|---|---|
| `cumap_solver_test` | 五种模型各 30 列切空间有限差分，最大误差与对应容差之比 0.377。覆盖固定点、固定平移轴、共享内参、零步双精度保留、缓存失效、非法索引、直接法和 PCG |
| `cumap_adapter_test` | 覆盖窗口外贡献、取消、无效设备与未覆盖阶段 |

使用[官方数据集](datasets.md)的已有稀疏模型直接调用 `SolveSession`。保持主点固定，优化位姿、三维点、共享焦距与畸变，使用平方损失和权重 5 的畸变先验。两个模型均在 2 次 LM 迭代后收敛。下表按每条有效观测的二维欧氏像素误差独立复算，排除先验项。

| 模型 | 图像 / 三维点 / 观测 | 优化前 RMSE | 优化后 RMSE | 优化后 P95 |
|---|---:|---:|---:|---:|
| South Building，SIMPLE_RADIAL | 128 / 61,514 / 326,515 | 0.665505 | 0.665486 | 1.308217 |
| Gerrard Hall，OPENCV | 100 / 43,188 / 250,286 | 0.848188 | 0.848155 | 1.735285 |

这两组数字只衡量已有模型的重投影拟合。另用 South Building 的 12 图子集做了两次增量重建，局部 BA 各 20 次、全局 BA 分别 12 和 13 次、单图精化各 10 次，报告中所有这些调用都使用 cuNLS 直接法，失败数均为 0。

## 已知风险

早期 Windows 构建曾在增量重建的块稀疏 Cholesky 路径间歇触发 CUDA 700。当前估计器与静态 cuNLS SDK 使用一致的传统默认流语义。上述两次子集测试未复现。独立合成对照在两种默认流设置下均成功，尚未证实唯一根因。低视差、断连图、大坐标、显存耗尽与多实例并发仍缺少系统性压力验证。单精度、LM 阻尼与终止判据可能导致不同于 Ceres 的迭代轨迹。上述测试不能证明在其他场景的稳定性、绝对三维精度或端到端加速比。
