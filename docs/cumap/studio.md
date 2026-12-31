# cuMAP Studio · Windows 桌面版

双击 `studio\cuMAP-Studio.exe` 即可打开原生 Qt 界面。右上角的 **English** 和 **简体中文** 可以随时切换界面语言，程序记住上次选择。切换时保留模型、路径和参数值。命令行参数名、日志原文、相机型号与文件格式沿用 COLMAP 的命名。

![中文界面加载 South Building](studio/model-zh.png)

## 从照片到模型

[查看启动页](studio/welcome-zh.png) · [自动重建窗口](studio/auto-zh.png) · [重建设置窗口](studio/options-zh.png)

1. 在 **文件 → 新建项目** 中新建或选择数据库，指定图像目录并保存项目。已有项目可直接打开。
2. 在 **处理** 菜单中依次运行特征提取和特征匹配。数据库管理可以检查相机参数、图像、特征和匹配结果。
3. 在 **重建 → 重建设置** 中确认参数，点击 **开始重建**。原有的暂停、继续、单步、重置和归一化操作均在重建菜单中。也可以直接打开 **自动重建**。
4. 模型出现后，可以选择光束法平差或稠密重建，借助 **工具** 中的统计、匹配矩阵、去畸变、颜色提取、视图保存和录制功能检查结果，最后从 **文件** 菜单导出。

已有稀疏模型目录、PLY 点云或网格可直接拖入窗口。若只想查看缺少 `project.ini` 的模型，在路径提示中选择 **否**。右侧的相机视锥、点云、网格和点大小只影响显示。侧栏和日志可通过工具栏空白处的右键菜单恢复。

![English interface](studio/model-en.png)

## 360° 全景与鱼眼

在 **处理 → 特征提取** 中根据输入图像选择相机模型，再选择重建求解器。可以在数据库管理中检查已导入图像的模型与参数。

- **完整全景图**　选择 `EQUIRECTANGULAR`。该模型直接使用图像宽高，适用于已拼接的 360° × 180° 等距柱状图。选用 cuNLS 可加速平差与位姿精化。三维视窗用带经纬线和朝向标记的球体显示全景相机。
- **单镜头鱼眼图**　选择与标定结果匹配的模型，例如 `OPENCV_FISHEYE`，自定义参数按 `fx,fy,cx,cy,k1,k2,k3,k4` 排列。7 种鱼眼模型均可使用默认的 **cuNLS** 进行增量建图和独立平差。切换求解器不会改变数据库中的相机模型。[参数顺序和支持范围](solver.md)
- **同一帧包含两个鱼眼圆形画面**　先拆分成两路分别标定，或在外部完成全景拼接后按完整全景图导入。

## 求解器

- **Ceres** 沿用 COLMAP 的标准求解路径，适用于 `EUCM`、`FOV` 等 cuNLS 暂不支持的模型。
- **cuNLS** 是支持该后端的 Studio 新项目的默认选项，适用于增量重建的位姿精化、局部和全局光束法平差，以及独立光束法平差。已有项目的显式求解器设置优先。启用严格模式，遇到不支持的组合会报告错误。带位置先验、相机参数范围约束等不支持的配置请选用 Ceres。
- 求解器选择不会把其他建图器、特征提取或稠密重建改成 cuNLS。重建进行中或暂停时需先结束本次任务再切换求解器。

## Windows 构建和检查

在项目根目录使用 VS 2022 的 x64 Native Tools 命令提示符。构建脚本复用[现有 Windows 环境](building-windows.md)和 cuNLS SDK，Studio 额外使用 Qt 6 Widgets、OpenGLWidgets、CGAL、CURL、OpenSSL 和 ONNX Runtime。当前本机配置针对 CUDA 12 和 SM 89，使用 Qt 6.10。可用 `CUMAP_ONNX_ROOT` 指定已解压的 CUDA 12 版 ONNX Runtime 1.32.0。未指定时会优先查找 `work\studio\deps` 中匹配的 SDK。

```bat
tools\cumap\build_local_windows.cmd studio
powershell -NoProfile -File tools\cumap\package_studio.ps1 -VerifyAll
studio\cuMAP-Studio.exe
```

构建目录为 `work\studio\native`。部署脚本将当前构建和依赖清单 `dependencies.csv` 放在独立的 `studio` 目录。该目录内的 `cumap.exe gui` 和 `colmap.exe gui` 也能启动同一界面。运行需兼容的 NVIDIA 驱动，使用学习型特征前还需要相应模型权重。机器上的压测版和已有 `bin` 目录保持独立。

在有 OpenGL 的桌面会话中执行以下检查。示例最后一个参数是本机 South Building 官方稀疏模型，可换为其他不含 `project.ini` 的已注册模型目录。

```bat
setlocal
rem Set VCPKG_ROOT as described in the Windows build guide.
call tools\cumap\studio_env.cmd
cmake --build work\studio\native --target cumap_ui_checks
set PATH=%CD%\studio;%SystemRoot%\System32;%SystemRoot%
set QT_PLUGIN_PATH=%CD%\studio
work\studio\native\src\colmap\ui\cumap_ui_checks.exe work\studio\qa work\official\south-building\sparse
endlocal
```

检查程序在临时目录保存语言设置并创建 PLY 测试文件，界面截图保存到指定的输出目录。它检查菜单、双语、对话框、模型加载和视口交互。耗时与精度数据请以独立的冻结版验收报告为准。
