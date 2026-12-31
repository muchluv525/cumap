# COLMAP 官方照片与固定输入

数据来源为 [COLMAP Datasets](https://colmap.github.io/datasets.html)。本次验证下载并解压了两个完整的官方单卷压缩包。South Building 的图像由 Christopher Zach 提供。官网说明、压缩包内均未找到针对照片、数据库或参考模型的单独授权条款。当前仅用于本地评估，发布代码时请勿附带这些数据。COLMAP 源码许可证的适用对象见 [官方许可说明](https://colmap.github.io/license.html)。

## 已核对的输入

| 项目 | [South Building](https://github.com/colmap/colmap/releases/download/3.11.1/south-building.zip) | [Gerrard Hall](https://github.com/colmap/colmap/releases/download/3.11.1/gerrard-hall.zip) |
|---|---:|---:|
| ZIP 字节 | 419,421,847 | 1,005,335,375 |
| 原始照片 | 128 张，3072 × 2304 | 100 张，5616 × 3744 |
| 参考模型相机 | 1 台 SIMPLE_RADIAL | 1 台 OPENCV |
| 参考模型已注册图像 | 128 | 100 |
| 参考模型三维点 | 61,514 | 43,188 |
| 原始数据库图像对记录 | 8,128 | 4,950 |

上表的模型数据来自官方压缩包内的 `sparse/*.txt`。它们用于核对输入和独立 BA，对本次重建结果的判定请看各次运行产生的报告。两份数据库均通过 SQLite `quick_check`，图像表中的文件名与原图逐一对应。图像对记录包含零匹配行。

两个压缩包均已核对 [3.11.1 Release](https://github.com/colmap/colmap/releases/tag/3.11.1) 的文件大小、ZIP CRC 和照片数。GitHub 对应资源的 `digest` 字段为空。以下 SHA-256 由本次下载后计算，用于后续复现时检测文件变化，不能视为官方签名。

| 文件 | 本次下载的 SHA-256 |
|---|---|
| `south-building.zip` | `d210016bd2de20936a5f02b87fd38a76bf0440c42d045231218372cf9db9a7a1` |
| `gerrard-hall.zip` | `58db914f54da5c39c0938121a30e50b7f665281f6bc6f597a93579a1ec616268` |

## Windows 获取与核验

在仓库根目录打开 PowerShell。下载和核验脚本只使用 Python 标准库。建议 Python 3.10 或更新版本，生成基准输入另需 NumPy。以下示例中的目标目录必须尚未创建。

```powershell
python -B tools/cumap/download_official.py --dataset all --output runs/official
python -B tools/cumap/download_official.py --dataset all --archive-dir runs/official --check-only
python -B tools/cumap/fixtures.py --official runs/official --output runs/fixtures --seed 42
```

仅需较小数据集时将 `all` 换成 `south-building`。已有完整 ZIP 时，可以完全离线地验证并解压到新目录。

```powershell
python -B tools/cumap/download_official.py --dataset all --archive-dir .\archives --output runs/official-offline
```

脚本在解压前逐包验证长度、SHA-256 和成员路径，解压逐项校验 CRC。`--check-only` 只读 ZIP 且不创建输出。输出使用独占创建，异常退出后原有文件和部分下载都会保留，重试请使用新的目标目录。`fixtures.py` 对解压后的文件逐个计算 SHA-256，将输入指纹、来源与可运行的管线写入 `manifest.json`。

## 各入口使用的文件

- **独立 BA** 从 `sparse/` 的相机、图像、点三份 TXT 导入。初始状态是官方提供的模型。
- **固定数据库重建** 从 `database.db` 及 `images/` 的副本启动。老版本数据库使用 `inlier_matches` 表。当前 COLMAP 在打开时会执行迁移，请始终向运行目录复制全新的数据库，保留原始文件不动。
- **照片到模型** 只复制 `images/`，重新提取特征、匹配和几何验证。不得复用官方数据库或上一次运行生成的数据库。

South Building 的 `P1180141.JPG` 到 `P1180225.JPG` 是按 EXIF 时间与文件编号连续的 85 张照片。首 12 张另作小规模回归，另加一张控制照片用于检验图像对掩码。采样、命令及限制见 [几何验证与三角化](geometry.md)。
