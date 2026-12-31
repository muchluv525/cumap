# Windows METIS 5.2.1 TLS 兼容构建

请从 VS 2022 的 x64 Native Tools 命令提示符运行以下命令。需要 Python 3.10 或更新版本，构建脚本只用标准库。每次运行指定一个新目录。

```bat
python -B build_metis_tls.py --out tls-rebuild
```

离线构建时，将 provenance.json 列出的两个官方源码包放入同一个目录，分别命名为 METIS-<commit>.tar.gz 和 GKlib-<commit>.tar.gz。替换尖括号部分为完整提交号。

```bat
python -B build_metis_tls.py --archives . --out tls-offline
```

脚本先用本机 vcpkg 的两个 portfile.cmake 对应的 SHA-512 校验，再从未经改动的官方源文件编译。METIS 的索引和实数均保持 32 位，GKlib 静态链接到 x64 metis.dll。两个目标均通过相同的强制包含文件将 __thread 定义为 __declspec(thread)，以匹配 GKlib 的存储定义和 METIS 使用的外部声明。构建目录中有原始编译命令，dist 目录包含 DLL、两份上游许可证及记录来源和 SHA-256 的 provenance.json。

## 根因和验证

原本机 vcpkg 的 GKlib 二进制将 gk_cur_jbufs 和 gk_jbufs 定义为 TLS 变量。原 metis.dll 中的 METIS_PartGraphKway 却按普通地址读取它们，导致 kmetis.c 第 33 行的 setjmp 把状态写入只读区。VS 2022 的 trace.cc 小程序使用原 vcpkg 的头文件和导入库，读取 40 个 32 位默认选项正常。使用原 DLL 调用分图时复现了 0xc0000005。改用应用局部的 TLS 兼容 DLL 后，同一个进程入口和三种参数组合都得到 METIS_OK、割边权重 1、分区标签 000111。两个 DLL 各自的 13 个 METIS_ 接口名称一致。

需要手动核验时，设定 VCPKG 对应本机 x64-windows 安装目录，将探针可执行文件放在含新 DLL 的目录中。原 COLMAP 构建目录和 vcpkg 目录不需要修改。

```bat
set "VCPKG=%VCPKG_ROOT%\installed\x64-windows"
cl /nologo /O2 /MD /I"%VCPKG%\include" trace.cc /Fetls-rebuild\dist\trace.exe /link /LIBPATH:"%VCPKG%\lib" metis.lib
tls-rebuild\dist\trace.exe 0
tls-rebuild\dist\trace.exe 31
tls-rebuild\dist\trace.exe 32
```

开发机对候选程序单独运行的 math/graph_cut_test 全部 12 项及 scene/scene_clustering_test 全部 10 项均通过。该测试覆盖已使用的分图路径。构建时上游 GKlib 的 INFINITY 宏重定义以及 gkregex.c 的 MSVC 指针转换警告仍存在。没有验证该库在其他产品或平台上的通用兼容性。
