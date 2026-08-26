# SpikeSprint Jetson Orin 部署包

这个目录用于把当前 P3 QANN 与 S11.1 SNN 运行时部署到 Jetson Orin。归档中不包含训练集、验证集、视频、HDF5、特征缓存、第三方仿真环境或服务器上的 x86 编译产物。

## 1. 包内内容

- `bgemm_bench/`：P3 W4A4、S11.1 W4A2、INT4 AA、融合 ST-BIF 与 CUDA Graph 源码。
- `SpikeSprint/`：任务适配器、任务 head、配置、评测脚本、测试和优化文档。
- `models/checkpoints/`：部署实际加载的 task QANN checkpoint 与 SNN bias-allocation checkpoint。
- `models/cache/`：五个已打包模型共同匹配的 W4 per-channel MSE cache。
- `models/conversion_evidence/`：QANN 到整数 SNN 的转换契约和 Stage-2/3 SHA-256。默认不重复打包不参与运行的 600 MB 级整数验证 checkpoint。
- `models/model_registry.json`：所有相对路径、分辨率、token 数和模型校验和。

当前包含：

| 名称 | 任务 | 输入 | token | 运行时 |
|---|---|---:|---:|---|
| `nexar_224` | Nexar | 224x224 | 197 | P3 / S11.1 |
| `vitfly_224` | ViTFly | 224x224 | 197 | P3 / S11.1 |
| `nexar_640` | Nexar | 640x640 | 1,601 | P3 / S11.1 专用路径 |
| `nexar_720x1080` | Nexar | 720x1080，右补齐到 1088 | 3,061 | P3 / S11.1 专用路径 |
| `vitfly_720x1080` | ViTFly | 720x1080，右补齐到 1088 | 3,061 | P3 / S11.1 专用路径 |

NearCollision 当前没有可无数据泄漏训练的 P3/S11.1 checkpoint；ViTFly 640x640 也没有已完成 checkpoint，所以只保留应用源码，不伪造模型入口。

## 2. Orin 环境原则

不要从普通 PyPI 安装 x86 CUDA PyTorch，也不要复制 RTX 4090 上生成的 `.so`。先安装与设备 JetPack 完全匹配的 NVIDIA aarch64 PyTorch/torchvision，再在 Orin 上编译本包的 CUDA 扩展。官方安装入口：

- <https://docs.nvidia.com/deeplearning/frameworks/install-pytorch-jetson-platform/index.html>
- <https://developer.nvidia.com/embedded/jetpack/downloads>

当前原生 kernel 要求 CUDA compute capability 不低于 8.0。预检会读取真实设备能力，不依赖设备名称猜测。

## 3. 解压与安装

```bash
sha256sum -c spikesprint_orin_YYYYMMDD.tar.zst.sha256
tar --zstd -xf spikesprint_orin_YYYYMMDD.tar.zst
cd spikesprint_orin_YYYYMMDD
bash SpikeSprint/deploy/orin/setup_orin.sh
```

`setup_orin.sh` 会创建带 `--system-site-packages` 的 `.venv`，从而复用 NVIDIA JetPack PyTorch；它只通过 pip 安装项目的纯 Python 依赖，不安装 `torch`、`torchvision` 或服务器 CUDA wheel。

## 4. 预检和首次编译

```bash
source .venv/bin/activate
export SPIKESPRINT_BGEMM_ROOT="$PWD/bgemm_bench"
export SPIKESPRINT_W4_CACHE="$PWD/models/cache/qvit_w4_per_channel_mse_v1.pt"
export TORCH_EXTENSIONS_DIR="$PWD/.cache/torch_extensions"
export MAX_JOBS=2

python SpikeSprint/deploy/orin/preflight.py --bundle-root "$PWD" --verify-models
python SpikeSprint/deploy/orin/preflight.py --bundle-root "$PWD" --build-extensions
python SpikeSprint/deploy/orin/smoke_runtime.py --bundle-root "$PWD" --model nexar_224 --timesteps 4
```

首次运行会在 Orin 上编译 ARM64 + 当前 GPU 架构的扩展，耗时明显长于后续启动。`MAX_JOBS=2` 用于限制编译峰值内存；内存充足的 AGX Orin 可以提高。

## 5. 放入数据集后复测

数据集没有打进归档。将数据放到包根目录的这些位置：

```text
data/nexar/raw
data/nexar/splits
data/vitfly/raw
data/vitfly/split.json
data/nearcollision/h5
```

`models/configs/*.yaml` 已改成相对路径。延迟测试必须在 Orin 上重新完成 warmup、CUDA Graph capture 和统计；RTX 4090 的延迟不能直接当作 Orin 延迟。

## 6. 高分辨率注意事项

先用 `nexar_224` 完成环境和 kernel 自检，再测试 M1601/M3061。高分辨率 CUDA Graph、attention state 和 task checkpoint 会显著增加统一内存占用；如果设备内存不足，应减少同时驻留的模型和输入缓存，不能静默切回 FP32/PyTorch attention 来伪造成功。

## 7. 完整转换证据包

默认部署包不嵌入运行时不读取的 Stage-2 integer-QANN 和 Stage-3 integer-SNN checkpoint，但为每个文件保留 SHA-256、大小和转换语义。若需要离线审计全量模型，可以在服务器重新执行：

```bash
python SpikeSprint/deploy/orin/package_orin.py --include-integer-evidence
```

这会额外增加约 7 GB 未压缩模型文件，不改变 Orin 推理结果或延迟。
