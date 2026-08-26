# SNN S12 Orin 优化与验证报告

日期：2026-08-25  
硬件：NVIDIA Orin（nvgpu，SM87，8 GB 统一内存）  
基线：S11.1  
候选：S12 T1 positive-only + FC2 W4A1

## 1. 结论

S12 已按移植规范落地并在 Orin 上完成 CUDA 编译、内核精确性测试、正反序微基准和 ImageNet n=100 端到端验证。

- 连续 ABBA 中，T2--T8 的端到端中位数稳定节省约 `0.24--0.26 ms`；T8 为 `50.562340 -> 50.317763 ms`，节省 `244.577 us`，加速 `1.0049x`。S12 只改变 T1，因此节省量随 horizon 基本保持恒定。
- T1 短请求的中位数受 Orin DVFS 双峰影响，ABBA 均值为 `6.008150 -> 6.007926 ms`；更能反映稳定快路径的 p10 为 `5.970293 -> 5.705531 ms`，节省 `264.762 us`、加速 `1.0464x`。单 kernel 正反序结果不受该短请求双峰影响。
- 100 张 ImageNet、T1--T8 共 800 组 logits 全部 bit-exact，最大绝对误差为 0。
- T1 路由计数归一化后为 `12 FC1 : 11 fused FC2 : 1 ordinary FC2`，与规范一致。
- S12 FC2 使用 `BMMA.168256.AND.POPC`，动态 shared memory 从 20 KiB 降到 18 KiB，无 local-memory spill，CTA/SM 不回退。

## 2. 实现内容

### 2.1 成对开关和 fail-closed 约束

新增两个严格的 0/1 开关：

```bash
export BGEMM_S12_FC1_T1_POSITIVE_ONLY=1
export BGEMM_S12_FC2_T1_W4A1=1
```

两个开关必须同时开启或同时关闭。Python runtime 与 C++ launcher 都会拒绝非 0/1 值或不成对配置。S12 还要求 native W4、全部 fused FC1 producer，以及 S7.5.3 FC2-to-next-norm1 endpoint 路由已经开启。

### 2.2 T1 FC1 positive-only producer

- 保留 S11.1 的电压、tracer 和正脉冲状态语义。
- T1 不再计算 negative ballot，也不写 negative plane。
- 尾部 padding 同样不写 negative plane；sentinel 测试覆盖全部 24,576 个负平面 word。
- T2 及以后在编译期清除 S12 init bit，继续走 S11.1 W4A2 steady kernel。

### 2.3 T1 FC2 W4A1 consumer

- blocks 0--10 的 FC2 使用 fused endpoint W4A1，共 11 个 consumer。
- block 11 的 FC2 使用普通 `w4a1_linear_packed` positive 路径，共 1 个 consumer。
- W4 bit-plane 系数保持 `1, 2, 4, -8`，activation 只消费正平面。
- W4A1 是独立编译期 specialization；BMMA mainloop 内没有 timestep/runtime 分支。
- 禁用旧 S7.5 双 A-plane reuse 分支，避免单平面 shared buffer 被误当成正负双平面读取。

### 2.4 Orin 几何与资源

| 项目 | S11.1 | S12 | 说明 |
|---|---:|---:|---|
| FC2 tile | M32 x N64 x K256 | M32 x N64 x K256 | Orin SM87 specialization |
| FC2 动态 shared memory | 20 KiB | 18 KiB | 删除一个 activation plane |
| FC1 init registers/thread | 80 | 80 | production specialization |
| fused FC2 registers/thread | 98 | 128 | 256 threads/CTA |
| stack/local spill | 0/0 | 0/0 | `cuobjdump --dump-resource-usage` |
| 寄存器上限下 CTA/SM | 2 | 2 | `65536 / (regs * 256)`，无 occupancy 回退 |

SASS 审计确认生成了 `BMMA.168256.AND.POPC` 指令。shared memory 为动态 launch 配置，所以 `cuobjdump` 的静态 `SHARED` 字段为 0；18/20 KiB 由 host launch 计算和 compile-time static assertion 双重约束。

## 3. 精确性验证

微基准验证项全部通过：

| 验证项 | 结果 |
|---|---|
| FC1 negative-plane sentinel | 24,576/24,576 words 未改变 |
| FC1 positive output | 18,912 个非零 word |
| fused FC2 T1 cumulative/tracer/residual/P/N | 全部 bit-exact |
| ordinary FC2 T1 W4A2 vs W4A1-positive | bit-exact |
| T2+ FC1 steady 与 fused FC2 | 全部 bit-exact |
| paired gate 单测 | 6 passed |
| ImageNet n=100、T1--T8 logits | 800/800 bit-exact，max abs error 0 |
| ImageNet Top-1 曲线 | 两版本完全相同：76, 78, 78, 81, 79, 80, 80, 80% |

正式 graph capture 的 S12 runtime 计数是 `84:77:7`；本协议发生 7 次 Python 侧 capture/warmup 执行，归一化后正好是规范要求的 `12:11:1`。

## 4. Orin 微基准

协议：CUDA Graph；warmup 10，60 rounds，每轮 20 ops、5 graph replays；分别执行 S11.1->S12 和 S12->S11.1。

| T1 路径 | S11.1 median (us) | S12 median (us) | 正反序 speedup |
|---|---:|---:|---:|
| FC1 init producer | 160.607 / 160.394 | 157.227 / 154.640 | 1.0215x / 1.0372x |
| fused FC2 endpoint | 104.681 / 104.653 | 88.058 / 88.366 | 1.1888x / 1.1843x |
| ordinary FC2 | 85.655 / 85.589 | 68.873 / 68.793 | 1.2437x / 1.2442x |

原始结果：

- `results/profiles/snn_s12_fc2_orin_forward.json`
- `results/profiles/snn_s12_fc2_orin_reverse.json`

## 5. ImageNet n=100 端到端结果

协议：单模型/单进程，100 张固定抽样，5 次 warmup，每个 fixed horizon 100 rounds，5 次 capture warmup。连续执行 A1(S11.1)->B1(S12)->B2(S12)->A2(S11.1)。下表是 A1/B1 与 A2/B2 两对中位数的均值。

| Horizon | S11.1 (ms) | S12 (ms) | 节省 (us) | Speedup |
|---:|---:|---:|---:|---:|
| T1 | 6.008150 | 6.007926 | 0.224 | 1.0000x* |
| T2 | 12.399032 | 12.149250 | 249.782 | 1.0206x |
| T3 | 18.762953 | 18.523197 | 239.757 | 1.0129x |
| T4 | 25.131868 | 24.892920 | 238.948 | 1.0096x |
| T5 | 31.493494 | 31.253938 | 239.556 | 1.0077x |
| T6 | 37.854522 | 37.593688 | 260.835 | 1.0069x |
| T7 | 44.183453 | 43.947188 | 236.266 | 1.0054x |
| T8 | 50.562340 | 50.317763 | 244.577 | 1.0049x |

\* T1 median 被短请求 DVFS 双峰掩盖；同一 ABBA 的 T1 p10 为 `5.970293 -> 5.705531 ms`，节省 `264.762 us`、`1.0464x`。T2--T8 的中位数均稳定显示同一笔约 0.25 ms 的 T1 优化收益。

原始及合并结果：

- `results/snn_s12_orin/abba_forward_s11_1_vs_s12_n100.json`
- `results/snn_s12_orin/abba_reverse_s11_1_vs_s12_n100.json`
- `results/snn_s12_orin/smoke_s11_1_vs_s12_n5.json`

## 6. 容量安全部署

Orin 上必须先编译、后加载模型，并限制为单编译 job：

```bash
export TORCH_CUDA_ARCH_LIST=8.7
export MAX_JOBS=1
```

主 BGEMM 翻译单元的 `cicc` 峰值约 5.55 GB RSS。因此本次部署在无模型驻留时完成编译，再用独立进程顺序运行 S11.1 与 S12。n=100 graph capture 后 CUDA reserved 为 642 MiB，系统仍有约 3.85 GB 可用内存。不要在同一进程同时驻留两个模型，也不要在模型驻留时触发首次 CUDA 扩展构建。

容量安全入口：

```bash
python scripts/benchmark_snn_s12_orin_serial.py \
  --variant S12 \
  --checkpoint results/snn_eval/w4-block-pc-quantized-checkpoint/quantized_checkpoint_w4_block_per_channel_fp32_io.pt \
  --snn-checkpoint /home/icrg/SNN-dyht-6level-78.66-biasallocation.pth \
  --data /home/icrg/spikesprint_orin_20260815/data/imagenet/val \
  --samples 100 --warmup 5 --rounds 100 --capture-warmup 5 \
  --min-system-available-mib 1200 \
  --output results/snn_s12_orin/s12_n100.json \
  --logits-output results/snn_s12_orin/s12_n100_logits.pt
```

S11.1 需在另一个进程中把 `--variant` 改为 `S11.1`，之后用 `scripts/merge_snn_s12_orin_serial.py` 合并并验证 logits。

## 7. 主要文件

- CUDA kernel：`torch_extension/w5a1_bgemm_kernel.cu`
- runtime 路由：`deploy_runtime.py`
- 微基准：`scripts/benchmark_snn_s12_fc2_kernels.py`
- 同进程实验包装：`scripts/benchmark_snn_s12.py`
- Orin 容量安全入口：`scripts/benchmark_snn_s12_orin_serial.py`
- 结果合并：`scripts/merge_snn_s12_orin_serial.py`
- gate 单测：`tests/test_deploy_runtime.py`
