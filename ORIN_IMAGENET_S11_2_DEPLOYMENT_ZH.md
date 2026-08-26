# Orin ImageNet S11.2 部署与验证结果

## 1. 结论

S11.2 已在 Jetson Orin 上完成实现和容量安全验证。它完整继承 S11.1
的 P0/P1/P2 线性层优化，只修改 ViT-B/16、197 token 场景的 recurrent
attention（T2 及以后）调度：由每个 CTA 处理一个 M16 row tile，改为每个
CTA 处理两个 M16 row tile，即 M32。T1 继续使用 S11.1 的 M16 init kernel。

在完整 ImageNet val 中固定抽样 100 张、T1--T8、四个独立进程
A--B--B--A 的正式测试中：

- T2--T8 全部快于 S11.1；
- T8 中位延迟从 50.5023 ms 降至 50.0944 ms，节省 407.9 us，提升
  0.8076%（1.00814x）；
- 四个进程的全部 100 x 8 组 logits 互相 bit-exact，最大绝对误差为 0；
- S11.1 与 S11.2 的 Top-1 曲线完全相同；
- 每个进程只加载一个模型，CUDA capture 后 reserved memory 为 642 MiB，
  系统 available memory 为 4529--4557 MiB。

因此，本次 S11.2 接收为 **Orin 的显式选择版本**，不会改变 S11.1 的默认
行为。

## 2. S11.2 的实现边界

S11.2 的唯一 kernel 差异是 recurrent attention M32：

| 项目 | S11.1 | S11.2 |
|---|---:|---:|
| T1 attention | M16，1 row tile/CTA | M16，1 row tile/CTA |
| T2+ attention | M16，1 row tile/CTA | M32，2 row tiles/CTA |
| T2+ grid | 156 CTA | 84 CTA |
| T2+ threads/CTA | 256 | 512 |
| T2+ registers/thread | 46 | 40 |
| T2+ dynamic shared memory/CTA | 7616 B | 27584 B |

M32 增大了单 CTA 的 K/V 数据复用，减少 CTA 数和重复状态流量；Orin 只有
8 个 SM，这一变化比在大 SM 数 GPU 上更容易转化为稳定的端到端收益。
M32 init 在实测中不占优，所以 T1 有意保留 M16。也正因为 T1 两边执行相同
路径，表中 T1 的差值只能视作进程级噪声，不能算作 S11.2 收益。

对应实现与入口：

- `bgemm_bench/torch_extension/imma_aa_kernel.cu`：AA mode 18，T1 M16、
  T2+ M32；
- `bgemm_bench/torch_extension/imma_aa.py`：mode 18 状态和 197-token
  形状约束；
- `bgemm_bench/deploy_runtime.py`：`BGEMM_S11_2_AA_M32` 路由和元数据；
- `bgemm_bench/scripts/benchmark_snn_s11_2.py`：S11.1/S11.2 正式配置；
- `bgemm_bench/scripts/benchmark_snn_s11_2_orin_serial.py`：Orin 单模型、
  单进程运行入口；
- `bgemm_bench/scripts/merge_snn_s11_2_orin_serial.py`：单次 A/B 合并和
  logits 校验；
- `bgemm_bench/scripts/summarize_snn_s11_2_orin_serial_abba.py`：A--B--B--A
  顺序平衡汇总。

## 3. 正式端到端结果

测试条件：ImageNet val 完整目录中按 seed 1701 固定抽取 100 张；warmup 5；
每个 T 重复 100 次；CUDA Graph；每个新进程只驻留一个模型。下表延迟为两次
独立进程中位数的平均值。

| T | S11.1 (ms) | S11.2 (ms) | 节省 (us) | 延迟下降 | 加速比 |
|---:|---:|---:|---:|---:|---:|
| 1 | 6.2286 | 6.1913 | 37.3 | 0.5983% | 1.00602x |
| 2 | 12.4261 | 12.3246 | 101.5 | 0.8168% | 1.00824x |
| 3 | 18.8212 | 18.6215 | 199.7 | 1.0608% | 1.01072x |
| 4 | 25.1414 | 24.9168 | 224.5 | 0.8930% | 1.00901x |
| 5 | 31.4909 | 31.1858 | 305.1 | 0.9690% | 1.00978x |
| 6 | 37.8310 | 37.4885 | 342.5 | 0.9053% | 1.00914x |
| 7 | 44.1710 | 43.7754 | 395.6 | 0.8957% | 1.00904x |
| 8 | 50.5023 | 50.0944 | 407.9 | 0.8076% | 1.00814x |

T1 两边 kernel 相同：A->B 顺序下 S11.2 慢 3.3 us，B->A 顺序下快
77.8 us，说明平衡后的 37.3 us 主要是进程/温度噪声。S11.2 的可归因收益从
T2 开始。

## 4. 数值与准确率

四次新进程运行使用相同图片索引，索引 SHA256 为
`5509e70f76e0079cf3725758bad3c44ef44482bd6c50fac05c9abddfeab51bc2`。
以 A1/S11.1 为参考，B1/S11.2、B2/S11.2、A2/S11.1 的 T1--T8 logits：

- `torch.equal` 全部为 true；
- 最大绝对误差为 0；
- 预测一致率为 1.0；
- Top-1 曲线均为 `[76, 78, 78, 81, 79, 80, 80, 80]`。

此外，mode 18 的正常累积范围和完整 INT4 范围两项 T1--T8 kernel 回归测试
均通过（2 passed），分别覆盖 init M16 与 recurrent M32 路径。

100 张是用于版本对比的固定子集，Top-1 百分比不能代替 50,000 张 ImageNet
完整精度报告；它只用于确认 S11.2 没有改变 S11.1 数值行为。

## 5. 容量安全

正式测试设置 `--min-system-available-mib 1800`，并采用四个串行新进程，任何
时刻只加载一个模型。四次 capture 后的资源范围为：

| 指标 | 范围 |
|---|---:|
| CUDA allocated | 494.6 MiB |
| CUDA reserved | 642.0 MiB |
| CUDA max allocated | 495.9 MiB |
| 系统 available memory | 4529.1--4556.9 MiB |

这避免了 S11.1 与 S11.2 双模型同进程共驻，也保留了大于 1.8 GiB 的硬性
安全余量。

## 6. 结果文件与复现

最终机器可读结果：

`bgemm_bench/results/orin_imagenet_full_s11_1_vs_s11_2_capacity_safe_abba_n100.json`

其 SHA256 为：

`881a9651b582bddf1987cf62caa438ba2741ece49645740489deecf6a165610e`

运行单个 S11.2 进程时必须固定 Orin 架构，避免在容量有限的设备上重新编译
不需要的 GPU 架构：

```bash
cd /home/icrg/spikesprint_orin_20260815
PATH="$PWD/.venv/bin:$PATH" \
TORCH_EXTENSIONS_DIR="$PWD/.cache/torch_extensions" \
TORCH_CUDA_ARCH_LIST=8.7 MAX_JOBS=1 \
python bgemm_bench/scripts/benchmark_snn_s11_2_orin_serial.py \
  --variant S11.2 \
  --checkpoint bgemm_bench/results/snn_eval/w4-block-pc-quantized-checkpoint/quantized_checkpoint_w4_block_per_channel_fp32_io.pt \
  --snn-checkpoint /home/icrg/SNN-dyht-6level-78.66-biasallocation.pth \
  --data data/imagenet/val \
  --samples 100 --seed 1701 \
  --warmup 5 --rounds 100 --capture-warmup 5 \
  --min-system-available-mib 1800 \
  --output bgemm_bench/results/snn_s11_2_orin/recheck_s11_2_n100.json \
  --logits-output bgemm_bench/results/snn_s11_2_orin/recheck_s11_2_n100_logits.pt
```

## 7. 未并入 S11.2 的 FC2 方向

Orin 上 FC2 steady kernel 当前约 110 registers/thread，256 threads/CTA，
20 KiB dynamic shared memory；寄存器首先把驻留限制为约 2 CTA/SM。理论上可
通过 `launch_bounds(256,3)`、串行化部分 accumulator、延迟 endpoint state
prefetch，把目标压到不超过约 80 registers/thread，从而尝试 3 CTA/SM。

这一方向需要新的 CUDA kernel、重新编译并单独证明无 local spill；在没有
达到寄存器门槛前直接并入，会给已验证的 S11.2 增加回退风险。因此本版本只
接收已经通过端到端 A--B--B--A 的 attention M32，FC2 low-register 作为下一
候选版本独立开发，不计入本报告的 S11.2 数字。
