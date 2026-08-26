# S10.1：W4A2 索引与地址计算专化实验

## 1. 最终结论

本轮 S10.1 尝试减少 QKV、FC1、FC2 和 fused endpoint kernel 中的整数索引、
地址生成以及 T1 padding 清零开销。实现和数值正确性均已完成，但端到端收益
没有通过正反 graph capture 顺序门禁：

- QKV 在 T1、T2 只节省约 2.3 us，到 T8 的平均收益仅 0.1 us；
- FC1 在两个 capture 顺序下都明显变慢，T8 平均增加约 57.9 us；
- FC2 的 T2/T8 结果随 capture 顺序改变，属于图地址布局或频率噪声；
- endpoint T1 专化虽然删除了整数除法的 SASS 序列，但没有足够的稳定端到端
  证据，不能仅根据静态指令数接纳。

因此 S10.1 的正式 accepted set 为空。默认运行 S10.1 时继续选择已经验证的
S10 生产 cubin；所有索引候选仅保留为显式 A/B 开关，不计为端到端加速成果。

## 2. 优化内容

### 2.1 固定形状的 weight-plane stride

ViT-B 中四种 linear 的形状固定：

| linear | M | K | N | 固定 Npad |
|---|---:|---:|---:|---:|
| QKV | 197 | 768 | 2304 | 2304 |
| projection | 197 | 768 | 768 | 768 |
| FC1 | 197 | 768 | 3072 | 3072 |
| FC2 | 197 | 3072 | 768 | 768 |

候选把 `Npad`、K256 tile 数和四个 W4 bit-plane stride 变成模板常量，目的是
让编译器删除运行时乘法和部分 64-bit 地址计算。

### 2.2 M32 x N64 weight-fragment 映射

生产 tile 的 N 方向正好是 64。原实现先计算全局 N8 编号，再通过移位和掩码
映射回 N64 weight fragment。候选直接使用：

```cpp
global_n64 = n_block;
n8_in_n64 = local_n8;
```

它不会减少 weight 数据量、BMMA 次数或 shared-memory 流量，只减少地址生成
指令。因此即使完全成功，端到端上限也只能是数微秒。

### 2.3 QKV route/head 扁平化

QKV 的 `n_block` 本身已经等于 `route * heads + head`。候选直接用它计算 state
地址，不再分别构造 `route_base` 和 `padded_route_base` 两个长期存活的 64-bit
中间量。

### 2.4 endpoint T1 无除法 padding

固定 endpoint 的参数为：

$$
M=197,\quad N=768,\quad valid\_words=24,\quad padded\_words=32.
$$

原通用路径用整数除法和取余，从线性 padding 编号反推行、列。S10.1 候选把
padding 拆成固定的列尾和行尾区域，用 shift/mask 计算坐标，从而删除运行时
除法。steady 路径继续复用 S10 cubin，避免影响 T2 以后。

### 2.5 shared transpose 局部坐标

epilogue 直接保留 CTA 内的 `local_row` 和 `local_col`，避免先形成全局坐标、
随后又减去 CTA origin。该改动保持 fragment、transpose 和 global-store 布局
不变。

## 3. 正确性

候选实现通过 9 个 CUDA bit-exact 测试，覆盖：

- QKV、projection、FC1、FC2；
- QKV 和 endpoint 的 init/steady 路径；
- T1 到 T8 state 演进；
- endpoint padding、P/N fragment 和 FP16 state。

测试结果为：

```text
9 passed in 102.08s
```

三个有效端到端隔离实验中的最大 logit 误差均为 0，prediction agreement 为
100%。因此淘汰原因是性能，而不是数值错误。

## 4. SASS 与资源结果

endpoint init 的静态 SASS 结果如下。`K2` 对应 projection，`K6` 对应 FC2；
统计对象是生产配置 `BGEMM_S10_ENDPOINT_VEC4=0` 实际选择的 unpacked endpoint
模板。总数采用包含 compiler alignment NOP 的 SASS text slot 口径。

| kernel | SASS text slots | IMAD | IMAD.HI | MUFU.RCP | BMMA | local load/store |
|---|---:|---:|---:|---:|---:|---:|
| S10 endpoint K2 | 1520 | 407 | 14 | 7 | 48 | 0 / 0 |
| S10.1 endpoint K2 | 1456 | 350 | 0 | 0 | 48 | 0 / 0 |
| S10 endpoint K6 | 3024 | 883 | 14 | 7 | 192 | 0 / 0 |
| S10.1 endpoint K6 | 2960 | 864 | 0 | 0 | 192 | 0 / 0 |

两个 endpoint 候选都减少 64 条静态指令，动态除法 lowering 中的
`MUFU.RCP` 和 `IMAD.HI` 已完全消失，同时没有 local-memory spill。projection
保持 125 registers/thread，FC2 保持 126 registers/thread。

这证明源码优化确实改变了机器码，但也说明它没有触及主要成本：BMMA、W4
weight 读取、A2 fragment 读取、同步和 ST-BIF epilogue 均未减少。

FC1 固定 stride 候选反而把寄存器从 init/steady 约 68/70 增加到约 79/80。
虽然仍未跨越三 CTA/SM 的理论寄存器门槛，但更长的 live range 和不同的指令
调度足以抵消少量索引节省，这与端到端持续退化一致。

## 5. 有效端到端消融

协议：RTX 4090、同进程双 Device-Tail CUDA Graph、10 张固定图片、10 次
warmup、100 次 timing；分别交换 S10 与候选的模型构建及 graph capture 顺序。
表中正数表示候选节省时间，负数表示候选变慢。

| 候选 | 顺序 | T1 saved (us) | T2 saved (us) | T8 saved (us) |
|---|---|---:|---:|---:|
| QKV index | S10 first | +2.328 | +3.561 | +8.343 |
| QKV index | S10.1 first | +2.409 | +1.022 | -8.112 |
| QKV index | 双顺序平均 | +2.369 | +2.292 | +0.116 |
| FC1 index | S10 first | -3.495 | -11.873 | -47.907 |
| FC1 index | S10.1 first | -7.891 | -14.908 | -67.883 |
| FC1 index | 双顺序平均 | -5.693 | -13.391 | -57.895 |
| FC2 index | S10 first | -1.648 | +2.759 | +9.580 |
| FC2 index | S10.1 first | -2.499 | -0.050 | -7.572 |
| FC2 index | 双顺序平均 | -2.074 | +1.355 | +1.004 |

判定：

1. QKV 的 T1/T2 小收益没有随 timestep 累积，T8 双顺序反号；
2. FC1 是确定的负优化；
3. FC2 的 T8 双顺序反号，T1 还在两个顺序下均退化；
4. 没有一个候选同时满足 T1、T2、T8 和正反 capture 都稳定加速。

原始有效结果：

- `results/profiles/s101_isolate_qkv_forward_fixed_gpu1_20260812.json`
- `results/profiles/s101_isolate_qkv_reverse_fixed_gpu1_20260812.json`
- `results/profiles/s101_isolate_fc1_forward_gpu2_20260812.json`
- `results/profiles/s101_isolate_fc1_reverse_gpu2_20260812.json`
- `results/profiles/s101_isolate_fc2_forward_gpu3_20260812.json`
- `results/profiles/s101_isolate_fc2_reverse_gpu3_20260812.json`

## 6. 一个已修正的 benchmark 问题

首轮隔离实验曾在 `make_variant()` 中把逻辑标签 `S10.1` 提前改写为 `S10`。
共享 constructor 会再次配置环境，导致候选的
`BGEMM_S10_1_INDEX_OPT` 被覆盖为 0；首轮实际上比较的是两个相同 kernel。

该问题已经修正。上表只使用 JSON 环境快照满足以下条件的重跑结果：

```text
S10:   BGEMM_S10_1_INDEX_OPT=0
S10.1: BGEMM_S10_1_INDEX_OPT=1
目标组件=1，其余组件=0
```

修正前的 endpoint smoke 和无 `fixed` 标记的旧 QKV smoke 不作为性能证据。

## 7. 正式配置与复现

正式 S10.1 默认不启用任何索引候选：

```text
BGEMM_S10_1_INDEX_OPT=1
BGEMM_S10_1_QKV_INDEX=0
BGEMM_S10_1_FC1_INDEX=0
BGEMM_S10_1_FC2_INDEX=0
BGEMM_S10_1_ENDPOINT_PADDING=0
```

因此默认 S10.1 与生产 S10 使用相同 cubin，不声称额外加速。候选仍可通过显式
设置对应组件为 1 来复现实验。benchmark 入口为：

```text
scripts/benchmark_snn_s10_1.py
```

## 8. 为什么在这里停止

这些候选只减少地址生成和控制指令，没有减少以下任何主要工作：

- W4/A2 的 DRAM、L2 和 shared-memory 字节数；
- BMMA 次数；
- shared fragment 到 register 的搬运；
- accumulator transpose/writeback；
- FP16 ST-BIF/state/pack。

因此即使继续微调，理论收益也远小于下一阶段通过 fusion、数据布局或减少实际
访存/计算量能够获得的收益。基于当前结果，不应继续投入工程复杂度，也不应把
capture-order 噪声写成 S10.1 加速。
