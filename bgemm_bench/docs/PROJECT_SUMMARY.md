# SNN Elastic Inference 加速 — 全流程总结

日期:2026-07-21 ~ 07-22 · 硬件:7×RTX 4090 (sm_89, driver 535, CUDA 12.2) · 目录:`~/binary_neuron/bgemm_bench`

## 0. 项目目标

为 SpikeZIP-TF 风格的 Transformer SNN 推理构建 GPU 加速栈,论文主张为
**elastic/anytime inference**:每个 timestep(wave)后产出 logits,首个可用答案
早于一次 QANN 推理完成,并在 T_eq 处逐位收敛到 QANN 的精确输出。核心不等式:
**per-wave 成本 < per-layer QANN 成本**(两个系统同样遍历 L 层深度)。

当前 deploy 合同固定为严格 `G=1`：每个 timestep 只读取当前输入、只推进一次
状态并立即产生可观察 logits。历史 G-block、temporal folding、endpoint jump
和跨 timestep plane correction 不进入部署路径。

---

## 1. 硬件/ISA 事实(实测钉死,非外推)

`src/mma_rate.cu` — 纯发射率 microbench(寄存器操作数,无访存):

| 指令 | 实测 | 比率 |
|---|---|---|
| `mma.m16n8k256.b1.and.popc` | **5271 TOPS** | **= 8.00× s8**(Ada 白皮书未列 b1,此为首个实测锚点)|
| `mma.m16n8k64.s4` | 1319 TOPS | 2.00× s8 |
| `mma.m16n8k32.s8` | 659 TOPS | ✓ 与白皮书 660.6 吻合 |

推论:bit-serial WkAm 的理论盈亏线 = **k·m 与 8 的比较**(对 Ada s4 则与 4 比)。
W8A2 dense 必败(16/8=2×慢),W4A2 理论打平,W2A2/W4A1 赢 2×,W1A1 赢 8×。
这里的 A1 仅是合成 bit-serial 吞吐估算;真实 checkpoint deploy 固定为
**W5A2**,不能把 ST-BIF 的负 spike 删除。历史 `native_w5a1` 名称只是
`native_w5a2` 的兼容别名。

## 2. BGEMM 基准套件(第一阶段)

**内容**:cuBLAS HGEMM/INT8、cuSPARSE SpMM、cuSPARSELt 2:4(vendored 0.8.1)、
手写 b1 kernel(dense/K-tile跳零 × s32/融合输出),2 shapes × binary/ternary ×
random/colblock × 8 稀疏度全扫描;每次运行对 b1 路径做逐位 popc 参考校验。

**手写 kernel 演进**(binary fused,4096³/M=16384/K=16384):
- v1(fragment-major SMEM,cp.async 双缓冲):1.94 POPS(37%)
- v2(warp tile 32×32→64×32,LDS:mma 0.75→0.5):2.40 POPS(45%)
- v3(**fragment-major GMEM 布局**→纯线性 16B cp.async + **单 barrier 流水**):
  **2.98 / 3.39 / 3.81 POPS = 57% / 64% / 72%(稳态)**,寄存器溢出归零

**结论性事实**:
- binary fused **17.0× HGEMM / 5.2× INT8**;ternary 9.1×/2.8×(B-tile 跨 plane 复用,非 2× 减速)
- s32 输出被 64MB C 写墙钉死(94% 流量)— **融合输出是结构性必须**
- 随机 spike 稀疏在 tensor core tile 粒度**不可利用**(实测平坦);colblock 结构可(29×/36×)
- 独立 pack pass ≈ 70% 的融合 BGEMM 成本 — **打包必须融合**
- cuSPARSE SpMM 需 ≥98–99% 随机稀疏才追平 dense HGEMM

**82-agent 对抗审查**:26 findings,22 被三票怀疑者驳回(含实测重编译验证),
4 确认修复(最重要:colblock 高稀疏度退化 → floor 组数 + 发放率重导出)。

## 3. 核心 hack:时间循环 ↦ mma 累加器(persistent-V)

`D = popc(A∧B) + C` 的 "+C" ≡ `V += I_t`:**膜电位常驻 mma 累加寄存器跨 T 个
timestep**,阈值/软复位/spike 打包全部寄存器内(shfl butterfly,零 SMEM 冲突),
V 的读写流量结构性消失。`src/snn_persist.cu` 实测(4096³, T=3):

| | 窗口时间 | vs GEMM+神经元kernel | vs 无状态 GEMM×T |
|---|---|---|---|
| ternary | 0.240ms | 3.7× | 1.07×(神经元语义免费)|
| binary | 0.122ms | 7.1× | 1.12× |

已证死路(省得再试):base-3 打包、popc 内基数分离、三操作数 masked-XOR、
非结构化稀疏进 TC tile、非结构化 ΔA 时间差分。

## 4. SpikeZIP-TF 算子支持(第二阶段)

**论文结构**(arXiv 2406.03470,已精读):ST-BIF+ 双状态神经元(V + tracer)、
AW multiply(静态权重×spike帧)、AA multiply(counter×帧)。

**自研化简**:AA 三项式 ⇒ **两 GEMM**:`ΔA_t = S_Q,t−1·K_s,tᵀ + Q_s,t·S_K,tᵀ`
(用户模型代码中的 AttentionMulti 恰好就是此形式,相互印证)。

**`src/stbif_aw.cu`** — AW 层完整原型,全部逐位精确:
- 完整 ST-BIF+ epilogue(tracer 打包寄存器、双极 spike、钳位)
- W4 两补 bit-plane(mma D≠C 零初始化省清零;IMAD 走 FMA 管线)
- **Weight-plane laddering**:前 τ 波只用 MSB planes,`W_lsb·S_τ` 一次修正后
  平衡态**逐位等于**全精度(负 spike 吸收过冲 — 理论预言实证)
- frag256 布局(K%256 即可,ViT K=768 原生)、compact 状态(V:s16 + tracer:u4)、
  G-block(状态/权重流量 ÷G)、SK 单 stage(短 K 免流水填排)、W1-first ladder

**`src/aa_step.cu` / `aa_snf.cu`** — AA 路径:
- 融合 AA kernel(4 GEMM 项+epilogue 单 launch);两次状态消除:O_prev 免存
  (软复位望远镜 `V ≡ O_t − θ·S`)、量化器 V 免存;与独立 unfused 参考**逐位一致**
- softmax-free 版(用户真实模型的 /N 路径):判定有理化(8A vs 197(2T+1))
  支持精确整数仲裁;全 size 逐位精确

**ViT-S/B/L 层级结果**(AW 4 GEMM 合计,wave-1 ladder vs QANN-fair):

| | B=1 | B=8 |
|---|---|---|
| ViT-S | 1.65× | 1.50× |
| ViT-B | 1.80× | **2.32×** |
| ViT-L | 1.70× | **2.28×** |

**后续实测更新**:真实 ViT-B 路径已经接入 QKV ST-BIF int8 producer、cumulative
DP4A/IMMA 和 fused restore。QKV+IMMA full-request T8 为 138.348ms,相对当前
cumulative 224.629ms 为 1.624×;T1-T8 logits bit-exact。早期 DP4A tensor-pipe
诊断仍解释了为何要转 IMMA,但“s8-mma 尚未接入”已不再是当前状态。

## 5. ncu 确诊(权限解锁后首批计数器)

| kernel | tensor pipe | 主导 stall | 处置 |
|---|---|---|---|
| bgemm b1 fused | 58%(=推算值✓) | barrier 3.53 | 待做:warp specialization |
| stbif_aw SK | 36% | long_sb 2.41 | **已修**:预取挪到寄存器 fire() 前,G=4→0.0200ms/wave |
| fused AA dp4a | **0%** | long_sb 4.04 | 待做:s8-mma + SMEM 分块 |

注:ncu 权限需 root `update-initramfs -u -k 5.15.0-186-generic` 才能持久
(nvidia.ko 从 initramfs 加载,早于 modprobe.d 配置)。

## 6. 真实模型精度复现(第三阶段)

模型:`/data/QANN-dyht-6level-78.66.pth`(sha256 792e45df…),ViT-B/16,
weights FP32(weightbit=32),NormType=dyht,remove_softmax(纯 /N 路径,
文件名的 "dyht" 指 norm 不指 softmax),mean/std=(0.5,)³,crop_pct=0.9。

**复现历程**(3.05% → 78.66%,每一步都有证据):
1. 结构逐键对齐(0 missing/unexpected)但 3% → 推理语义错
2. DyHT 是 `hardtanh(αx+β,±1)·γ`(非 [0,1] 版);norm 量化器 sym → 70.15%
3. transform 修正(mean/std 0.5、Resize 248)→ 73.40%
4. 并行变体实验遭遇服务器崩溃(见 §7),全部串行重测
5. 跑通 kang_you 参考仓库原生 eval(修两处代码损伤)→ **78.564 复现,数字为真**
6. 读参考实现真源码:**所有 asym 量化器边界 = [0, level//2−1] = [0,2]**
   (含 attn 与 MLP;s_max=0.5=1/pos_max 指纹自洽),舍入 = floor(x/s+0.5)
   → 独立 harness **78.66 / 94.04,与命名精确一致**

**方法论教训**:变量矩阵实验必须打印每个开关的生效值([0,2] 的首次测试因
ATTNQ 环境变量静默回落 sym 而得出假阴性,浪费一轮考古)。

**基线表(修正后 harness,全量 50K)**:

| 配置 | top-1 | Δ |
|---|---|---|
| FP 权重 | **78.66** | 基线 |
| PTQ W8(per-ch RTN) | 78.62 | −0.04(无损)|
| PTQ W5 | 78.30 | **−0.36** |
| PTQ W4 | 76.88 | −1.78 |

**对 kernel 的重磅利好**:"6level" 实际格点 asym{0,1,2}/sym{−2..2} ⇒
**tracer 上限 2、T_eq 个位数波、counter 2-bit**;实测激活稀疏度 **80.1%**。

**权重量化决策**(已建议并有数据支撑):deploy-aware 整数化 QAT 为主
(fold-then-quantize、per-channel scale 折阈值、plane-prefix dropout 保 ladder
质量),PTQ 作基线/应急(W5-RTN 已接近可用)。本轮范围明确排除训练/QAT,
因此后续所有结果均来自 PTQ 与 inference/runtime 优化,不是训练收益。

### 6.1 QANN/SNN W5A2 Deploy Frontier(2026-07-22)

真实 deploy 语义统一为 W5A2:A2 spike 为 `{-1,0,+1}`。FC2 是标准
`3072 -> 768` Linear,不是 gate;它只在 producer 已提供细粒度正负 metadata 时
条件使用 sign-aware consumer。

最终 artifact 为
``final-optimized-merged-n1000``(W5-era artifact,已归档至 ~/binary_neuron_attic)。
Accuracy 使用 N=1000 分层 cohort,latency 使用独立 3 images x 5 rounds:

| 路径 | T1 Top-1 / wall | T8 Top-1 / wall |
|---|---:|---:|
| QANN W5 | 77.1% / 10.097ms | - |
| dense SNN | 43.7% / 20.859ms | 77.5% / 135.986ms |
| sparse SNN | 43.2% / 91.014ms | 77.7% / 529.859ms |
| bitpack SNN | 43.4% / 9.353ms | 78.2% / 59.438ms |
| sparse+bitpack SNN | 43.4% / 9.312ms | 78.2% / 60.276ms |

所有 backend evidence gate 通过,但 experimental native-vs-dense semantic gate
失败,所以实验路径保持 `release_eligible=false`。性能排序可用于研发决策,不能
替代发布语义验收。最终 repository pytest 回归为 `153 passed`。核心图与数据是
``deploy_frontier.png``(W5-era artifact,已归档至 ~/binary_neuron_attic)、
``deploy_frontier_three.png``(W5-era artifact,已归档至 ~/binary_neuron_attic)
和 ``frontier.csv``(W5-era artifact,已归档至 ~/binary_neuron_attic)。

### 6.2 Producer/AA 与 Graph 组合

``native_qkv_imma_end_to_end_t8.json``(W5-era artifact,已归档至 ~/binary_neuron_attic)
(SHA256 `6a2e6de5baa0d031e34a1ebda0b0b3c34d293ce3b680bcd3a90b923d7d5252ec`)
在同一 RTX4090/checkpoint 上得到:

| 路径 | T1 | T8 | speedup vs current cumulative |
|---|---:|---:|---:|
| current cumulative | 35.261ms | 224.629ms | 1.000× / 1.000× |
| QKV+DP4A | 21.714ms | 161.223ms | 1.624× / 1.393× |
| QKV+IMMA | 24.465ms | 138.348ms | 1.441× / 1.624× |

16 张图做语义检查,独立 3 张图 x 3 rounds 做 latency;两条组合路径 T1-T8
logits 均 bitwise exact,所有 evidence 通过,timed allocation/miss、QKV cast 均为
0,IMMA 使用 fused restore。

最终 CUDA Graph artifact 为
``final-native-qkv-imma-t1-t8-gpu5.json``(W5-era artifact,已归档至 ~/binary_neuron_attic),
SHA256 `6d9185cc161d7bfa99ba417bf7a5711a0d3174f1a9ded93969ed3559dc72358b`。
artifact 记录的 73 个 source hash 已 73/73 与当前 source 匹配。3 images x 5
rounds 下,bitpack T1/T8 为 2.146699/16.856506ms,combined 为
1.876079/15.810600ms;A/B/A/C/B 同 backend bit-exact、poison test 通过、timed
allocation/miss 为 0。107-193ms capture 单列排除,3 张图不是 accuracy 结论。

### 6.3 AW producer 与 sparsity policy

刷新 A/B 中,dense bitpack producer disabled->enabled 为
39.694->26.849ms(T1,1.4784×)和 270.207->183.506ms(T8,1.4725×);
sparse+bitpack 为 47.635->34.945ms(T1,1.3631×)和
389.575->283.144ms(T8,1.3759×)。producer-owned packing 是稳定正收益。

正式 same-process interleaved policy 结果位于
``final-imma-stbif-qkv-aw-policy-interleaved-3img-5round``(W5-era artifact,已归档至 ~/binary_neuron_attic):
T8 `always/never/profiled_t7_t8` 为 71.771/71.999/71.842ms,相对 `never`
仅 1.0032×/1.0000×/1.0022×。等价 dispatch 的 T1-T6 drift control 最大
0.7668%、平均 0.4633%,因此收益低于噪声,eager 发布建议为 `never`。实验用
runtime/CLI 仍默认 `always`,以保证 combined variant 确实执行 sparsity。QA/backend
evidence gate 全部通过;三种 policy 在 3 张图、T1-T8 的 logits 均 bitwise exact,见
``policy_logit_exactness.csv``(W5-era artifact,已归档至 ~/binary_neuron_attic)。
Graph 下 combined 相对 bitpack 仍有约 6.2% wall-time 降幅,所以按 execution mode 分派。

## 7. 服务器事故(2026-07-22 05:48)

**取证结论**:内核级冻结(296 天 uptime 的旧内核上做 nvidia 驱动热重载 =
头号嫌疑;25 分钟后首次重负载触发;非 OOM、非磁盘满),50 分钟后人为硬复位。
崩溃前并行批的全部评测结果作废(其中三个 0.1% 即故障症状)。

**运维纪律(已固化)**:不做"热重载后立即重负载";评测串行、workers≤8、
输出不写满盘分区;建议 root 装 kdump + `kernel.panic=30`。
工具:`scripts/reload_nvidia_profiling.sh`(带护栏的驱动重载)、
`scripts/ncu_profile.sh`。

## 8. 文献坐标(已消化进设计)

- **FlashSparse (PPoPP'25)**:swap-and-transpose 把 TC 稀疏粒度降到 8×1 →
  我们 elastic 尾部 token 压缩的正解(待实现)
- **Ladder (OSDI'24)/BitBLAS**:存储型≠计算型 + 层级化转换调度(我们独立收敛
  于 frag-major 方案);引擎分派器与 BitBLAS 基线行待补
- **T-MAC**:LUT-mpGEMM,CPU/edge 通路备选;bit 缩放律互证
- **BitNet b1.58**:三值权重可训练至对齐 → W2-QAT 目标的外部背书

## 9. 资产清单

| 文件 | 内容 |
|---|---|
| `src/bmma.cuh` + `main.cu` | b1 GEMM v3 + 基准套件(selftest 32 配置逐位校验)|
| `src/mma_rate.cu` | 发射率 microbench(H200 wgmma 版骨架)|
| `src/snn_persist.cu` | persistent-V 多 timestep 原型 |
| `src/stbif_aw.cu` | 历史 ST-BIF+ AW 原型；ladder/G-block 不属于当前 deploy |
| `src/aa_step.cu` / `aa_snf.cu` | AA 融合 kernel(softmax 版/softmax-free 版)|
| `scripts/eval_qann.py` | 独立精度评测(语义已验证,默认即正确)|
| `deploy_runtime.py` | 五模式 deploy dispatcher、native/cache/sparse 证据计数 |
| `torch_extension/` | W5A2 PyTorch CUDA binding、P/N producer、dense/sign-aware BMMA、native AA |
| `scripts/benchmark_deploy_frontier.py` | accuracy-wall-time 原始产物与发布门槛 |
| `scripts/merge_deploy_frontier_runs.py` | 按 variant 合并 accuracy,并保留独立 timing provenance |
| `scripts/plot_deploy_frontier.py` | 四曲线或任选三曲线 + QANN 点 |
| `~/qann_eval_repo` | 可运行的参考实现(修补记录在案)|
| `scripts/sweep.sh` `plot.py` `vit_sweep.sh` | 扫描与作图 |
| `docs/spikezip_accel_design.md` | 系统设计文档；当前修订固定 strict G=1 |
| `results/deploy_frontier/final-optimized-merged-n1000/` | 最终 N1000 accuracy + 独立 latency frontier |
| `results/native_qkv_imma_end_to_end_t8.json` | QKV producer + DP4A/IMMA 组合 A/B |
| `results/cuda_graph_inference/final-native-qkv-imma-t1-t8-gpu5.json` | 最终 fixed-horizon graph 证据 |
| `results/` | sweep CSV、图、ViT 汇总 |

## 10. 路线图(按优先级)

1. **冻结 release semantic contract**:定位 experimental native-vs-dense gate
   失败根因;通过前保持 `release_eligible=false`。
2. **可选完整 50K native accuracy**:语义 gate 通过后按发布需要执行;不能以
   3/16 张语义 cohort 替代。
3. **稳定 C ABI**:覆盖 W5A2 packed weight、A2 producer state、workspace、
   stream、horizon 与 graph 生命周期。
4. **Graph horizon cache**:按 device/shape/backend/T 缓存 capture,明确失效、
   重建和内存上限。
5. eager AW sparsity 发布建议显式选择 `never`;实验默认 `always` 仅用于覆盖
   combined 路径;固定 graph 可使用 combined。只有新粒度/新 producer metadata
   在受控 A/B 中越过 drift 后,才重新调整 eager policy。
6. 中长期再评估 bgemm warp-specialization 与 H200 WGMMA 移植;不阻塞当前发布线。
