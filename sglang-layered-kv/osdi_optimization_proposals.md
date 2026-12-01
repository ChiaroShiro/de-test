# GB200 单份分层 KV 池（基于 TMA v2）的 OSDI 级优化方案与硬件协同分析

本文档面向 **4×GB200（NVLink NV18）PD 分离单份分层 KV 推理系统**（基于现有 `TMA v2`，核心内核位于 [`peer_kv_decode.cuh`](./python/sglang/kernels/jit/csrc/communication/peer_kv_decode.cuh)），对 Blackwell 关键硬件特性（**TMEM、DE、CLC、2-CTA、gather4**）及系统/算法协同方向进行物理边界核验，给出可用于 OSDI 投稿的核心系统创新候选方案、基于已有顶会工作的二次衍生优化空间，以及面向混合线性注意力模型（以 **Qwen3.5-35B-A3B Gated DeltaNet** 为例）的补充设计方案。

---

## 实验场景设置

本方案讨论的所有优化均基于以下统一的软硬件实验环境与评测口径：

- **硬件拓扑**：单节点 **4×NVIDIA GB200 GPU（Blackwell SM 10.0）**，4 卡之间通过 **NVLink NV18 全互联**（单向理论 900 GB/s，实测顺序读 ~778 GB/s）；单卡配置 192 GB HBM3e（实测顺序读 ~7000 GB/s）、152 SMs、228 KB SMEM/SM、256 KB TMEM/SM、~129.25 MiB L2 以及独立硬件解压引擎（DE）；GPU 侧经 NVLink-C2C（单向 450 GB/s）直连 Grace CPU 内存。
- **PD 分离部署（2P2D，TP=1 / DP=2）**：基于 SGLang 在 4 卡上部署 2 个独立 Prefill 进程（GPU 0/1，P0/P1）与 2 个独立 Decode 进程（GPU 2/3，D0/D1）。每张卡存放一份完整模型权重（`TP=1`），P/D 各自按数据并行独立处理不同请求（`DP=2`）；另由独立的第 5 个内存管理进程（`broker`）按层统一分配 4 卡显存，通过 **CUDA IPC** 映射到全部 4 个计算进程。
- **单份分层 KV 存储与优化起点（`TMA v2`）**：
  - **主评测模型**：`Qwen3-4B（BF16）`（36 层，32 Q heads / 8 KV heads，`head_dim=128`，单 token 单层 K+V = 4 KiB）。36 层 KV Cache 按层号轮询分配至 4 卡（每卡固定托管 9 层，即 `9/9/9/9`），全系统仅存**单份权威 KV**；Prefill 阶段通过“最终页租约直写”零拷贝写入目标物理槽位，交接阶段零 KV 拷贝。
  - **Decode 基线路径（`TMA v2`）**：每张 D 卡直接读本地 9 层 KV；其余 27 层远端 KV 由自研 SM100 融合内核（[`peer_kv_decode.cuh`](./python/sglang/kernels/jit/csrc/communication/peer_kv_decode.cuh)）经 NVLink TMA（连续页 2D affine / 离散页 `gather4`）直接拉入 SMEM 计算在线 Softmax，不在本地 HBM 保留 KV 副本，也不向 P 卡迁移 Q 计算。
  - **扩展模型场景**：第五节额外考察混合线性注意力模型 `Qwen3.5-35B-A3B`（40 层，30 层 Gated DeltaNet + 10 层 Gated Full Attention，3:1 交替），验证同时存在 $O(1)$ 循环状态与 $O(L)$ KV Cache 时的架构扩展性。
- **典型工作负载与参照基线**：
  - **核心负载**：覆盖长提示短输出（如 `8192 / 96 / C4`，2K 分块，重点看 TTFT 与常规 TPOT）以及短提示超长输出（如 `512 → 8192 / C8`，单 D 卡本地并发 `B=4`，重点看第 6145–8192 token 末窗 ITL 的高并发长上下文跨卡压力）。
  - **参照基线**：同机 2P2D 的原版 SGLang（FlashInfer 与 TRTLLM-Gen `page=16`）。原版在 P/D 两侧各保留完整 36 层 KV 并通过拷贝交接，Decode 全部 36 层均读取本地 HBM，作为本地无跨卡通信的性能参考上限。

Blackwell 已知的新特性、新硬件（可能不全，不要完全参照）：TMEM、DE、2-CTA、CLC、TMA新传输特性。可以查阅相关资料

---

## 一、硬约束与物理性能基准

### 1.1 系统设计三条硬约束
1. **严格 PD 算力隔离**：所有 Decode 计算（含 Attention）必须在 D 卡执行，**不将 Q 发送到 P 卡执行远端 Attention**（排除原仓库 `v2` Owner-Resident Attention 路线）。
2. **全局单份权威 KV**：各层 KV Cache 仅在全节点保存一份权威副本（分层分布在各卡显存中），**不在多卡显存间完整复制 KV**。
3. **聚焦非显然创新**：跳过“Prefill 改为 TMA 流水线”等直观工程优化，聚焦能够支撑 OSDI 核心系统论点的机制设计。

### 1.2 实测硬件与负载基准
- **4×GB200（SM 10.0）本机实测基线**（参考 `gb200_checks_v2/results.log` 与现有压测报告）：
  - 单卡规格：152 SMs，228 KB SMEM/SM，256 KB TMEM/SM（512 列），~129.25 MiB L2，NVLink NV18 单向理论 900 GB/s。
  - 本地 HBM3e 顺序读实测：**~7000 GB/s**（理论 8000 GB/s）。
  - 跨卡 NVLink 顺序读实测：**~778 GB/s**；单层 FlashInfer 跨卡直读约 **~688 GB/s**；2 张 D 卡同时访问同一张 P 卡出口时，单 D 卡物理天花板跌至 **~389–450 GB/s**。
- **典型瓶颈工作负载**（`Qwen3-4B BF16`，36 层按 `9/9/9/9` 分布于 2P2D，32 Q heads / 8 KV heads，每 token 每层 K+V = 4 KiB，单 D 卡每步需跨卡读 27 层远端 KV）：
  - **`512 → 8192 / C8`（单 D 卡本地 `B=4`，末窗 `L≈7700`）**：
    - 每步跨卡总读取量：**3.40 GB**。
    - 现有 `TMA v2` 远端 Attention 耗时：**6.80 ms**；端到端末窗 ITL：**9.41 ms**（单卡 Stock TRT 为 **2.95 ms**，存在约 3.2× 差距）。
  - **`8192 / 96 / C4`（平均有效 Decode `B≈1.05`）**：
    - `TMA v2` TPOT 为 **4.27 ms**（单卡基线 **2.91 ms**），已达到实测跨卡带宽上限的 ~78%–82%。
  - **本地非 Attention 计算窗口**：每步读本地 HBM 约 8 GB 模型权重 + GEMM/Norm/RoPE/LM Head 总耗时约 **2.25 ms**（平均每层 ~62.5 µs，且在 `B=1..4` 下基本不变，算力未饱和）。

### 1.3 物理底线与筛选标准
每生成一个 token 的远端通信时间受限于以下物理下界：

$$T_{\text{comm/token}} \ge \frac{V_{\text{wire}}}{B_{\text{eff}} \times k}$$

其中 $V_{\text{wire}}$ 为每步通过 NVLink 传输的实际字节数，$B_{\text{eff}}$ 为有效跨卡带宽，$k$ 为单次全量 KV 搬运所分摊生成的 token 数。

**由此导出两条筛选铁律**：
1. 任何**既不能缩小 $V_{\text{wire}}$、又不能提高分摊数 $k$、又不能把通信藏入 2.25 ms 本地计算窗口**的改动，都无法突破 6.80 ms 主瓶颈，不能单独作为 OSDI 核心创新点。
2. 即使做到 100% 完美的“计算-通信重叠”，如果 $V_{\text{wire}}$ 维持 3.40 GB（6.80 ms），端到端下界仍是 $\max(6.80, 2.61) = 6.80\text{ ms}$（仍比 Stock TRT 2.95 ms 慢 2.3×）。因此**单纯靠重叠无法解决长上下文并发瓶颈，必须同步削减单 token 等效跨卡字节数**。

---

## 二、候选硬件特性与方向的定量初筛（淘汰与降级）

### 2.1 直接淘汰（违背物理上限、已有实验证伪或直接撞车）

| 候选方向 | 淘汰依据（定量验证 / 已有工作核查） |
| :--- | :--- |
| **单独用 `2-CTA`（`cta_group::2` + `tcgen05`）优化现有 BF16 GQA Decode（`Q_len=1`）** | ① **瓶颈错配**：Decode Attention 100% 受限于 NVLink 带宽而非 Tensor Core 算力。本机 `gb200_checks_v2/results.log` 在 4096³ 纯计算 GEMM 上实测 2-CTA（`0.1519 ms`）vs 1-CTA（`0.1521 ms`）仅快 **1.001×**。<br>② **低算术强度**：Qwen3-4B 的 GQA 组大小仅 `G = 32/8 = 4`。即便借鉴 SGLang B300 算子用 `swapAB` 把 KV 维放 M=64/128 轴绕开 M 轴填充，N 维有效宽度仍只有 4，且完全不减少 1 字节 NVLink 传输。 |
| **直接对原始 BF16 KV 上硬件 DE，或用 DE 串行替代 TMA 拉全量 KV** | ① **原始 BF16 不可压缩**：BF16 低 7 位尾数接近均匀随机分布，LZ4/Snappy/Deflate 直接压原始 BF16 压缩比仅 ~1.00–1.05×（本仓库此前测试 CUDA VMM 在真实 Qwen3-4B BF16 KV 上仅 0.018% 零值，提速 <0.4%）。<br>② **串行吞吐倒挂**：Blackwell 硬件 DE 峰值输出约 **600–800 GB/s**（实测多在 ~500–650 GB/s），低于无拥塞单卡 NVLink 直读（~688–778 GB/s）。串行使用 DE 解压 100% KV 到本地 HBM 再算 Attention，总耗时满足 $\max(V_{\text{raw}}/B_{\text{DE}}, V_{\text{comp}}/B_{\text{NVLink}}) + T_{\text{local}}$，**反而慢于直接 TMA 读取**。 |
| **已实测证伪的旧路径（Owner L2 预取 / 碎片页整层 CE 暂存）** | 本仓库实验已证伪：`UBLKPF.L2` 在 129 MiB L2 下造成缓存抖动、速度变慢；碎片页整层 CE 暂存耗时 264.4 µs/层，比直接读（121.9 µs/层）慢超过 2×。 |
| **`multimem`（NVLS 组播）/ Lamport 轮询 与 B300 2× SFU** | ① **场景错配**：在 4 卡 2P2D（`TP=1, DP=2`）下，两张 D 卡处理不同请求、读各自独立的远端 KV，不存在多卡广播或规约需求；且 SGLang [`nvlink_comm.cuh`](./python/sglang/kernels/jit/csrc/distributed/nvlink_comm.cuh) 实测标注 `world_size < 8` 时组播写慢于点对点（仅在 ≥8 D 卡同步公共前缀摘要或 TP>1 扩展时有边际价值）。<br>② **2× SFU（SM103）**：仅利好 Softmax 受限的 Prefill，不解决 GB200 远端 NVLink 带宽受限的 Decode。 |
| **原样照搬已有顶会核心方案** | 直接做 Grace CPU NVLink-C2C 零拷贝（撞车 **DirectKV, OSDI '26**）、直接做静态 BF16 指数霍夫曼编码（撞车 **DFloat11, NeurIPS**）、仅做本地 TMEM/CLC/2-CTA Attention（撞车 **FlashAttention-4**）均无法单独作为 OSDI 创新点（但可做二次系统衍生，见第四节）。 |

### 2.2 降级为支撑组件的特性（不宜单独成文，但适合嵌入完整系统）

| 硬件特性 / 机制 | 单独做的局限 | 在完整系统中的正确角色 |
| :--- | :--- | :--- |
| **TMEM（256 KB/SM）** | 仅替换 `peer_kv_decode.cuh` 中的 `m16n8k16` 不减少 3.40 GB NVLink 流量，端到端收益仅 ~5%–15%，属于微架构调优。 | ① 结合 `swapAB`（`K` 放 M=64 轴、`Q` 放 N=8/16 轴），即使 `Q_len=1` 也可合法启用 `tcgen05` + TMEM，**腾空全部 228 KB SMEM 用于 4–6 级深 NVLink TMA 环形预取**（掩盖 >1000 cycle 跨卡 RTT）。<br>② 在多 token 投机验证或 NVFP4 在线反量化时消除寄存器溢出，保持高 occupancy。 |
| **CLC（Cluster Launch Control）** | 本机 `results.log` 实测 32,768 任务时仅比原子队列快 **1.013×**（省 0.3 µs），327,680 极细任务快 **1.126×**（省 24.7 µs）。对规整 `B=4×8192` 的 6.80 ms 几乎无影响。 | ① 处理**变长请求 / 稀疏 Top-K 页数不均**时的跨层持久化核负载均衡（消除 27 次 `merge_splits` 核启动开销）。<br>② 利用 `try_cancel` 硬件取消机制，在 TBO 计算-通信并发时按 Tile 粒度动态让出/抢占 SM，避免静态 Green Context 分区的气泡。 |
| **偏置分层放置（如 `3/3/15/15`）+ `.L2::cache_hint` + 纯 TBO** | 偏置分层可将远端层从 27 层降至 21 层（直降 22% 流量），但过于直观；`.L2::cache_hint`（`evict_first` 防流式 KV 冲垮本地权重 L2）偏工程细节；纯 TBO 不缩流量卡在 6.80 ms。 | 如果采用这个配置只是为了降低传输量，那就不要采用，如果设置后能搞出什么具有创新性的观察和方法才可以考虑该方法 |

### 2.3 参考 SGLang B200/B300（SM100/SM103）算子的可迁移内核机制

结合 SGLang 官方 B300 低延迟插件文档（`sgl-nvidia-mega` / `PORT-NOTES-sm103.md`）与本仓库内已落地的 SM100/SM103 算子代码，以下 4 项面向小 batch 与跨链路访存的硬件机制可直接迁移到“远端指针跨卡单份 KV”场景中（虽不能单独打破 3.40 GB/6.80 ms 物理墙，但作为主方案配套能显著压缩端到端延迟与 CUDA Graph 固定开销）：

1. **PDL（Programmatic Dependent Launch）+ “历史 KV 不可变”单流提前预取**
   - **参考实现**：[`sgl_kernel/utils.cuh`](./python/sglang/kernels/jit/include/sgl_kernel/utils.cuh)（`griddepcontrol.launch_dependents` / `griddepcontrol.wait`）、[`kimi_k3/comm/gemm_ag.cuh`](./python/sglang/kernels/jit/csrc/kimi_k3/comm/gemm_ag.cuh)。
   - **远端指针映射**：每层 `peer_kv_decode` 读取的 99.99% 历史远端 KV 页是前序步已写定、**完全不依赖本层 `QKV GEMM / QK-Norm+RoPE` 输出的不可变数据**。前驱核提前发射 `launch_dependents` 后，`peer_kv_decode` 在调用 `griddepcontrol.wait` 之前即可先发 `prefetch.tensormap` 与首批不可变历史远端 KV 页的 TMA 加载进 SMEM 环，待 `wait` 通过（本层 `Q` 与最新 1 token KV 落盘）立刻计算 MMA；尾部同理提前触发后继 `O_proj` / `MLP` 预加载本地权重。
   - **预期收益**：单流无需多流/Green Context 同步开销，每层掩盖 ~15–30 µs，27 层预计可省 **~0.4–0.8 ms/step**（在 `8192/96/C4` 这类低并发场景下收益尤其显著）。

2. **`swapAB`（调换 MMA 的 M 与 N 轴）打通小 `Q_len` 下的 `tcgen05` + `TMEM` 路径**
   - **参考实现**：[`deepseek_v4/wo_a_fused.cuh`](./python/sglang/kernels/jit/csrc/deepseek_v4/wo_a_fused.cuh)（将长维度放 M=64 轴、少 token 放 N=16 轴）。
   - **远端指针映射**：对 `Q × K^T` 将 KV token 维放 M=64（或 2-CTA M=128）轴、`Q` 头放 N=8/16 轴；对 `P × V` 将 `head_dim=128` 放 M 轴。这使得即便在 `Q_len=1` 也能合法启用 `tcgen05` + `TMEM`，彻底释放 228 KB SMEM 用于多级深 NVLink TMA 环形流水。

3. **Cluster Split-KV + `st.async.shared::cluster`（DSM 片上归约）替代 27 次 `merge_splits`**
   - **参考实现**：[`deepseek_v4/wo_a_fused.cuh`](./python/sglang/kernels/jit/csrc/deepseek_v4/wo_a_fused.cuh)（通过 `mapa.shared::cluster` 与 `st.async.shared::cluster.mbarrier::complete_tx::bytes` 完成片上 Split-K 归约）。
   - **远端指针映射**：将长序列 Split-KV 放入同一个 CTA Cluster（如 4 或 8 个 CTA），各 CTA 分别拉取一段远端 KV 页算出局部 `(O_i, m_i, l_i)` 后，直接通过 DSM 写入主 CTA 的 SMEM 信箱完成片上在线合并。结合本机 `gb200_checks_v2/results.log` 实测 DSM 延迟仅 **222 cycles（~0.12 µs）**，可彻底省去 27 个远端层独立的 `merge_splits` 核启动与 HBM 往返（预计省 **~150–270 µs/step** 并精简 CUDA Graph 节点）。

4. **反向本地权重 L2 预取（`cp.async.bulk.prefetch.L2.global`）**
   - **参考实现**：[`memory/weight_prefetch.cuh`](./python/sglang/kernels/jit/csrc/memory/weight_prefetch.cuh)。
   - **远端指针映射**：与已证伪的 `owner_page_prefetch.cuh`（预取海量远端 KV 冲垮 Owner L2）方向相反——当 D 卡等待远端 NVLink 拉取 Layer $L$ 的 KV（~250 µs）时，**D 卡本地 HBM3e（7000 GB/s）完全空闲**。此时可用 2–4 个 warp 将即将执行的本地 `W_o`（~20 MB）及部分 `W_gate_up` 预热进本地 129 MiB L2，同时远端 KV TMA 加载挂 `.L2::cache_hint`（`evict_first`）避免冲刷权重，27 层理论可省 **~0.2–0.5 ms/step**。

5. **B200/B300 底层工程要点与代际避坑**：
   - **跨链路 TMA 两条铁律**（见 [`kvcacheio/hicache_tma.cuh`](./python/sglang/kernels/jit/csrc/kvcacheio/hicache_tma.cuh)）：① 单 SM 到 L2 写端口带宽固定，需通过 CTA 数量（block quota）精确控制后台预取的链路占比；② TMA 引擎按固定 op/s 处理，必须将连续页合并为单个 1D bulk 或 2D box，严禁逐 row 发包。
   - **SM100+ 微架构技巧**：优先用 Blackwell 256-bit 宽向量访存（32 B/指令，`kMaxVecBytes=32`）、`prefetch.tensormap` 预热描述符，以及在生产者/消费者寄存器需求显著不对称时使用 `setmaxnreg`（见 [`kimi_k3/attn_res/fused_tma.cuh`](./python/sglang/kernels/jit/csrc/kimi_k3/attn_res/fused_tma.cuh)）。
   - **面向 B300（SM103）兼容性**：SGLang B300 文档明确提示 SM103 下调了 INT8 Tensor Core 吞吐，低精度路径应锁定 **FP8 / NVFP4** 而非 INT8；同时注意 `sm_100a` / `sm_103a` 需分别编译 SASS，单 CTA 动态 SMEM 上限 ~227 KiB、Cluster 上限 16 CTA。

---

## 三、通过核验的 4 个核心 OSDI 候选系统方案

### 方案 1：Zero-SM Peer-DE 后台解压预取 + 压缩超页 + 前台 TMA 异构双引擎执行

**适用定位**：最紧扣 GB200 独有固定功能硬件 DE，直接承接现有 `bench_peer_de.cu` / `bench_peer_de.py` 的底层验证成果。

#### 1. 核心系统洞察（如何绕开 DE 600 GB/s 串行瓶颈）
- 不将 DE 当作 TMA 的串行替代品，而是利用 **DE 占用 0 个 SM** 的硬件属性，切入现有 `TMA v2` 中 **2.25 ms 完全空闲的 NVLink + DE 时间窗**（此时 152 个 SM 满载运行 QKV/O/MLP GEMM）。
- 已有验证表明 Blackwell `cuMemBatchDecompressAsync` 支持 **Peer-Read DE**：本地 DE 直接跨 NVLink 读取远端 GPU 显存中的压缩流并解压到本地 HBM 暂存环，**零接收端压缩缓冲中转、零 SM 争用**。
- DE 写本地 HBM 约占用 500 GB/s 带宽，仅占 GB200 本地 HBM3e 实测带宽（~7000 GB/s）的 **~7%**，对同期 GEMM 读取本地权重的干扰极低。

#### 2. 关键机制设计
1. **写满定型超页（Sealed Super-Page）+ 尾页未压缩双态管理**：
   - 硬件 DE 需单分块 ≥ 64 KiB 才能打满吞吐。系统将连续 64–128 个 token 聚合成超页（如 64 tokens × 4 KiB = 256 KiB）。
   - 仅对**写满定型的历史超页**在 Owner 卡异步压缩并单份持久化；正在逐 token 追加的**最新尾页保持未压缩态**，避免逐 token 重复压缩。
2. **面向硬件 LZ4/Deflate 的可压缩编码（两条可选子路线）**：
   - **路线 1A（严格 100% 位级无损）**：将 BF16 拆分为高字节平面（1 bit 符号 + 7 bit 指数，信息熵 ~2.5–3 bit，LZ4/Deflate 压缩比 2.5–3.5×）与低字节平面（7 bit 尾数，不压缩），或超页内字节洗牌后送 DE，整体无损缩减 **~30%–35%** 显存与跨卡流量。
   - **路线 1B（低精度/残差超页，收益最大）**：定型超页采用 FP8 或分组 INT4（或低精度主干 + 稀疏异常值）叠加字节洗牌后再走硬件 LZ4/Deflate，相对原始 BF16 总字节缩减 **3.5×–6×**，彻底消除 2D 争抢 1P 出口时的 NVLink 拥塞。
3. **后台 DE + 前台 TMA 双引擎协同调度**：
   - **后台流（DE，0 SM）**：在 Layer $L$ 的 GEMM 窗口内，预解压 Layer $L+1$（或按吞吐预算切分的历史超页）到本地固定容量双缓冲环（仅占数十 MB，算完即覆写，不破坏全局单份权威 KV 语义）。
   - **前台流（SM TMA）**：Layer $L+1$ Attention 启动时，已解压在本地暂存区的超页直接走本地 7000 GB/s 读出；**仅未压缩尾页与超出 DE 预算的剩余分片由 SM TMA 跨 NVLink 直读**。

#### 3. 定量收益估算（`512→8192 C8`，3.40 GB/step）
- 在 2.25 ms 本地计算窗口内，按实测 500 GB/s Peer-DE 输出计算，**零 SM 开销即可后台物化 `2.25 ms × 500 GB/s = 1.125 GB` 数据到本地 HBM**。
- **路线 1A（纯无损）**：后台 DE 免费消化 1.12 GB（线缆仅传 ~0.75 GB），前台 TMA 直读剩余 ~2.28 GB（~3.3 ms），端到端 ITL 从 **9.41 ms 降至 ~5.8–6.2 ms**（在 2D 撞 1P 拥塞下收益更大）。
- **路线 1B（FP8/低精度 + DE + `3/3/15/15` 偏置）**：需跨卡总原始量降至 ~1.32 GB（压缩后线缆仅 ~0.6–0.8 GB），后台 DE 在 2.25 ms 内几乎可全量消化，前台仅需少量 TMA 补尾页，**端到端 ITL 理论可降至 ~3.1–3.6 ms**（逼近单卡 Stock TRT 2.95 ms）。

#### 4. 关键风险与前置验证项
- 单次调用 `cuMemBatchDecompressAsync` 处理单层几十 MB（几十到数百个 64 KiB chunk）时的启动开销与实际吞吐（若启动延迟 > 20–30 µs，需采用跨请求/跨多层批量提交）。
- P 卡 Prefill 结束时异步压缩超页的算力占用不能拖慢 TTFT。

---

### 方案 2：投机验证驱动的跨卡 Attention + TBO 双微批 + CLC 弹性 SM 抢占与 TMEM/2-CTA 核

**适用定位**：**100% 严格数学无损**，且是唯一能够将 **TMEM、2-CTA、CLC** 三项 Blackwell 特性全部从“微调冗余”转化为“系统刚需”的完整闭环方案。

#### 1. 核心系统洞察
- 在 `Q_len=1` 条件下，跨卡单份池存在两个同源死结：① 每搬运 3.40 GB 历史 KV 仅产出 1 个 token，通信/计算比高达 3:1，导致 TBO 无法遮盖通信；② GQA `G=4` 导致单请求查询行数极小（仅 4 行），即便用 `swapAB` 把 KV 放 M 轴强行接入 `tcgen05`，N 维算术强度依然极低，无法发挥 `2-CTA` 与高密度 Tensor Core 优势。
- 在 D 卡本地挂载轻量级投机草稿头（如 EAGLE-2/3 或 MTP，参数量 <2%，**100% 在 D 卡本地执行，零跨卡流量、不破坏 PD 隔离与单份 KV**），每步提出 $k=4\sim 8$ 个候选 token（或树验证 $Q_{\text{len}}=8\sim 16$），主模型在 D 卡上**一次跨 NVLink 读取 3.40 GB KV，同时验证全部 $Q_{\text{len}}$ 个 Q**。

#### 2. 物理账本变化与硬件特性激活
1. **单 token 等效跨卡流量缩减 $k_{\text{acc}}$ 倍**：假设平均每步接受 $k_{\text{acc}}=4$ 个 token，单次 3.40 GB 搬运分摊给 4 个 token，等效流量降至 **`0.85 GB/token`**，等效跨卡耗时从 `6.80 ms` 降至 **`1.70 ms/token`**。
2. **通信/计算比从 3:1 反转为接近 1:1，激活 TBO 双微批全重叠**：
   - 验证步 GEMM 的有效 batch 从 $B$ 扩大为 $B \times Q_{\text{len}}$（如 `4 × 8 = 32` 或 `4 × 16 = 64`），本地非 Attention 计算窗从 `2.25 ms` 扩大至约 `3.5–5.0 ms`；跨卡 KV 读量不变（叠加 `3/3/15/15` 偏置后约 `~5.3 ms`）。
   - 通信时间（~5.3 ms）与本地计算时间（~4.0–5.0 ms）进入同一量级。采用 **TBO 双微批交错**后，通信基本完全藏入计算，折合单 token 端到端延迟理论可达 **`~1.5–1.9 ms/token`**（在 100% 无损前提下甚至快于普通单卡自回归基线 2.95 ms）。
3. **TMEM + 2-CTA + CLC 同步成立**：
   - **`TMEM` + `2-CTA`**：当 $Q_{\text{len}}=16\sim 32$ 时，$M = Q_{\text{len}} \times G = 64\sim 128$，精准匹配 `tcgen05` 1-CTA（`M=64`）与 `2-CTA`（`M=128`）Tile 形状；将暴涨 16–32 倍的 MMA 累加器迁入 **256 KB TMEM**，避免寄存器溢出，同时空出完整 **228 KB SMEM** 维持 4–6 级深 NVLink TMA 预取环。
   - **`CLC` 弹性 SM 抢占**：投机树深度、接受率与上下文长度动态变化，静态 Green Context 划分 SM 易产生等待气泡。基于 **CLC 持久化核 + `try_cancel`**，跨卡通信核可在 Tile 边界按需让渡/窃取 SM，并动态均衡 batch 内变长请求的 KV 切分负载（省去 27 次 `merge_splits` 启动开销）。

#### 3. 风险与评估重点
- 投机接受率受任务类型影响（代码/推理高，高熵开放文本较低，通常在 2.5–5× 区间），评测需覆盖多类数据集并展示低接受率场景的收益下界。

---

### 方案 3：本地轻量页摘要 + SM100 `gather4` 稀疏跨卡 TMA + CLC 变长持久化核

**适用定位**：面向 **32K–128K 超长上下文**（全量传输即使降为 FP8 仍触及带宽物理极限的场景）。

#### 1. 核心机制（不复制 KV、不向 P 卡发 Q）
1. **本地极简元数据摘要**：P 卡每写满一个 KV 页（如 64 tokens），向 D 卡同步该页逐 KV head 的极简 Key 摘要（如 min/max 或 mean 向量，仅占原始 KV 体积的 **1.5%–3%**）；完整 K、V 仍全局单份留在 Owner 卡。
2. **D 卡本地两阶段稀疏检索**：Decode 时，D 卡用当前 Q 与本地页摘要做极快粗筛（< 20 µs），为每个请求、每个 KV head 独立挑出 Top-K 关键页（如 8K 选 Top-1K，32K 选 Top-2K），**跨卡流量直接削减 80%–90%**（`512→8192 C8` 下 3.40 GB → **~0.42 GB**，跨卡耗时仅 **~0.65 ms**，远小于 2.25 ms 本地计算窗）。
3. **精准匹配 SM100 `gather4` TMA 与 CLC**：
   - **`cp.async.bulk.tensor.tile.gather4`**：稀疏选出的远端页在物理显存中高度离散。Blackwell 新增的 4 索引聚簇 TMA 允许单条指令按 4 个离散页偏移直接从 NVLink 远端显存将非连续页异步聚簇加载进本地 SMEM，解决离散访存指令与地址开销问题（无需远端重排或低效 CE 拷贝）。
   - **CLC 硬件负载均衡**：不同请求及不同 head 按动态阈值选出的有效页数差异悬殊，CLC 动态工作窃取可在微秒级内抹平尾部拖尾并取消 `merge_splits` 归约核。

#### 2. 风险与评估重点
- 属于近似注意力机制，OSDI 审稿会重点核查长文本精度损失（必须在 LongBench / RULER / Needle-in-a-Haystack 上验证近无损曲线）；在 Related Work 中也需与本仓库面向单机多级 HiCache 索引/淘汰管理的 [`kvcacheio/hisparse_spec.cuh`](./python/sglang/kernels/jit/csrc/kvcacheio/hisparse_spec.cuh) 明确区分（本方案聚焦多卡单份远端指针的 `gather4` 零重排直读）。

---

### 方案 4：Blackwell 原生 NVFP4 单份权威 KV + TMEM 在线反量化 + 偏置分层与 TBO（底座/叠加方案）

- **物理硬账**：全局单份权威 KV 直接采用 Blackwell 硬件原生 **NVFP4（E2M1 + 微块缩放，约 4.5 bit/元素）**，将 `3.40 GB` 缩减至 **`~0.96 GB`**；叠加 `3/3/15/15` 偏置分层放置（远端 27 层 → 21 层）后进一步降至 **`~0.75 GB`**（按 680 GB/s 实测约 **1.10 ms**，**首次在物理上小于 2.25 ms 本地计算窗口**）。
- **微架构配套**：用 TMEM 承接在线反量化与累加器、用 228 KB SMEM 建 4–6 级深 TMA 流水 + `.L2::cache_hint`（`evict_first` 防污染权重 L2），叠加 TBO 后端到端 ITL 理论可达 **~2.8–3.2 ms**。
- **投稿定位**：单独以“NVFP4 量化 KV”立论在 OSDI 系统深度偏薄，建议作为 **方案 1（压缩后端）** 或 **方案 2（正交加速项）** 的统一底座。

---

### 3.5 四个核心方向横向对比

| 候选方案 | 核心用到的 GB200 特性 | 突破 6.80 ms 通信墙机制 | 精度语义 | OSDI 创新度 | 工程复杂度 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **方案 1：Zero-SM Peer-DE + TMA 双引擎** | **DE（Peer-Read）** + TMA | 2.25 ms 计算窗免费后台解压 ~1.12 GB + 超页压缩降线缆流量 | 1A：100% 无损<br>1B：低精度近无损 | **极高**（首个将 Blackwell DE 构建为零 SM 跨卡计算-通信重叠双引擎的系统） | 中高 |
| **方案 2：投机验证 + TBO + CLC + TMEM/2-CTA** | **TMEM + 2-CTA + CLC** + TMA | 单次搬运分摊 $k$ token，通信/计算比 3:1→1:1 激活 TBO 全重叠 | **100% 严格无损** | **极高**（把投机验证定义为解耦池的带宽放大与硬件 Tile 适配原语） | 高 |
| **方案 3：页摘要 + `gather4` 稀疏 + CLC** | **`gather4` TMA + CLC** + TMEM | 本地粗筛砍掉 80%–90% 远端页流量（3.40 GB → ~0.42 GB） | 近似（需验精度） | **高**（32K–128K 超长上下文场景优势突出，无远端重排） | 中高 |
| **方案 4：NVFP4 单份 KV + TMEM + 偏置 + TBO** | **NVFP4 + TMEM** + `.L2::cache_hint` | 位宽缩减 3.5× + 偏置降 22%（3.40 GB → 0.75 GB < 2.25 ms 窗） | 量化低精度 | **中**（建议作为底座或正交叠加项，不宜单独成文） | 中 |

---

## 四、基于已有顶会“撞车方向”的二次衍生与进阶优化空间

虽然 **DFloat11、DirectKV、FlashAttention-4、ShadowKV/Quest** 等已有工作的核心思路不能原样照搬作为 OSDI 的独立创新点，但**它们暴露的硬件/系统边界恰恰为进一步设计提供了现成的支点**。在你的 4×GB200 单份分层池约束下，可在其基础上做如下四项二次重构，既能作为主方案的深度扩展，也能实打实带来额外性能提升：

### 4.1 基于 DFloat11（BF16 指数熵编码）→ 单份位面拆分存储 + 0-SM DE 弹性精度协议
- **原工作局限**：DFloat11 依赖离线统计与自定义 CUDA 霍夫曼解码核，只适合静态模型权重，无法零开销用于动态增长的 KV Cache，且不支持运行期动态调精。
- **二次衍生设计（Single-Copy Bit-Plane Disaggregation）**：
  - 放弃软件霍夫曼解码，在超页定型时将 BF16 无损拆分为两个物理平面单份存储于 Owner 卡：
    - **Plane 0（高字节平面：1 bit 符号 + 7 bit 指数）**：经硬件 LZ4/Deflate 压缩 2.5–3.5× 存放；
    - **Plane 1（低字节平面：1 bit 指数低位 + 7 bit 尾数）**：原始未压缩存放（总显存反而比原生 BF16 省 ~30%）。
  - **额外优化空间——“单份存储，按需动态切换读精度”**：
    - 对近期关键页或低并发请求：后台 0-SM DE 解压 Plane 0 + 前台 TMA 读 Plane 1，合并还原 **100% 比特级无损 BF16**；
    - 对极远冷历史页或遭遇 2D 撞 1P 出口拥塞时：**跳过 Plane 1，仅由后台 DE 读取 Plane 0（或 Plane 0 + 截断低字节，等价 FP8 精度）**，在不重新量化、不存第二份副本的前提下，**瞬间再砍掉 >50% 的跨卡流量**。

### 4.2 基于 DirectKV（OSDI '26，Grace CPU C2C 零拷贝）→ 三级单份分层池 + 跨 C2C 硬件 DE 带宽突破
- **原工作局限**：DirectKV 直接经 NVLink-C2C 从 Grace CPU 内存零拷贝拉取未压缩 KV，性能被死锁在 C2C 单向 **450 GB/s** 物理上限。
- **二次衍生设计（NVLink + C2C 统一三级池 + C2C-DE）**：
  - GPU 间 NVLink（~778 GB/s）高于 DE 输出上限（~500–650 GB/s），但 **Grace CPU 的 NVLink-C2C（450 GB/s）恰恰低于 DE 输出上限！**
  - 将冷上下文的压缩超页下沉至 Grace CPU LPDDR5X（保持全节点含 CPU 仅单份），由 GPU 硬件 DE 直接跨 C2C 拉取压缩流并解压（压缩比 2× 时，450 GB/s 线缆可喂饱 600+ GB/s 的 DE 解压输出，且 0 SM 占用）。
  - **额外价值**：在论文可扩展性章节中，可将系统从“4 卡 GPU 分层池”自然扩展为“GPU HBM + Grace CPU LPDDR5X 统一单份池”，在不增加 GPU 显存占用前提下支撑 256K–1M 超长上下文，同时正面展示相对 DirectKV 的跨 C2C 带宽突破。

### 4.3 基于 FlashAttention-4（本地 TMEM/CLC/2-CTA）→ NVLink 出口拓扑感知 CLC 调度与自适应深流水
- **原工作局限**：FA4 假设所有 KV 块位于同质本地 HBM，延迟与带宽均一。
- **二次衍生设计（Topology-Aware Cross-GPU CLC）**：
  - 在 4×GB200 单份分层池中，同一张 D 卡访问不同层面对三类异构链路：本地层（7000 GB/s）、空闲远端 P 卡（~778 GB/s）、与另一张 D 卡发生出口争抢的远端 P 卡（~389 GB/s），带宽相差 **2×–18×**。
  - 在 FA4 的持久化 CLC 核基础上，引入 **NVLink 出口拥塞感知的跨层/跨块调度顺序**：2 张 D 卡在同一步内以错开的 Owner 顺序遍历远端层（如 D0 优先访问 P0→P1→D1，D1 优先访问 P1→D0→P0），并由 CLC 根据动态完成速度自动窃取空闲链路 Tile，最大化消除 2D 撞 1P 的出口热点；同时利用 TMEM 腾空的 228 KB SMEM，对远端层启用 4–6 级深预取队列，而对本地层保持 2 级轻量队列以换取更高并发 CTA 数。

### 4.4 基于 ShadowKV / Quest（稀疏注意力）→ 面向 SLO 的跨卡带宽预算自适应弹性拉取
- **原工作局限**：现有稀疏注意力多为静态固定 Top-K（或固定压缩比），低并发带宽充裕时仍白白损失精度，高并发超长上下文时又可能突破延迟 SLO。
- **二次衍生设计（SLO-Guided Elastic `gather4` Fetching）**：
  - 系统在每步 Decode 调度前，已知当前批尺寸 $B$、各请求长度 $L_i$ 以及本地计算窗口预算（~2.25 ms）。
  - 当总远端传输量 $V_{\text{total}} / B_{\text{eff}} \le 2.25\text{ ms}$（低并发或短上下文）时，自动关闭稀疏筛选，**全量无损拉取**；
  - 当超过计算窗口预算时，根据剩余带宽预算实时计算每层允许的精确页数上限 $K_{\text{budget}}$，自动切换至 `gather4` 稀疏拉取，**将远端通信时间严格锁定在本地计算窗口以内**，把“近似稀疏算法”升级为面向尾延迟 SLA 的弹性系统控制机制。

---

## 五、补充探索：线性注意力混合架构（以 Qwen3.5-35B-A3B Gated DeltaNet 为例）的设计空间

随着 Qwen3.5 系列等混合架构（**Linear Attention / Gated DeltaNet + Full Attention + MoE**）成为新一代长上下文主力模型，单份分层池面对的对象不再只有只读追加的 KV Cache，还出现了类似 Mamba Cache 的固定大小循环状态矩阵。下面基于 **Qwen3.5-35B-A3B** 的真实架构参数做定量拆解，并提出 **3 个具体的补充设计方案**。

### 5.1 Qwen3.5-35B-A3B 缓存特征的物理不对称性

根据 Qwen3.5-35B-A3B 架构规格（共 **40 层**，`full_attention_interval = 4`）：

| 层类型 | 层数与占比 | 单层单请求状态结构 | 单请求全模型总容量 | 随序列长度 $L$ 的增长 | Decode 访存模式 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Gated DeltaNet（线性注意力）** | **30 层（75%）** | 循环状态矩阵 $S_t$：`[32, 128, 128]`（FP32 = **2.0 MiB**，BF16 = **1.0 MiB**）<br>短卷积窗（kernel=4）：**~48 KiB** | **恒定 60 MiB（FP32）**<br>或 **30 MiB（BF16）** | **$O(1)$ 完全恒定**（2K 与 256K 大小完全相同） | **每步 100% 原地读-改-写（Read-Modify-Write）** |
| **Gated Full Attention（全注意力）** | **10 层（25%）** | 2 KV heads × 256 dim × 2（K,V）× BF16 = **2 KiB / token / 层**（仅为 Qwen3-4B 的一半） | `L=8K`：**160 MiB**<br>`L=32K`：**640 MiB**<br>`L=128K`：**2.56 GiB** | **$O(L)$ 线性暴涨** | **历史页 100% 只读，仅尾部追加 1 token** |

**核心物理矛盾暴露**：
- 如果沿用均匀分层（4 卡各放 10 层），每张 D 卡有 22–23 个远端 Gated DeltaNet 层驻留在其他卡上。由于 $S_t$ 是**原地读-改-写**，每步 Decode 不仅要跨 NVLink 读出 2 MiB，还必须把更新后的 2 MiB **写回远端 Owner 卡**——**双倍跨卡流量（4 MiB/层/请求/步）+ 双向写回同步延迟**，完全背离线性注意力的设计初衷！
- 反过来，即使单 D 卡承载 64 个并发请求，全部 30 层 DeltaNet 状态总和也仅 `64 × 60 MiB = 3.84 GiB`（不到 GB200 192 GB 显存的 **2%**）；真正撑爆单卡显存、迫切需要多卡分层池化的是占 25% 层数的 Full Attention KV！

### 5.2 面向 Gated DeltaNet 混合架构的 3 个补充创新方法

#### 补充方法 A：语义感知的异构分层归属与单次所有权移交（Semantic-Aware Placement & Single-Shot Ownership Handoff）
- **核心设计（严格守住全局单份状态 + PD 算力隔离）**：
  - **解耦两类层的存储归属策略**：
    1. **10 层 Full Attention KV**：继续按全局单份跨 4 卡分层池化（充分利用 P+D 全部显存承载超长上下文）。
    2. **30 层 Gated DeltaNet 状态**：**不采用“P 卡长期持有、D 卡每步远端读写”**，而是执行 **Prefill 完成时的单次所有权移交（Single-Shot Ownership Handoff）**——Prefill 结束瞬间，P 卡经异步 TMA/CE 将该请求 30 层固定大小的 60 MiB 终态一次性转移至目标 D 卡，**并立刻释放 P 卡槽位**（全生命周期内活跃状态全局始终仅 1 份，零副本冗余；实现时可直接参考并升级本仓库 [`kvcacheio/transfer_mamba.cuh`](./python/sglang/kernels/jit/csrc/kvcacheio/transfer_mamba.cuh)，将其 16 B `uint4` 拷贝升级为 Blackwell 32 B 宽指令或 1D bulk TMA）。
  - **前缀缓存兼容机制**：针对多请求共享前缀，P 卡仅为**命中频次达标的热点前缀边界**保留只读快照（Checkpoint State）；普通独有请求移交后直接清空 P 卡线性状态。
- **定量收益**：
  - 单请求 60 MiB 移交在 778 GB/s NVLink 上仅耗时 **~77 µs**（一次性开销，完全可隐藏在最后 1 个 Full Attention Prefill 层计算中）；
  - 移交完成后，**整整 75%（30/40 层）的网络层在 Decode 阶段彻底消除跨卡 Read-Modify-Write 通信**，全部走 D 卡 7000 GB/s 本地 HBM；
  - 剩余 10 层 Full Attention（每 token 仅 2 KiB/层）在 `B=4, L=8192`、4 卡池化下（单 D 卡约读 7.5 远端层），每步总跨卡流量从 Qwen3-4B 的 `3.40 GB` 骤降至仅 **`0.48 GB`**（按 700 GB/s 仅需 **~0.69 ms**）。

#### 补充方法 B：利用 `3:1` 混合结构的“3 线性层计算窗掩盖 1 全注意力层远端预取”（3-to-1 Interleaved Prefetch）
- **核心洞察**：Qwen3.5-35B-A3B 的层排布严格为 `[DeltaNet, DeltaNet, DeltaNet, FullAttn] × 10`。在叠加补充方法 A 后，**每遇到 1 个需要跨卡拉 KV 的 Full Attention 层之前，D 卡都会连续执行 3 个完全无跨卡通信的本地 DeltaNet + MoE 层**。
- **系统流水线设计**：
  - 在纯 Transformer（如 Qwen3-4B）中，每 1 层计算窗（~62.5 µs）对应 1 次远端 KV 拉取（~250 µs），计算窗远小于通信时间；
  - 在 Qwen3.5 的 `3:1` 周期结构中，**连续 3 个本地 DeltaNet + MoE 层的全部计算时间（实测预估约 `0.6–0.9 ms`）形成了一个天然的长计算窗口**。系统在该窗口启动瞬间，立即通过 **0-SM 硬件 DE（若压缩）** 或 **少量 SM 的异步 TMA 流（受 CLC 弹性调度）**，将下一个远端 Full Attention 层的 KV 预取至 D 卡一个**单层大小的固定双缓冲暂存区**（算完立刻覆写给 4 层之后的下一个 Full Attention 层，不违反全局单份存储）。
- **定量账本**：
  - 单层 Full Attention 远端 KV 在 `B=4` 下的大小：
    - `L = 8K`：**64 MiB**（按 600 GB/s 后台拉取仅需 **0.107 ms**，远小于 0.6–0.9 ms 的 3 层计算窗）；
    - `L = 32K`：**256 MiB**（后台拉取 **0.43 ms**，仍完全藏入 3 层计算窗）；
    - `L = 64K`：**512 MiB**（后台拉取 **0.85 ms**，仍可接近 100% 掩盖！）。
  - **结论**：对于 3:1 混合线性注意力模型，结合方法 A + 方法 B，**即便在 100% 无损 BF16、不向 P 卡发 Q、全节点单份 KV 的严格约束下，32K–64K 并发场景也能实现接近零跨卡通信暴露的理想 Decode 吞吐**。

#### 补充方法 C：基于 Delta-Rule 低秩更新的“Rank-1 增量日志（Delta-Log）”与 DE 压缩前缀检查点池
- **解决的高阶痛点**：在以下两类场景中，无法简单靠单次移交解决线性状态问题：① **在线性层上执行投机解码（Speculative Decoding）或树搜索/回滚**（原地修改 $S_t$ 无法回滚，传统做法必须每分支完整拷贝 60 MiB 状态导致显存爆炸）；② **大规模多轮对话共享前缀检查点池（Radix DeltaNet State Pool）**（1000 个前缀检查点即占 60 GB，必须跨卡单份池化并按需热加载）。
- **核心数学特性**：Gated DeltaNet 的单步状态更新为：
  $$S_t = \alpha_t S_{t-1} + \beta_t k_t \otimes \Delta v_t, \quad \Delta v_t = v_t - \alpha_t S_{t-1}^\top k_t$$
  尽管完整状态 $S_t$ 高达 **2.0 MiB**，但每步的变化量严格是一个**标量衰减 + Rank-1 外积**，仅由 32 个 head 的向量 $(\alpha_t, \beta_t k_t, \Delta v_t)$ 完整决定，单步体积仅 **16–32 KiB**——**比完整状态小 64×–128×**。
- **两项具体系统机制**：
  1. **近零拷贝投机回滚与 WY 块合并（Speculative Delta-Log）**：投机验证或分叉探索期间不直接覆写基础状态 $S_0$，仅在 SMEM/局部显存追加 16–32 KiB/步的 Rank-1 增量日志；被拒绝的草稿分支直接丢弃日志尾部即可零代价回滚；被接受的 $k$ 个 token 通过 Chunkwise WY 表示一次性合并为矩阵乘（可直接映射至 **Blackwell `tcgen05` + TMEM**），同时提升算术强度并消除多份 60 MiB 状态拷贝。
  2. **跨卡前缀检查点池的位面压缩 + 硬件 DE 按需热加载**：对于池化在多卡（或 Grace CPU C2C）中的大量 60 MiB FP32 前缀检查点，利用 $S_t$ 指数位高度集中的特性做位面重排/低精度压缩后单份存放；新请求命中前缀时，直接由目标 D 卡调用 **0-SM Peer-DE** 在数十微秒内跨卡解压加载，压缩前缀池显存 2×–3× 且零 SM 干扰完成热启动。

---

## 六、前置最小可行性验证实验清单（每项 ≤ 1 天）

在全面修改 SGLang 框架前，建议在 GB200 上优先运行以下 4 个独立微基准，直接测出决定主攻路线的关键硬件常数：

1. **实验 1（验证方案 1：DE 后台双引擎）** — 基于现有 `bench_peer_de.cu`：
   - 采集真实 Qwen3-4B KV 张量，测 **(a) BF16 高字节平面洗牌** 与 **(b) FP8 + 字节洗牌** 在 64 KiB chunk 下的 LZ4/Deflate **实际压缩比**、**Peer-DE 输出吞吐（GB/s）** 及批量提交 64–256 个 chunk 的端到端启动延迟。
   - **并发干扰测试**：流 A 满载跑 8 GB 权重本地 GEMM（模拟 2.25 ms 窗口），同时流 B 跑 Peer-DE 跨卡解压 1 GB 到本地 HBM，测量流 A GEMM 延迟增幅（若增幅 < 8% 且 Peer-DE 输出 > 450 GB/s，方案 1 物理收益完全坐实）。
2. **实验 2（验证方案 2：投机验证 + TMEM/2-CTA + TBO）**：
   - 将 `peer_kv_decode.cuh` 的单请求 `Q_len` 从 1 扩至 `4 / 8 / 16`，实测读取同一份 3.40 GB KV 的核耗时增幅（验证多 token 几乎零增量分摊跨卡流量）。
   - 实测 Green Context（如 28 SM 跑跨卡 TMA + 124 SM 跑本地 GEMM）下的计算-通信并发效率，确认无隐性 L2/发射通道瓶颈。
3. **实验 3（验证方案 3：`gather4` 稀疏跨卡 TMA）**：
   - 编写独立 SM100 微基准，在 8K/32K 远端 KV 池中随机抽取 12.5% 的 64-token 离散页，对比 **`gather4` 跨卡 TMA** 与 **逐页 TMA** 的有效跨卡带宽（验证离散稀疏访存能否维持 > 500 GB/s）。
4. **实验 4（验证第五节补充方向：Qwen3.5-35B-A3B 混合层移交与 3:1 预取）**：
   - 在 2 卡 NVLink 上实测 60 MiB 状态单次异步移交耗时（核验是否稳定 ≤ 100 µs），以及在 3 个连续本地 DeltaNet + MoE 层计算窗口内并发后台预取 64–256 MiB 远端 Full Attention KV 的端到端重叠率。
