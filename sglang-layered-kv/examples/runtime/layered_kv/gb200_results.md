# GB200 分层 KV 实验

**SM100 gather4 自定义算子已在 GB200 编译并验证。** 两版各通过 30 组单卡数值检查，最大相对 RMS 误差从 0.00218 降至 0.000177。四卡 CUDA IPC/PD handoff 的 FULL graph 回放通过 ragged 测试，CUPTI 确认 mixed 模式每路每步 3 层使用新算子、1 层使用本地 FlashInfer，fused_all 模式 4 层都使用新算子。下文 direct 和 owner 的实测使用原生 FlashInfer，旧 staging 使用 bulk TMA。 [四卡运行时验证](runtime_correctness.md)。

四张 NVIDIA GB200 的所有卡对之间均为 NV18。驱动为 580.105.08，PyTorch 为 2.14.1+cu130，FlashInfer 为 0.7.2。模型为 Qwen3-4B BF16，prefill 和 decode 各使用 TP1、DP2，每个 replica 的 KV 容量为 16,384 token，page size 为 1。

Stock 对照使用同一份 SGLang 0.5.23 源树中的原生本地 KV pool 和 NIXL PD 传输。NIXL 的 UCX 记录显示 GPU 到 GPU 的 KV 写入使用 `zero-copy | cuda_ipc/cuda`。Torch profiler 的单层 staging 归因和端到端吞吐来自独立运行。[端到端指标与复测样本](gb200_pd.json)。

固定输入为 512 tokens、延长生成至 8192 tokens 的数据见 [长输出 PD 对照](gb200_long_decode.md)。

## 分层存储与 attention 设计

每层的权威 K/V 由一张 owner GPU 的 HBM 承载。Prefill、decode 的各个 DP replica 通过 CUDA IPC 映射这份存储，并在该层内使用各自的 K/V 区域。旧解码在运算卡上为当前层和下一层各保留一块完整的 K/V staging。Direct 使用同一套 FlashInfer decode 从 owner 映射读取。本卡层仍然由本卡 HBM 提供数据。

Fused 的生产者 warp 按 tile 从 `req_to_token` 解析物理行号。连续槽位走 affine 2D TMA，离散槽位用 SM100 `gather4` 一次指令提交四行。TMA 与 GQA 运算之间使用双缓冲和事务屏障，跨 split 结果沿用在线 softmax 合并。V2 每个 CTA 一次读取相邻两个 KV head 的 512 字节 tile 行，两个消费者 warp 各处理一个 head 的 Q group。V2 根据实际序列长度省去空 split，并把 softmax 权重拆成 BF16 高位和残差，复用同一组 V 做两次 MMA 后在 FP32 累加。 [NVIDIA PTX ISA §5.5.3.4](https://docs.nvidia.com/cuda/archive/12.8.2/parallel-thread-execution/index.html)

FlashAttention-3 已用 TMA、warp specialization 和分块 softmax 加速 GPU attention。DAK 研究用 TMA 从主机内存直读到 GPU shared memory，评测包含 GH200 的 NVLink-C2C 与 RTX PRO 6000 Blackwell 的 PCIe Gen5。DirectKV 研究 C2C 零拷贝 KV，SwiftEP 研究 NVLink 专家路由，Infinite-LLM 的 DistAttention 已评估把 Q 发送到 KV 所在实例做 attention。这个实现补上了四卡 GB200 的 SGLang PD 逐层物理 owner、真实页槽上的双 head TMA、图内动态 split，以及单层和真实服务对照。 [FlashAttention-3](https://arxiv.org/abs/2407.08608) · [DAK §5–6](https://arxiv.org/html/2604.26074v1#S6) · [DirectKV](https://www.usenix.org/conference/osdi26/presentation/luo) · [SwiftEP](https://www.usenix.org/conference/nsdi26/presentation/li-xingyi) · [Infinite-LLM](https://arxiv.org/html/2401.02669v1)

在每条序列的 K 和 V 各读一次且数据都未命中 L2 时，远端层每步要读取的有效 KV 数据为 `2 × sum(L) × Hkv × D × sizeof(dtype)` 字节。旧 staging 还要在运算卡写入和重读这批数据。热 L2 会降低实际链路流量，轮转工作集与重复访问同一份 KV 的延迟需要分别测量。

## 端到端 PD

每个用例测量 32 个流式请求，预热 8 个请求。各方案使用相同种子、token ID、输入长度、生成长度和并发限制。表中为平均 TTFT、平均 TPOT 和两路 decode 的合计输出吞吐。

| 模式 | 输入/输出 token | 并发 | TTFT (ms) | TPOT (ms) | 输出 token/s |
| --- | ---: | ---: | ---: | ---: | ---: |
| Stock 默认图/调度 | 128/64 | 1 | 26.09 | 2.54 | 343.44 |
| Stock 默认图/调度 | 512/96 | 8 | 54.31 | 2.73 | 2387.33 |
| Stock 默认图/调度 | 2048/96 | 8 | 65.57 | 2.86 | 2217.84 |
| Stock matched FULL decode | 128/64 | 1 | 61.13 | 3.44 | 230.31 |
| Stock matched FULL decode | 512/96 | 8 | 1135.13¹ | 3.49 | 518.52¹ |
| Stock matched FULL decode | 2048/96 | 8 | 73.18 | 3.67 | 1760.77 |
| Stock matched-eager | 128/64 | 1 | 69.17 | 36.54 | 26.98 |
| Stock matched-eager | 512/96 | 8 | 101.52 | 38.30 | 200.01 |
| Stock matched-eager | 2048/96 | 8 | 107.06 | 37.29 | 206.20 |
| 分层 direct FULL decode | 128/64 | 1 | 77.94 | 3.65 | 207.66 |
| 分层 direct FULL decode | 512/96 | 8 | 70.10 | 4.26 | 1561.43 |
| 分层 direct FULL decode | 2048/96 | 8 | 84.55 | 5.20 | 1282.47 |
| 分层 direct FULL + 重叠调度 | 128/64 | 1 | 77.76 | 2.66 | 260.27 |
| 分层 direct FULL + 重叠调度 | 512/96 | 8 | 69.99 | 3.13 | 1998.21 |
| 分层 direct FULL + 重叠调度 | 2048/96 | 8 | 84.13 | 4.09 | 1558.02 |
| 分层 direct FULL + 重叠调度 + prefix-only | 128/64 | 1 | 65.90 | 2.59 | 279.37 |
| 分层 direct FULL + 重叠调度 + prefix-only | 512/96 | 8 | 58.31 | 3.14 | 2071.22 |
| 分层 direct FULL + 重叠调度 + prefix-only | 2048/96 | 8 | 61.49 | 4.11 | 1647.17 |
| 分层 fused v1 FULL + 重叠调度 + prefix-only | 128/64 | 1 | 63.07 | 2.56 | 284.75 |
| 分层 fused v1 FULL + 重叠调度 + prefix-only | 512/96 | 8 | 56.17 | 3.08 | 2116.41 |
| 分层 fused v1 FULL + 重叠调度 + prefix-only | 2048/96 | 8 | 58.54 | 4.22 | 1621.78 |
| 分层 fused v2 FULL + 重叠调度 + prefix-only | 128/64 | 1 | 65.73 | 2.54 | 283.39 |
| 分层 fused v2 FULL + 重叠调度 + prefix-only | 512/96 | 8 | 58.87 | 3.07 | 2104.38 |
| 分层 fused v2 FULL + 重叠调度 + prefix-only | 2048/96 | 8 | 61.58 | 4.22 | 1609.11 |
| 分层 owner FULL + 重叠调度 + prefix-only | 128/64 | 1 | 62.90 | 3.22 | 240.16 |
| 分层 owner FULL + 重叠调度 + prefix-only | 128/64 | 2 | 56.38 | 19.61 | 98.98 |
| 分层 owner FULL + 重叠调度 + prefix-only | 512/96 | 8 | 83.85 | 20.25 | 378.55 |
| 分层 owner FULL + 重叠调度 + prefix-only | 2048/96 | 8 | 96.09 | 20.63 | 369.31 |
| 分层 owner_paired FULL + 重叠调度 + prefix-only | 2048/96 | 8 | 64.08 | 4.36 | 1572.82 |
| 分层 direct eager | 128/64 | 1 | 84.41 | 36.13 | 27.10 |
| 分层 direct eager | 512/96 | 8 | 115.21 | 38.15 | 200.05 |
| 分层 direct eager | 2048/96 | 8 | 118.80 | 36.95 | 205.47 |
| 旧分层 staging | 128/64 | 1 | 85.62 | 44.53 | 22.13 |
| 旧分层 staging | 512/96 | 8 | 124.08 | 47.12 | 165.25 |
| 旧分层 staging | 2048/96 | 8 | 195.22 | 162.75 | 48.86 |

¹ 这个用例第一批 8 个请求的 TTFT 均约 4.35 秒，随后 24 个请求为 39–77 ms，且所有请求均完成。独立复测的平均 TTFT 为 67.89 ms、平均 TPOT 为 3.58 ms，输出吞吐为 1817.39 token/s。

生成对照使用八个请求，输入为 128、512、2048 和 2601 token，每个长度两个请求。Stock matched-eager、stock matched FULL、旧分层 staging、使用原 prefill 的各分层 direct 配置、owner FULL 和 owner_paired 的 192 个贪心输出 token 完全相同，最大 token logprob 差为 0。Direct prefix-only 匹配全部 192 个 token，最大 logprob 差为 0.063377。Stock 默认图/调度匹配全部 token，最大 logprob 差为 0.106455，超过预设的 0.08 绝对容差。

Fused v1 与同配置 direct prefix-only 的 192 个贪心 token 全部相同。绝对 logprob 差的中位数为 0.001914，其中 1 个超出 0.08 的验收线，出现在首条 128-token 请求的第 15 个生成位置，差为 0.110038。初版未通过这项 logprob 检查。两路 Qwen FULL trace 各记录 12 次完整 forward，每次均执行 27 个自定义主 attention kernel 和 9 个本地 FlashInfer 主 attention kernel。

Fused v2 保留全部 192 个贪心 token。与同配置 direct prefix-only 或 stock matched-eager 比较，最大 logprob 差均为 0.073928，通过同一条 0.08 验收线。与启用默认图和调度的 stock 比较，192 个 token 也一致，最大 logprob 差为 0.087283，有 1 个超过 0.08。

Stock 默认和分层 direct FULL 的两路 decode 均捕获 FULL CUDA graph，服务日志在测量阶段记录 `cuda graph: True`。Direct 每路有 27/36 层读取远端 owner，decode 工作者的 history staging 分配为 0。Stock 默认 prefill 使用 breakable CUDA graph，分层 direct 保持 prefill eager。运行参数、逐请求延迟、生成对照和日志均保存在 `/tmp/sglang-layered-gb200`。首次 router 健康检查提前通过，导致测量前的功能检查收到 503。Launcher 现在等待 worker 的 `/ready` 和 router 的 `/readiness`，首次失败启动独立保留。

128/64、并发 1 的复测每种模式各运行两轮。每轮先清空 P/D 缓存，再以同一 seed 预热 8 个请求并测量 32 个请求。表中每个范围为两轮结果。

| 模式 | 平均 TPOT (ms) | P99 TPOT (ms) | 平均 TTFT (ms) | 输出 token/s |
| --- | ---: | ---: | ---: | ---: |
| Stock 默认图/调度 | 2.5264–2.5274 | 2.5329–2.5347 | 26.53–26.85 | 343.39–344.14 |
| 分层 direct FULL + 重叠调度 | 2.5893–2.5897 | 2.5939–2.5950 | 76.16–77.24 | 265.82–267.04 |
| 分层 direct FULL + 重叠调度 + prefix-only | 2.5889–2.5912 | 2.5939–2.6757 | 63.82–65.04 | 279.93–281.70 |
| 分层 fused v2 FULL + 重叠调度 + prefix-only | 2.5355–2.5372 | 2.5512–2.5527 | 66.91–67.13 | 281.61–281.94 |

短请求的 direct TPOT 比 stock 默认高约 2.5%，fused v2 高约 0.3%–0.4%。Fused v2 的 TTFT 仍约为 stock 默认的 2.5 倍，输出吞吐约低 18%。在 2048/96、并发 8 时，fused v2 TPOT 为 4.22 ms，stock 默认是 2.86 ms。

Owner FULL 用两路 decode graph 分别在 27 个远端层的 owner 上执行 FlashInfer。每路 decode 分配 1.5 GiB 的 owner-local workspace。只把全局并发从 1 提到 2，128/64 的 TPOT 就从 3.22 ms 升至 19.61 ms。Owner_paired 让 D0 只到 P0、D1 只到 P1 执行 attention，其他层继续由计算卡读 K/V。每路因此只启用 9 个 owner 层和 0.5 GiB workspace。2048/96、并发 8 的 TPOT 为 4.36 ms，同配置的 direct 为 4.11 ms。

跨卡 IPC、页复用和 CUDA graph 回放的独立验证见 [运行时正确性](runtime_correctness.md)。

## 8K 上下文扩展

这组使用 9216 的上下文上限、每个 P/D replica 32,768 个 KV token 和 2048 token 的 prefill chunk。每轮向 router 发送 32 个 8192 输入、96 输出 token 的请求，限定并发 4。

| 模式 | TTFT (ms) | TPOT (ms) | 输出 token/s |
| --- | ---: | ---: | ---: |
| Stock 默认图/调度 | 142.79 | 2.91 | 892.85 |
| 分层 direct FULL + 重叠调度 + prefix-only | 369.80 | 4.22 | 483.22 |
| 分层 direct FULL + 重叠调度 + prefix-only，128 TMA CTA | 206.24 | 5.06 | 548.90 |
| 分层 fused v2 FULL + 重叠调度 + prefix-only | 370.16 | 4.27 | 479.87 |
| 分层 owner FULL + 重叠调度 + prefix-only | 418.26 | 22.16 | 151.02 |

把 prefill 的 bulk TMA 从 8 提到 128 个 CTA 后，direct 的 TTFT 下降约 44%，输出吞吐增加约 14%，TPOT 增加约 20%。另外以 8191 和 8192 token 各测试两个输入。Direct、调优后的 direct 和 owner 均匹配 stock 默认的 96 个贪心 token，最大 logprob 差分别为 0.045123、0.057774 和 0.079105。

Fused v2 的并发生成检查保留一条失败。第三个请求的首 token 为 271，两个参考均为 198。首 token 由 prefill 产生。其余三条的 72 个生成 token 全部匹配，最大 logprob 差为 0.089180，超过 0.08。表中的吞吐用例另行完成了全部 32 个请求。

用原始四个 prompt IDs 固定 P0/D0 做串行诊断时，两模式的 prefill 首 token 和对应 logprob 全部相同，完整输出匹配 96/96，续写匹配 92/92。此前发生分歧的第三条在两次串行 prefill 中，候选 271 和 198 的 top-2 logprob 都恰为 −4.307977676，两次均选择 198。串行记录证明了该输入在这一条件下的平局。续写的 logprob 仍有 2/92 超出 0.08，最大差仍为 0.089180。并发与串行的诊断记录都保存在 [端到端数据](gb200_pd.json)。

## 旧解码路径的 GPU trace

512 输入 token、64 输出 token、并发 8。分别采集两路 decode 的 12 个 forward。每个 replica 的两套 staging layer 约占 128 MiB。

| Decode replica | `tma_gather_kernel` 次数 | 累计 GPU 时间 (ms) | 占全部 kernel 累计 GPU 时长 |
| --- | ---: | ---: | ---: |
| DP0 | 864 | 447.19 | 91.3% |
| DP1 | 864 | 443.94 | 91.2% |

12 个 forward 各有 36 层，每层分别 gather K 和 V。GPU trace 和分析输出保存在 `/tmp/sglang-layered-gb200/staged-profile`。

## FULL decode 的剩余开销

128/64、并发 1 时，分层 direct FULL 与 stock matched FULL 的 TPOT 相差约 0.21 ms。Stock matched FULL 与 stock 默认相差约 0.90 ms，两者使用同一个本地 KV 路径，区别在调度和 prefill 图设置。

分层 direct FULL 开启 decode 重叠调度后，prefill 配置保持相同，128/64 的 TPOT 从 3.65 ms 降至 2.66 ms。更长的请求仍受远端读取影响。

匹配 512/64、并发 8 的 DP1 trace 中同一 graph shape，统计各次 replay 的中位数。两条路径各有 436 个 GPU kernel 节点。Graph span 从首个 kernel 开始到最后一个完成。原始 trace 在 `/tmp/sglang-layered-gb200/stock-graph-nixl-profile` 和 `/tmp/sglang-layered-gb200/direct-graph-profile`。

| 模式 | GPU span (ms) | FlashInfer attention 与 merge (µs) | KV store (µs) | `cudaGraphLaunch` API (µs) |
| --- | ---: | ---: | ---: | ---: |
| Stock matched FULL | 2.395 | 433.4 | 67.8 | 307.1 |
| 分层 direct FULL | 2.613 | 537.7 | 67.7 | 297.6 |
| 分层 fused v1 FULL + 重叠调度 | 2.585 | 458.8 | 58.8 | 304.1 |

Fused v1 的 458.8 µs 包含 27 个自定义主 kernel 的 246.1 µs、27 个 merge 的 101.2 µs 和 9 个本地 FlashInfer attention/merge 的 111.3 µs。三个 graph 样本组具有相同节点数，fused trace 使用不同的调度和 prefill 配置。已验证的 trace 计数描述各层调用的算子，真实服务中连续和离散 tile 的比例未测量。

Fused v2 同样在两路各记录 12 次完整 forward，每次 27 个新核和 9 个本地 FlashInfer 主核。DP1 的同 436 节点图有 9 个样本，GPU span 为 2.563 ms，attention 和 merge 共 437.2 µs。其中自定义主核 253.5 µs，merge 74.0 µs，本地 FlashInfer attention 和 merge 共 109.7 µs。

同为 512/64、并发 8 的 owner trace 中，两路各有 4 次包含 436 个 kernel 的 graph。下表比较相同 workload、节点数相同的 graph，direct trace 保持非重叠调度，owner trace 使用重叠调度和 prefix-only。空隙统计每路 graph 自首个 kernel 至最后一个 kernel 的 GPU 时间轴，仅计算该 graph 没有 GPU kernel 节点活动的区间。

| 模式 | 样本 | GPU span (ms) | 该图空隙 (ms) | 进入另一路 decode GPU 的累计空隙 (ms) |
| --- | ---: | ---: | ---: | ---: |
| 分层 direct FULL DP1 | 8 | 2.613 | 0.024 | 0.000 |
| 分层 owner FULL DP0 | 4 | 19.432 | 16.494 | 13.142 |
| 分层 owner FULL DP1 | 4 | 19.492 | 16.277 | 12.750 |

Owner 的每张图有 9 次进入另一路 decode GPU，CPU `cudaGraphLaunch` 调用中位数约 0.48 ms。两条 trace 的另一路 graph 在目标设备运行的时间约覆盖 10–12% 的长空隙。这个统计描述每路 graph 的活动时间轴，不能将每段空隙归于同一种驱动或事件机制。原始 owner trace 在 `/tmp/sglang-layered-gb200/owner-diagnostic-profile`。

## 单层 Decode 微基准

Qwen3-4B 的 GQA 形状为 32 个 Q heads、8 个 KV heads 和 head dimension 128。每种模式通过 FP32 attention 对照，使用 0.01 绝对与 0.02 相对容差，所有用例中的最大绝对误差为 0.014257。表中为九次 CUDA graph replay 样本的中位数，每格分别为热 KV 与 256 MiB 工作集轮转的每层耗时，单位为 µs。原始样本见 [gb200_attention.json](gb200_attention.json)。

| Batch × seq len | 本卡 FlashInfer | 直接远端 FlashInfer | 旧 staging 8 CTA | 旧 staging 128 CTA |
| --- | ---: | ---: | ---: | ---: |
| 1 × 128 | 4.63 / 5.31 | 6.68 / 6.83 | 78.18 / 85.00 | |
| 4 × 512 | 7.86 / 9.26 | 19.44 / 19.80 | 1145.62 / 1249.55 | |
| 8 × 2048 | 14.25 / 21.08 | 96.37 / 97.48 | 9126.45 / 10051.30 | 629.48 / 691.42 |

长序列用例每层读取约 67.1 MB 有效 KV。直接远端 FlashInfer 的轮转时间对应约 688 GB/s 的有效带宽。把 staging 从 8 提到 128 个 CTA 将该用例缩短约 14.5 倍，说明默认 CTA 数是旧路径的主要瓶颈之一。

在 owner 上运行 FlashInfer 的对照保留同一份物理 KV。在显式拷贝模式中，计算卡把 Q 发给 owner，owner 读取本地 KV，再返回 O。Peer 模式用 owner 本地 scratch 指定 kernel 的运行设备，kernel 直接读取计算卡的 Q 和页表，再直接把 O 写回计算卡。两者都计入跨卡的 stream 依赖。表中仍为同轮测得的热/轮转中位数，单位为 µs。

| Batch × seq len | 本卡 FlashInfer | 直接远端 KV | Owner + Q/O 拷贝 | Owner + peer Q/O |
| --- | ---: | ---: | ---: | ---: |
| 1 × 128 | 4.63 / 5.31 | 6.67 / 6.83 | 25.43 / 25.14 | 15.70 / 21.26 |
| 4 × 512 | 7.84 / 9.23 | 19.44 / 19.79 | 26.43 / 27.44 | 24.28 / 24.62 |
| 4 × 2048 | 11.67 / 15.16 | 53.69 / 54.11 | 32.56 / 41.62 | 31.29 / 32.54 |
| 8 × 2048 | 14.18 / 21.13 | 96.27 / 97.46 | 39.57 / 42.60 | 41.48 / 46.23 |

这些测量复用已规划的页表，owner GPU 只执行该 attention 实验。对 8 × 2048，显式拷贝传输两组各 64 KiB 的 Q 和 O，一次独立测量的热/轮转时间为 55.23 / 67.95 µs。两轮数据都保存在样本文件中。

另外测了 copy engine 双槽预取的上界。在已知活跃槽位物理跨度时，可把复制与计算重叠。固定整池复制在碎片化用例中仍有较大代价。这个对照使用合成权重和 Qwen 尺寸的算子。 [CE 两槽预取对照](ce_overlap.md)。

### 自定义 SM100 核的同批对照

GPU 2 执行 attention，远端方案使用 GPU 0 中另一个进程分配并导出的 K/V。下表为相同 Q、页表和轮转工作集的热/轮转耗时。初版 fused 的跨卡 FP32 对照最大绝对误差为 0.007739。

| Batch × seq len | 页表 | 本卡 FlashInfer | 直接远端 FlashInfer | Fused 本卡 K/V | Fused 远端 K/V |
| --- | --- | ---: | ---: | ---: | ---: |
| 1 × 128 | 连续 | 4.63 / 5.31 | 6.67 / 6.82 | 6.32 / 6.76 | 8.32 / 8.50 |
| 4 × 512 | 连续 | 7.87 / 9.27 | 19.45 / 19.80 | 7.76 / 8.89 | 18.34 / 18.71 |
| 8 × 2048 | 连续 | 14.25 / 20.90 | 96.35 / 97.34 | 27.86 / 30.12 | 96.32 / 97.16 |
| 4 × 512 | 打散 | 7.73 / 9.32 | 19.63 / 19.91 | 8.04 / 8.71 | 18.61 / 18.91 |
| 8 × 2048 | 打散 | 14.32 / 20.99 | 96.30 / 98.08 | 28.08 / 30.00 | 96.06 / 97.86 |

初版消融维持相同 GPU 和 Q 形状，表中为轮转中位数（µs）。

| 读取方式 | 页表 | 4 × 512 | 8 × 2048 |
| --- | --- | ---: | ---: |
| 自适应 TMA，双缓冲 | 连续 | 18.71 | 97.16 |
| 强制 gather4，双缓冲 | 连续 | 18.82 | 96.28 |
| 自适应 TMA，双缓冲 | 打散 | 18.91 | 97.86 |
| 逐行 bulk TMA，双缓冲 | 打散 | 18.90 | 106.46 |
| 自适应 TMA，单缓冲 | 打散 | 21.35 | 99.64 |

打散的 8 × 2048 用例中，gather4 相对逐行 bulk TMA 缩短约 8%。双缓冲在打散的两个用例各缩短约 11% 和 2%。连续页的两个点未呈现一致的 affine 收益。

固定实际长度为 128 时，把 v1 的 split 规划上限从 128 调到 4096，B1 轮转 fused 远端耗时从 8.50 增至 10.19 µs，同一页表的 FlashInfer 远端对照为 6.82 µs。

### V2 吞吐与精度调参

| Batch × seq len | 页表 | 本卡 FlashInfer | 直接远端 FlashInfer | Fused 本卡 K/V | Fused 远端 K/V |
| --- | --- | ---: | ---: | ---: | ---: |
| 1 × 128 | 连续 | 4.62 / 5.31 | 6.68 / 6.82 | 6.47 / 6.91 | 8.57 / 8.67 |
| 4 × 512 | 连续 | 7.85 / 9.28 | 19.45 / 19.79 | 7.73 / 8.78 | 18.56 / 18.66 |
| 4 × 2048 | 连续 | 11.69 / 15.22 | 53.66 / 54.06 | 15.12 / 16.76 | 52.18 / 52.48 |
| 8 × 2048 | 连续 | 14.24 / 20.94 | 96.34 / 97.21 | 27.31 / 29.42 | 95.41 / 97.26 |
| 4 × 512 | 打散 | 7.73 / 9.32 | 19.62 / 19.93 | 8.02 / 8.97 | 18.77 / 19.07 |
| 4 × 2048 | 打散 | 11.70 / 15.48 | 53.73 / 54.45 | 15.19 / 16.66 | 52.23 / 52.56 |
| 8 × 2048 | 打散 | 14.33 / 21.14 | 96.26 / 98.42 | 27.14 / 29.59 | 96.09 / 96.86 |

打散 B4 × 2048、256 MiB 轮转时，单/双 KV head CTA 的普通 BF16 PV 分别为 54.08 / 52.54 µs。双 head 加精度补偿为 52.68 µs，FP32 RMS 误差从 7.46 × 10⁻⁵ 降到 5.98 × 10⁻⁵。逐行 bulk 为 52.29 µs，单缓冲为 55.44 µs。B1 × 128 用同一 4096 split 上限时，v2 默认轮转为 8.53 µs，v1 为 10.19 µs。CUBIN 反汇编含 `UTMALDG.2D.GATHER4`、`UTMALDG.2D` 和 BF16 `HMMA`，CUPTI 记录了真实服务的 kernel 时间线。NCU 性能计数器因驱动报 `ERR_NVGPUCTRPERM` 未采到，真实服务的连续/离散路径比例未做动态计数。

## 复现

在项目根目录启动服务。Stock 对照使用 `--mode stock-eager`。替换为 `--mode stock` 可使用默认图和调度设置，`--mode stock-graph` 则在匹配的调度设置下开启 FULL decode。

```bash
source layered_kv_env.txt
UCX_TLS=tcp,sm,cuda_copy,cuda_ipc UCX_PROTO_INFO=y \
  python examples/runtime/layered_kv/launch.py --mode stock-eager \
  --stock-transfer-backend nixl
```

分层方案使用 `--mode layered --config /tmp/layered-kv.json`。从 `examples/runtime/layered_kv/gb200.json` 复制配置，并设置新的 `socket_path`。默认示例选择 direct FULL、decode 重叠调度和 prefix-only。重现旧 staging 时，将 `decode_attention` 设为 `staged`，并将 `decode_cuda_graph`、`decode_overlap_schedule`、`prefill_prefix_only` 都设为 `false`。Direct eager 同样关闭这三个开关。测量其他 decode 实现时将 `decode_attention` 设为 `owner`、`owner_paired` 或 `fused`。保留 FULL、重叠调度和 prefix-only 可以匹配优化后的 direct 配置。

自定义 fused 的现成配置在 `gb200_fused.json`。

```bash
source layered_kv_env.txt
python examples/runtime/layered_kv/launch.py --mode layered \
  --config examples/runtime/layered_kv/gb200_fused.json
```

在第二个终端运行请求。每次使用新的输出目录。在对照运行中传入 `--reference` 指向基准目录的 `generation.json`。采集 trace 时另用新目录，添加 `--profile-decode-url http://127.0.0.1:30002`。

```bash
source layered_kv_env.txt
python examples/runtime/layered_kv/bench_pd.py \
  --label stock-eager --output-dir /tmp/stock-eager
```

同配置 direct 的生成结果可直接用于 fused 的校验。先使用 `gb200.json` 启动 direct，并运行同一个 benchmark，把 `--output-dir` 设为 `/tmp/direct-reference`。结束 direct 服务后启动 fused。

```bash
source layered_kv_env.txt
python examples/runtime/layered_kv/bench_pd.py \
  --label fused-v2 --output-dir /tmp/sglang-fused-v2-results \
  --reference /tmp/direct-reference/generation.json
```

重现 8K 扩展时，把共享配置的 `prefill_tokens` 和 `decode_tokens` 都设为 32768，在 launcher 上添加 `--context-length 9216`。基准参数使用 `--shape 8192 96 4 --generation-length 8191 --generation-length 8192`。128 CTA 对照在启动前设置 `SGLANG_LAYERED_KV_TMA_BLOCKS=128`。

串行诊断使用这组 direct 8K 基准生成的 `generation.json`。分别启动 direct 和 fused 8K 服务，启动时设 `SGLANG_ENABLE_HEALTH_ENDPOINT_GENERATION=0` 和 `SGLANG_DIAG_BYPASS_HEALTH_GENERATE=1`。对两模式执行同一命令，分别传入对应的 `--label` 和独立的 `--output`。脚本固定启动器默认的 P/D 端口和 DP0。

```bash
python examples/runtime/layered_kv/bench_serial_pd.py \
  --fixture /tmp/direct-long/generation.json \
  --label direct --output /tmp/direct-long-serial.json
```

从 GPU 0 启动独立进程分配 KV，GPU 2 导入 CUDA IPC handle。微基准预先生成同一份页表，使用 CUDA events 测量 CUDA graph replay。热数据反复使用同一片 KV，轮转覆盖至少 256 MiB 的有效 K/V 地址。每个方案与 PyTorch FP32 attention 比较。

```bash
source layered_kv_env.txt
python examples/runtime/layered_kv/bench_attention.py \
  --modes stock staged direct --output /tmp/layered-kv-attention.json
```

在 owner 上计算的配对对照使用 `--modes stock direct owner owner-peer --shape 1 128 --shape 4 512 --shape 4 2048 --shape 8 2048`。复现长序列的旧 staging CTA 对照时，传入 `--modes staged --shape 8 2048 --tma-blocks 128`。

自定义 CUDA 算子可用 `--modes stock direct staged fused fused-local` 验证 FP32 对照，再添加 `--shuffle` 验证离散槽位。`--transfer gather4_only`、`--transfer bulk` 和 `--stages 1` 可分别对比连续槽位优化、指令选择和双缓冲。用 `--max-seq-len-hint 4096` 可复现短序列在 FULL graph 的静态 split 规划。通过单层校验后，用 `decode_attention=fused` 启动相同 PD 负载，保留生成、逐请求延迟和 decode kernel trace。
