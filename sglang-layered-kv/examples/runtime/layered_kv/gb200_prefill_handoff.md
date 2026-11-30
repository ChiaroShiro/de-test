# GB200 的单份 KV 交接与分块 prefill

Qwen3-4B BF16 的 36 层均衡放置在四张 GB200 上，每层只在一张物理卡上拥有一块权威 KV 分配。D0、D1 各自在 K 平面、V 平面内取得一段连续空间。P 在收到 D 的预留页号后直接把每个 token 写进最终位置。页号在进程间传递，KV 数据在交接时原地保留。解码新 token 也追加到相应 owner。该配置保留两个 P 和两个 D，各自 TP1。 [研究配置](gb200_direct_handoff.json) · [页租约与同步实现](../../../python/sglang/srt/mem_cache/layered_kv/handoff.py)

以页长 1、每个 D 的 token 容量为 65,536 计算，单层单份分配包含两个 replica、K/V 两个平面和保留行。每张卡的九层合计 **4.50007 GiB**。该数值与四张卡的 broker 记录相符，P 侧整层历史 staging 为零。兼容的复制路径额外保留两份 P replica 区段，同条件下每卡权威分配约 9 GiB。 [实测与中止回归](gb200_handoff_validation.json) · [布局与地址核验](runtime_correctness.md)

旧复制路径与 stock 的 OTLP 对照定位了优化目标。128-token、C1 的暖 P-forward 中位数分别为 54.15 ms 和 14.38 ms，8192-token、C1 分别为 350.64 ms 和 122.52 ms。P 完成到 D 收到完整数据的间隔，在 8192-token、C1 下分别为 3.58 ms 和 3.27 ms。这组时间线把重点指向 prefill 的计算和跨 chunk 历史读取，而非单独优化最后的传输通知。 [OTLP 时间线](gb200_phase_profile.md)

修复后的直接交接已通过乱序物理页、跨两个 D replica、半页、取消后原槽复用与 FP32 attention 对照。整服务另以 P128、512、2049、8192 共八条 prompt 各生成 24 个 token。相同 chunk budget 下与 stock 比较，2K 和 8K 均匹配 192/192 个 token，最大绝对 logprob 差分别为 0.109069 和 0.088244，均超过预设的 0.08。传输正确性和该模型组合的 logprob 门槛分别报告。 [物理页与中止证据](gb200_handoff_validation.json) · [数值对照方法](bench_pd.py)

## 一次 prefill 完成时的首 token 时间

五个真实服务使用同一组 prompt、同一客户端、每个请求固定输出 32 个 token，P/D 均为 TP1、PP1，每个角色有两个独立 DP 副本。两种 stock 走 NIXL 和本地 KV，其余走单份最终页交接。全部使用 8192-token chunk、9216 的上下文上限、P 的 BREAKABLE 图和 D 的 FULL 图，P 图最大捕获 8192 个 token。Stock FI 的 P/D 都是 FlashInfer。Stock TRT 的 P 是 FlashInfer，D 是原生 `trtllm_mha`。Resident 在 page16 上对远端层使用 owner 进程内的 TRT attention，本地层使用 FlashInfer。全 TRT 版本也将本地层交给 TRT，最终版本再融合 Qwen 的 Q/K 归一化、RoPE 和 QKV 写入。 [真实配置、启动参数和逐请求数据](gb200_handoff_ttft.json) · [Resident 实现与正确性](resident_decode.md)

每档先预热全部四种 P/D 连接，再清两角色的 prefix cache，用不同种子的请求预热图和计算。计时不启用 OTLP 或 profiler。并发 1 有六波、并发 4 有三波，每波分别等待一个或者四个请求全部完成，全部 SSE 事件恰好携带一个 token。下表的 P50/P90 对单请求 TTFT 求分位数，最后一列是各波内请求的平均 TTFT，单位均为 ms。8192 输入恰好用一次 prefill，最终综合配置的连续区间 prefix 优化在此形状不会启动，后三个 chunk 的优化效果另见下节。

| 模式 | 输入 token | 并发 | TTFT P50 | TTFT P90 | 各波平均 TTFT |
| --- | ---: | ---: | ---: | ---: | --- |
| Stock FI，页 1 | 128 | 1 | 70.28 | 72.96 | 71.3 / 72.5 / 65.1 / 73.4 / 67.9 / 69.2 |
| Stock TRT，页 16 | 128 | 1 | 69.77 | 73.15 | 73.8 / 72.5 / 65.1 / 67.9 / 70.5 / 69.1 |
| Resident，页 16 | 128 | 1 | 67.31 | 71.89 | 71.4 / 72.3 / 61.4 / 68.8 / 65.8 / 65.5 |
| Resident 全 TRT，页 16 | 128 | 1 | 71.29 | 72.50 | 71.7 / 71.6 / 62.2 / 68.7 / 73.3 / 71.0 |
| Resident 全 TRT + Qwen QKV，页 16 | 128 | 1 | 66.01 | 68.31 | 69.2 / 65.3 / 67.5 / 66.4 / 62.7 / 65.6 |
| Stock FI，页 1 | 128 | 4 | 76.20 | 77.75 | 76.1 / 77.4 / 75.4 |
| Stock TRT，页 16 | 128 | 4 | 71.98 | 76.47 | 72.1 / 69.1 / 71.3 |
| Resident，页 16 | 128 | 4 | 71.17 | 79.59 | 72.1 / 68.6 / 71.1 |
| Resident 全 TRT，页 16 | 128 | 4 | 71.77 | 79.39 | 72.4 / 70.1 / 69.0 |
| Resident 全 TRT + Qwen QKV，页 16 | 128 | 4 | 69.80 | 79.20 | 70.4 / 69.8 / 70.1 |
| Stock FI，页 1 | 8192 | 1 | 128.52 | 130.34 | 128.4 / 130.5 / 130.2 / 126.2 / 127.2 / 128.6 |
| Stock TRT，页 16 | 8192 | 1 | 125.50 | 126.26 | 125.1 / 125.5 / 124.8 / 125.5 / 126.5 / 126.1 |
| Resident，页 16 | 8192 | 1 | 124.48 | 125.33 | 125.6 / 125.1 / 123.5 / 124.1 / 122.7 / 124.9 |
| Resident 全 TRT，页 16 | 8192 | 1 | 122.89 | 125.97 | 126.9 / 119.7 / 122.2 / 123.3 / 125.0 / 122.5 |
| Resident 全 TRT + Qwen QKV，页 16 | 8192 | 1 | 123.49 | 125.86 | 122.7 / 123.7 / 125.0 / 121.0 / 123.3 / 126.7 |
| Stock FI，页 1 | 8192 | 4 | 168.11 | 198.91 | 174.9 / 173.6 / 170.4 |
| Stock TRT，页 16 | 8192 | 4 | 157.79 | 203.49 | 168.8 / 177.4 / 178.1 |
| Resident，页 16 | 8192 | 4 | 143.34 | 203.16 | 144.4 / 141.1 / 142.0 |
| Resident 全 TRT，页 16 | 8192 | 4 | 144.26 | 202.41 | 144.0 / 144.0 / 141.5 |
| Resident 全 TRT + Qwen QKV，页 16 | 8192 | 4 | 138.62 | 202.24 | 141.5 / 140.1 / 139.3 |

8192 输入、并发 4 时，最终 Qwen 路径的 TTFT P50 为 138.62 ms，低于页 1 stock 的 168.11 ms 和页 16 stock 的 157.79 ms。P90 为 202.24 ms，两种 stock 分别为 198.91 和 203.49 ms。128 输入、并发 4 时，最终路径的 P50 较低，P90 高于两种 stock。每个配置只启动一次服务，表里的波次来自同一次启动。 [最终单份配置](gb200_resident_qwen3_4b.json) · [逐波数据](gb200_handoff_ttft.json)

## 分块时如何读回 prefix

对于 8192-token 输入，2048 的预算产生四个 chunk。后三个 chunk 的 query 分别要看 2048、4096 和 6144 个既有 token。当前 chunk 的 K/V 在 P 上刚生成，可直接计算因果 attention 并写回最终页。对独立的历史 prefix 计算非因果 attention 后，用两个部分各自的 log-sum-exp 合并结果。只有在调度和显存允许时，8192 的预算才可让整个输入用一次 fresh prefill 完成。更长请求仍需要处理已有 prefix。 [SGLang 的两部分 attention](../../../python/sglang/srt/layers/attention/flashinfer_backend.py)

`prefill_prefix_attention="cutlass_runs"` 从 D 已经预留的物理页号中找出连续区间，在 bootstrap 时每请求最多保存前四个区间的起始地址和长度。P 在每个 chunk 的 metadata 规划时裁出覆盖历史 prefix 的区间，供所有层复用。当前实现针对单 request 的 prefill batch，要求 query 和 prefix 均至少为 2048 个 token。满足条件时，物理远端层用 SM100 CUTLASS ragged attention 读取 IPC 映射的连续视图，多段结果用 FlashInfer 的 O/LSE 合并。本卡层保留原 paged kernel，便于隔离远端路径的收益。跨出已记录区间、批形不匹配或层的缩放不受支持时，继续用原来的 paged attention。两种路径均保留原始 BF16 K/V，区间规划不复制历史。 [物理区间与回退](../../../python/sglang/srt/mem_cache/layered_kv/handoff.py) · [CUTLASS 调用](../../../python/sglang/srt/mem_cache/layered_kv/prefix_runs.py)

独立算子实验使用真实跨进程 CUDA IPC。GPU 0 持有同一层的物理 K/V，GPU 2 执行 2048 个 query 对 6144 个历史 token 的非因果 attention，形状为 32 个 Q 头、8 个 KV 头和 128 维。轮转覆盖八套不同的 24 MiB 有效 KV，固定 query，CUDA event 计时，七个样本取中位数。表中不计当前 chunk 自身的 ragged attention、QKV 投影、MLP 和 P/D 控制面。 [全部样本与 CUPTI 核名](gb200_prefill_runs.json) · [基准脚本](bench_prefill_runs.py)

| 物理区间 | 路径 | 热数据 (µs) | 轮转 (µs) | 输出相对 FP32 的相对 RMS | log₂ LSE 最大绝对差 |
| ---: | --- | ---: | ---: | ---: | ---: |
| 1 × 6144 | Paged FA2 | 2197.03 | 2261.74 | 0.002279 | 0.000207 |
| 1 × 6144 | CUTLASS | 1086.01 | 1106.53 | 0.002281 | 0.0000038 |
| 4 × 1536 | Paged FA2 | 2207.20 | 2266.50 | 0.002280 | 0.000207 |
| 4 × 1536 | CUTLASS + merge | 1146.75 | 1171.94 | 0.003350 | 0.0000029 |

CUPTI 在 GPU 2 上记录到单段模式的一次 CUTLASS 主核，四段模式的四次 CUTLASS 主核和三次 merge。两种布局的轮转样本比分页 FA2 分别快 **2.04 倍**和 **1.93 倍**。四段增加了合并成本和输出舍入差。实际服务能用这一路径的次数取决于分配器交出的物理页、每批请求数和是否产生续块。 [原始测量](gb200_prefill_runs.json)

可选的本卡补充对照曾在进程切换 CUDA 设备后遇到流捕获和 CUTLASS 启动错误。脚本已支持让 exporter 在其原始分配上单独运行本卡对照，之后发生的 CUDA 故障使这次重验未运行。上表只采用在此前已完整执行并保存的 GPU 2 跨卡 A/B。 [测试脚本](bench_prefill_runs.py)

### 真实服务中的 2048-token 分块

两个服务都启用最终页直写、BREAKABLE prefill、mixed fused FULL decode 和 decode 调度重叠，只改变 prefix attention。每个请求输入 8192、输出 32 个 token，强制使用 2048-token chunk。计时前先用独立 prompt 建立全部四种 P/D rank 连接，按用例清空两角色的 prefix cache，再用不同种子的 prompt 预热。并发 1 运行六波，并发 4 运行三波，各波等待全部请求结束后才开始下一波。计时服务没有启用 OTLP，逐请求 ITL 和生成分别保存。 [实测与波次](gb200_prefill_runs.json) · [计时脚本](bench_long_decode.py)

| 并发 | prefix 路径 | 平均 TTFT (ms) | P50 TTFT (ms) | P90 TTFT (ms) | 平均 TPOT (ms) |
| ---: | --- | ---: | ---: | ---: | ---: |
| 1 | Stock，本地 KV | 175.09 | 173.50 | 181.10 | 1.35 |
| 1 | Paged FA2 | 270.68 | 271.28 | 272.47 | 2.40 |
| 1 | 连续区间 CUTLASS | 203.86 | 204.22 | 207.89 | 2.47 |
| 4 | Stock，本地 KV | 221.19 | 221.70 | 285.15 | 1.82 |
| 4 | Paged FA2 | 416.06 | 410.10 | 617.30 | 3.45 |
| 4 | 连续区间 CUTLASS | 286.91 | 279.59 | 429.71 | 3.40 |

在此固定输入长度和分块方式下，区间方案相对同池 paged 的平均 TTFT 分别减少 24.7% 和 31.0%。与同样 2048-token chunk、同样冷 prompt cache 和连接预热的 stock 相比，仍分别慢 16.4% 和 29.7%。并发 4 的三个波次平均 TTFT 从 455.0、407.2、385.9 ms 变为 281.0、264.9、314.8 ms。stock 为 224.0、219.8、219.8 ms。每个方案只启动一次服务。单独采集的 CUPTI trace 中，每个 P 对该请求都执行 144 个当前 chunk 的因果 CUTLASS 主核。原方案另外执行 108 个 paged prefix 主核，区间方案将其中 81 个远端层换成非因果 CUTLASS，余下 27 个本地层使用 paged。在 GPU 0 上，历史 prefix 主核的总时长为 194.10 ms 和 74.32 ms，其中第四个 chunk 为 104.22 ms 和 36.56 ms。 [逐 P 的实际核数和时长](gb200_prefill_runs.json)

固定 P0/D0 的串行数值对照中，八条 prompt 共 192/192 个输出 ID 相同，最大 logprob 绝对差为 0.056951，通过 0.08 门槛。两条 8192-token 输入的最大差为 0.054717 和 0.056951，其余六条输入的逐 token logprob 完全相同。自然路由的计时请求另行统计，完整 32-token 序列在并发 1 下有 5/6 条相同，并发 4 下有 9/12 条相同。两种对照的请求和批调度不同。 [逐请求结果](gb200_prefill_runs.json)

## 复现

在仓库根目录启动均衡的单份 KV 服务，以下命令将 prefill 和 P 图的 token 预算都设为 8192。对 2048-token 分块对照，将两个预算一同改为 2048。研究配置显式选择 `"prefill_prefix_attention": "cutlass_runs"`，未命中的 prefix 使用原 paged kernel。复现纯 paged 对照时，复制配置并将此字段改为 `"paged"`，同时设置唯一 `socket_path`。

```bash
source layered_kv_env.txt
python examples/runtime/layered_kv/launch.py \
  --config examples/runtime/layered_kv/gb200_direct_handoff.json \
  --context-length 9216 --chunked-prefill-size 8192 --prefill-graph-max-tokens 8192
```

独立算子测试使用单独的 GPU 时段。

```bash
python examples/runtime/layered_kv/bench_prefill_runs.py \
  --queries 2048 --prefix 6144 --runs 1 4 --slices 8 --samples 7 \
  --trace-dir /tmp/sglang-prefix-traces --output /tmp/sglang-prefix-runs.json
```
