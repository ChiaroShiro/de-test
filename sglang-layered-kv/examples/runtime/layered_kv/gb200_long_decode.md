# GB200 长输出 PD 对照

用四张 NV18 互联的 GB200 运行同一个 Qwen3-4B BF16 模型。Prefill 与 decode 各有两个 TP1 replica，输入固定为 512 个相同种子的 token ID。Stock 使用默认的图和调度以及 NIXL 的 CUDA IPC 数据路径。Direct 和 fused v2 使用 FULL decode CUDA graph、decode 重叠调度与 prefix-only prefill。常规分层放置每卡持有 9 层，每个 decode worker 的 36 层中有 27 层的 K/V 在远端。Fused v2 在这 27 层使用新算子，9 层本地 K/V 沿用 FlashInfer。

主矩阵使用 context 4096，每个 replica 的 P/D KV 配额为 32768 token。输出为 96、512、1024、2048，分别测并发 1 的 4 个请求和并发 8 的 3 波共 24 个请求。扩展用例用 context 9216、每 replica 配额 65536、并发 8 的 2 波共 16 个请求，全部生成 8192 个 token。所有用例的 prefill chunk size 为 2048、page size 为 1。每形状先清 P/D cache，用另一组 prompt 预热一整波各 256 个输出 token，测量波之间等待本波全部请求完成。贪心采样设为 temperature 0、ignore EOS，并核对服务返回的输出 token 总数与输入 ID 数。

## 指标口径

从实际 SSE 事件的 `meta_info.completion_tokens` 取累计位置，空文本照样计入。TTFT 从发请求到首个有 token 的事件。请求 TPOT 是首事件至末 token 事件的时间除以后续 token 数。若一个事件包含多个新 token，将相邻事件的时间差均摊给这些 token。位置窗口的 ITL P50/P90 对该窗中的所有请求的 token 间隔取分位数。每波吞吐用该波总输出 token 除以首请求发出到本波最后 token 的墙钟时间。

服务器的 `stream_interval=1`，使用默认累计流式输出。一条 SSE 记录只带一个新 token 时，多个这样的事件仍可能在客户端短时间连续到达。Stock C1 的约 17 个起始间隔低于 0.1 ms，后续单步约 2.5 ms。96-token 请求平均 TPOT 因此容易受首段流式堆积影响。比较稳定解码更适合看同一个长输出试验中的后半窗口。这里的 ITL 包含服务器与路由器的流式交付，GPU kernel 时间见此前单独的 CUPTI 分析。[原 PD 与内核报告](gb200_results.md)

## 输出长度扫测

表中 TPOT 是每请求值的中位数，吞吐是各波实测输出吞吐的中位数。对照分别为 stock / direct / fused v2。

| 并发 | 输出 token | 请求 TPOT P50 (ms) | 每波输出 token/s |
| ---: | ---: | ---: | ---: |
| 1 | 96 | 2.06 / 2.19 / 2.10 | 356 / 310 / 315 |
| 1 | 512 | 2.45 / 2.57 / 2.52 | 386 / 361 / 368 |
| 1 | 1024 | 2.50 / 2.66 / 2.61 | 389 / 363 / 369 |
| 1 | 2048 | 2.54 / 2.76 / 2.72 | 389 / 355 / 361 |
| 8 | 96 | 2.29 / 2.66 / 2.58 | 2489 / 2014 / 2061 |
| 8 | 512 | 2.68 / 3.18 / 3.18 | 2805 / 2324 / 2335 |
| 8 | 1024 | 2.77 / 3.51 / 3.36 | 2804 / 2204 / 2300 |
| 8 | 2048 | 2.85 / 3.87 / 3.74 | 2767 / 2032 / 2105 |

固定在并发 8 和输出 2048 的同一试验内观察进度。各格为 ITL P50 / P90，单位 ms。两路 decode 日志的绝大多数样本均为本地 batch 4，包含预热的 318 条 B4 样本在三个模式中相同。

| 生成位置 | Stock | Direct | Fused v2 |
| --- | ---: | ---: | ---: |
| 2–96 | 2.74 / 2.78 | 3.10 / 3.16 | 3.02 / 3.09 |
| 97–256 | 2.76 / 2.79 | 3.20 / 3.26 | 3.13 / 3.30 |
| 257–512 | 2.77 / 2.81 | 3.35 / 3.43 | 3.33 / 3.46 |
| 513–768 | 2.84 / 2.88 | 3.59 / 3.93 | 3.48 / 3.58 |
| 769–1024 | 2.87 / 2.90 | 3.97 / 4.11 | 3.64 / 3.97 |
| 1025–1536 | 2.89 / 2.93 | 4.00 / 4.13 | 3.89 / 4.21 |
| 1537–2048 | 2.96 / 3.02 | 4.39 / 4.92 | 4.29 / 4.45 |

首窗 fused 比 stock 慢约 10%，到 513–768 已慢约 23%，最后一窗慢约 45%。最后一窗 fused 比 direct 快约 2.3%。同为输出 2048，并发 1 的末窗 P50 是 2.58 / 2.92 / 2.86 ms，fused 比 stock 慢约 11%。并发 8、输出 2048 时，direct 和 fused 分别传输约 385.81 和 385.34 MB 的 SSE 字节，客户端单波 CPU 最高分别为 0.108 和 0.119 核。初轮 stock 客户端未记录这两项。

## 生成序列与数值范围

输入 ID、输出长度和贪心设置相同。输出不是强制使用同一续写。并发 8、输出 2048 时，direct 对 stock 有 18/24 条完整序列一致，fused 对 stock 或 direct 各为 10/24。Fused 比较中最早在第 10 个生成位置分歧。并发 1 的四个输出档，direct 对 stock 各 4/4 一致，fused 对 stock 各 0/4 一致。最早分歧出现在第 3 个生成位置。这个实验比较 ID，不给出该组长输出的逐 token logprob 误差。

在并发 8、输出 2048 的三个模式都一致的 10 个请求中，末窗 ITL P50 为 2.96 / 4.36 / 4.30 ms，差距方向和量级与完整样本相同。这些请求来自原并发波，同波的其他请求可以有不同的输出。

## 实际生成 8192 个 token

Stock 和 fused 各完成 16 个请求、131072 个输出 token。请求 TPOT P50/P90 为 stock 的 3.17/3.17 ms 和 fused 的 6.48/6.66 ms。两波的输出吞吐分别为 stock 的 2516、2515 token/s 和 fused 的 1199、1263 token/s。

![并发 8、输出 8192 的流式 ITL 随生成位置的变化](gb200_long_decode_8192.png)

图中实线是每个位置窗口的 ITL P50，虚线是 P90。各窗口来自同一组请求。阶梯边界是统计窗口边界。

| 生成位置 | Stock P50 / P90 (ms) | Fused v2 P50 / P90 (ms) |
| --- | ---: | ---: |
| 2–96 | 2.74 / 2.78 | 3.02 / 3.07 |
| 513–768 | 2.83 / 2.89 | 3.49 / 3.66 |
| 1537–2048 | 2.95 / 3.01 | 4.29 / 4.46 |
| 2049–4096 | 3.08 / 3.15 | 5.17 / 6.50 |
| 4097–6144 | 3.27 / 3.37 | 7.34 / 8.34 |
| 6145–8192 | 3.47 / 3.57 | 9.41 / 10.78 |

最后一窗的 fused ITL P50 为 stock 的 2.72 倍。带预热的 decode 日志中，stock 的 832/832 个样本和 fused 的 829/833 个样本均为每路本地 batch 4。两者的 SSE 事件均为单 token，分别接收 4.31 和 4.34 GB 的解码后 SSE 数据。客户端 CPU 在两波中的最高平均用量分别是 0.386 和 0.195 核。该组记录覆盖客户端 CPU 和服务端批次，服务端及 router 的 CPU 归因仍未知。

Fused 与 stock 有 5/16 条完整输出 ID 一致，其余序列最早在第 10 个生成位置分歧。在这 5 条同输出的请求上，最后一窗 ITL P50 仍为 stock 3.46 ms、fused 9.04 ms。

## 性能空间

**减少跨卡读取的层数已有实测收益。** 并发 8、输出 2048 的 fused 实验把各 GPU 的层数从 9/9/9/9 调整为 4/4/14/14。每路 decode 的远端层由 27 层降为 22 层，K/V 的常驻 HBM 从每卡 4.5 GiB 改为每张 prefill 卡 2 GiB、每张 decode 卡 7 GiB。下表的独立复测两种放置均重新启动，只运行相同用例，以同一批 prompt 预热和测量。

| Fused v2 放置 | 请求 TPOT P50 (ms) | 末窗 ITL P50 / P90 (ms) | 吞吐中位数 (token/s) |
| --- | ---: | ---: | ---: |
| 9/9/9/9，主矩阵 | 3.737 | 4.29 / 4.45 | 2105 |
| 9/9/9/9，独立复测 | 3.732 | 4.27 / 4.47 | 2108 |
| 4/4/14/14，独立测量 | 3.591 | 4.07 / 4.23 | 2187 |

对比独立复测的均衡放置，新放置的请求 TPOT 下降 3.8%，末窗 ITL P50 下降 4.6%，吞吐增加 3.7%。独立对照中 10/24 条完整输出序列一致。远端层数的下降是逻辑工作量的变化，驱动限制使实测链路字节数未知。

**长输出的成本随累计历史增长。** 单个 BF16 token 在一个 Qwen3-4B 层中有 4096 字节 K/V。每路 decode 同时运行 4 个请求、27 个远端层时，输出 2048 的末窗平均上下文约 2304 token，每步约有 1.02 GB 的有效远端 K/V。输出 8192 的末窗对应约 3.40 GB。这个估算假设每个活跃历史行读一次，未扣除 L2 命中，也未加入协议或读放大。优先级在于减少远端层、历史读取字节或重复读取。更低精度的 KV 可降低字节数，需独立验证长序列的生成一致性。

**搬运与计算重叠仍依赖页布局。** 独立的 copy engine 双槽实验里，已知活跃页的连续跨度时，预取可以和模型计算重叠并获得收益。对碎片化整池预取，搬运无用历史行抵消了这项收益。该数据来自合成权重的逐层实验。 [CE 双槽实测](ce_overlap.md)

## 复现

先复制分层配置到新的 JSON，将 `prefill_tokens` 和 `decode_tokens` 都设置为 32768，配置不同 `socket_path`。Stock 启动时使用 `--mode stock --stock-transfer-backend nixl`。Direct 和 fused 使用 `--mode layered` 和各自的 `decode_attention`，保留配置中的 FULL、重叠调度及 prefix-only。每模式独占四卡。

```bash
source layered_kv_env.txt
export UCX_TLS=tcp,sm,cuda_copy,cuda_ipc
export SGLANG_ENABLE_HEALTH_ENDPOINT_GENERATION=0
export SGLANG_DIAG_BYPASS_HEALTH_GENERATE=1
python examples/runtime/layered_kv/launch.py --mode stock \
  --stock-transfer-backend nixl --config /tmp/long-output-stock.json
```

在另一终端运行主矩阵。每个模式使用独立输出目录。

```bash
source layered_kv_env.txt
python examples/runtime/layered_kv/bench_long_decode.py \
  --label stock --output /tmp/long-output-stock
```

复现扩展用例，把两种 KV 配额都增加到 65536，为 launcher 添加 `--context-length 9216`，并为客户端指定 `--shape 8 8192 --concurrent-rounds 2`。

[汇总 JSON](gb200_long_decode.json) 包含全部位置窗口、波次吞吐、服务日志抽样与输出 ID 对照。原始 SSE 请求级记录和 launcher 日志位于 `/tmp/sglang-layered-output-length`，扩展组在其 `extended-8192` 子目录。
