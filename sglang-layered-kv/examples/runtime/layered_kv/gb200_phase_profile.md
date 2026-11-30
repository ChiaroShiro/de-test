# GB200 长输出与首 token 时间线

四张 GB200 运行 Qwen3-4B BF16，prefill 和 decode 各两个 TP1 replica。Stock 使用默认图和调度、原生本地 KV、NIXL CUDA IPC。Fused 使用 FULL decode graph、decode 重叠调度和 prefix-only prefill，物理 KV 每层只在一个 owner，按 9/9/9/9 均衡放置。两模式统一用 9216 上下文上限和 65536 token/replica 的配额。

## 长输出尾段

同一波八个请求各有 512 个输入 token。当最慢的客户端流生成到第 1792 或 7168 个 token 后，向两路 decode 请求 CUPTI CPU/GPU profile。通过图上的 `g_sk` 和 batch size 只保留每路本地 batch 4、完整 36 层的 forward。每模式每个输出长度每路均有 12 步有效样本。表中给出 GPU 2 的逐步中位数，时间单位为 ms。

| 输出长度 | 模式 | 当前每请求历史 | GPU 图跨度 | 远端 attention 主核 | Fused merge | 本地 FlashInfer + merge | 图内空隙 | CPU `cudaGraphLaunch` |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2048 | Stock | 2318.5 | 2.954 | 0.000 | 0.000 | 0.699 | 0.065 | 0.330 |
| 2048 | Fused | 2317.0 | 4.251 | 1.572 | 0.095 | 0.243 | 0.083 | 0.334 |
| 8192 | Stock | 7699.5 | 3.421 | 0.000 | 0.000 | 1.181 | 0.062 | 0.329 |
| 8192 | Fused | 7692.2 | 9.771 | 6.801 | 0.089 | 0.532 | 0.084 | 0.324 |

GPU 图跨度从该图第一个 GPU 活动的开始算到最后一个活动结束。图内空隙是这段区间扣除全部图内 GPU 活动区间的并集。各 kernel 类别使用独立的中位数，存在重叠时无需与跨度相加。8192 输出尾段的两个图还有约 2.30–2.36 ms 的其他 kernel。Fused 增加的主要时间发生在远端 attention，图内空隙和 CPU 发图时长接近 stock。GPU 3 的结果相同量级。

在 profiler 开始前，同一波请求进行了两个只读 NVLink payload counter 快照。用 `nvidia-smi nvlink -gt d` 的各链路 Tx/Rx KiB 差值和采样时间计算每卡聚合数据速率。Fused 在 2048 尾部前测得 GPU 2/3 分别接收 219.7/220.6 GB/s。在 8192 尾部前接收 342.2/342.4 GB/s，同时 GPU 0/1 各发送约 228 GB/s。Stock 对应窗口的 payload 计数器差值为零。这些值覆盖整卡的链路活动，单根链路的利用率和单 kernel 的归属仍未知。 [NVIDIA SMI 计数器口径](https://docs.nvidia.com/deploy/nvidia-smi/index.html#nvlink)

按两次快照间的八条流位置变化，将每一步有效上下文长度乘以每个 token/层的 4096 字节及 27 个远端层。2048 和 8192 两档分别预期两张 D 卡合计接收 469.54 和 1683.40 GB。实际接收 472.21 和 1685.06 GB，分别相差约 0.57% 和 0.10%。这个对照支持历史 KV 在每个 decode 步中近乎完整经过 NVLink。

## 首 token

用请求 ID 关联 P/D 的 OTLP span，再通过同一 trace ID 关联 router。Client 记录请求提交和首个 SSE 的本机时间，以及 D 返回的首 SSE 生成时间戳。P128 C1 六个请求、P8192 C1 四个请求、P8192 C4 两波共八个请求，表中各组移除第一波再取中位数。首个 stock 请求发生一次 2479 ms 的 NIXL prefill bootstrap 冷启动，原始值保留在数据中。

| 输入与并发 | 模式 | Client TTFT (ms) | Router 收到至 P forward (ms) | P forward (ms) | P 结束至 D KV ready (ms) | D ready 至发首事件 (ms) | D 发首事件至客户端 (ms) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 128, C1 | Stock | 68.25 | 4.79 | 14.38 | 2.86 | 1.36 | 45.82 |
| 128, C1 | Fused | 111.12 | 4.27 | 54.15 | 3.15 | 1.43 | 46.48 |
| 8192, C1 | Stock | 179.26 | 8.37 | 122.52 | 3.27 | 1.74 | 44.36 |
| 8192, C1 | Fused | 410.72 | 7.96 | 350.64 | 3.58 | 2.18 | 45.38 |
| 8192, C4 | Stock | 232.36 | 60.70 | 130.79 | 2.76 | 1.33 | 33.81 |
| 8192, C4 | Fused | 519.58 | 170.88 | 318.13 | 3.71 | 1.85 | 24.11 |

P forward 是 prefill scheduler 的墙钟 span，包含分块衔接。D transfer 等待与 P forward 大量重叠，首 token 路径按 P 完成到 D ready 的跨角色时间差计入。短和长 C1 都在 P forward 拉开。C4 时，P 侧排队的中位数从 stock 的 39.55 ms 增至 fused 的 142.10 ms。D 首事件时间戳和客户端时间戳之间还包含 backend 与 router 的流式交付，当前证据无法细分各段。

### Prefill GPU 执行

直接交接首版的 prefill 写入误用 P 的逻辑槽号，无法证明写到了 D 预留的物理页。原版直接交接的 TTFT 和 GPU profile 已撤回，下面只保留通过正确性验证的原始对照。

Prefill 的 GPU trace 选本地 batch 1。P128 在 GPU 0 各取两步，Stock graph 每步分成 37 个 graph launch。原 fused 有 490 个单 kernel launch API，GPU 活跃时间与 graph 接近，图间 GPU 空隙大得多。

| P128 方案 | GPU 跨度 (ms) | GPU 已占用时间并集 (ms) | 跨度内无该步 GPU 活动 (ms) | GPU 图 / 其他 kernel 启动 API 次数 |
| --- | ---: | ---: | ---: | ---: |
| Stock | 18.12–19.58 | 3.62 | 14.49–15.96 | 37 / 132 |
| 原 fused | 53.55–53.71 | 3.64 | 49.92–50.07 | 0 / 490 |

P8192 的最后一个 2048-token chunk 在 GPU 0 的分解如下。旧 fused 的 72 个 TMA gather 占据了大部分 GPU 时间窗，FlashInfer 使用已搬到本地的 prefix。多条 stream 的活动区间可能重叠，kernel 累计时长和 GPU 跨度分开统计。

| P8192 方案 | 最后一块 GPU 跨度 (ms) | TMA gather (ms) | FlashInfer paged (ms) | Canonical copy / store (ms) |
| --- | ---: | ---: | ---: | ---: |
| Stock | 39.92 | 0.00 | 22.23 | 0.14 |
| 原 fused | 131.14 | 126.53 | 22.30 | 0.79 |

## 复现

按 [长输出对照](gb200_long_decode.md) 启动同模式，并为 launcher 增加 `--diagnostic-otlp-endpoint 127.0.0.1:4317`。客户端使用项目自带的 OTLP gRPC 接收和 profiler 控制。

```bash
source layered_kv_env.txt
python examples/runtime/layered_kv/bench_pd_phases.py \
  --label stock --output /tmp/phase-profile/stock
python examples/runtime/layered_kv/summarize_pd_phases.py /tmp/phase-profile \
  --mode stock --mode fused --output /tmp/phase-profile/summary.json
```

Prefill GPU trace 使用客户端的 `--phase prefill`，结果目录设为 `/tmp/phase-profile/stock-prefill` 或相应的模式名。归档时为每个结果添加 `--prefill-mode`。

原始数据在 `/tmp/sglang-layered-phase-profile/{stock,fused}`。每步 GPU 数据、每请求相位时间与链路采样位置保存在 [phase profile 结果](gb200_phase_profile.json)。
