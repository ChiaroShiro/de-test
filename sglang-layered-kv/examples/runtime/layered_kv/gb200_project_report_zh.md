# 四卡 GB200 单份 KV 的 PD 分离推理

## 研究问题与阶段结论

本项目研究在 prefill 和 decode 分离的 SGLang 服务中，如何让模型每层只有一份权威 KV，同时兼顾长输出的解码速度和首 token 延迟。在四张 NV18 互联的 GB200 上，Qwen3-4B BF16 的 36 层按 9/9/9/9 放置。Prefill（P）和 decode（D）各有两个独立的 TP1 副本，每个 D 的最终 KV 页容量为 65,536 token，主实验的单请求上下文上限为 9,216。最终配置每卡约占 4.501 GiB 权威 KV，P 侧权威历史分区和整层历史 staging 均为零。新方案及其同布局对照保持均衡放置和 BF16 KV。原生对照保留本地 KV，历史 fused 则保留旧的 P/D 交接方式。 [物理布局与交接验证](runtime_correctness.md) · [单份 KV 汇总](gb200_single_copy.json)

输入 512、输出 8192、全局并发 8 时，从旧分层 fused 改为最终驻留路径，末段的客户端 ITL 中位数由 9.411 ms 降到 3.393 ms。这个结果达到同页 FlashInfer 原生对照的水平。与同页、同 TRT 后端的更强原生对照相比，末段仍慢 15.1%。后续的自适应执行保住了短请求的低延迟，长输出的总体差距仍在。 [真实服务结果与数值记录](resident_decode.md) · [配置、时间线和逐请求证据](gb200_resident_evidence.zip)

## 实现如何演化

1. **Prefill 直接写最终页。** D 先预留物理页，P 按请求租约把 K/V 写进该 D 的最终槽。P 完成最后一层的写入并确认 CUDA event 后，才发布辅助结果与成功通知。取消请求也遵循这个顺序，GPU 写完才归还页。续块使用已提交的最终页读 prefix。早期实现一度把 P 的调度槽误用为最终写入槽，相关性能记录已撤回。本文采用修复后重新运行的数据。 [直接交接与延迟](gb200_prefill_handoff.md) · [槽位和取消回归](gb200_handoff_validation.json)
2. **把远端历史读从解码主路径移出。** 旧 fused v2 仍在请求方 D 计算 attention。从连续页或离散槽向 shared memory 发 TMA，使用 affine 2D 或 SM100 gather4，配合双缓冲、双 KV head 和按实际长度计算有效 split。它省去了整层历史 staging，却仍随上下文增长反复经过 NVLink。新方案让远端层在 owner 卡上已有的 P 或 D worker context 中算 attention。请求方发 Q 和页表，owner 读本地历史并返回 O。GPU 票据约束本步 K/V 写入、远端读取和下一层消费的顺序。P 卡会为长解码承担实际 attention 计算。 [旧 fused 方案](gb200_results.md) · [Owner 执行机制](gb200_owner_attention.md)
3. **统一算子后隔离放置收益。** 页 16 的同核对照用同一个 TRTLLM-Gen 后端、相同 Qwen QKV 处理和同一权威布局，只改变远端层在哪里计算。Qwen 路径把 Q/K RMSNorm、NeoX RoPE、当前 K/V 写入及远端 Q 发布合为一个 kernel。自适应由主机在每个 decode 步开始时从两张已捕获的 FULL 图中选一张。当该路 D 的有效批次总上下文 `ΣL ≤ 1024` 时在 D 上用 TRT 直读，超出时由 owner 执行。同一请求跨步沿用已有页表和权威 KV。 [同核对照与双图切换](resident_decode.md)

FlashAttention-3 已研究 TMA 和 warp specialization。DAK 从主机内存直读并评测了 GH200 与 PCIe Blackwell，DirectKV 针对 CPU–GPU NVLink-C2C 的 KV 卸载，SwiftEP 的 NVLink 零拷贝针对 MoE 专家路由。Infinite-LLM 已将 Q 送到 KV 所在实例，WEAVER 则在多模型服务中用共享内存和通知把 attention 交给已有实例。这里的增量是把最终页租约、固定逐层 owner、驻留计算和每步双图选择接入同一套四卡 SGLang PD 服务，再用同后端对照、真实生成和时间线验证收益与代价。 [FlashAttention-3](https://arxiv.org/abs/2407.08608) · [DAK](https://arxiv.org/abs/2604.26074) · [DirectKV](https://www.usenix.org/conference/osdi26/presentation/luo) · [SwiftEP](https://www.usenix.org/conference/nsdi26/presentation/li-xingyi) · [Infinite-LLM](https://arxiv.org/abs/2401.02669) · [WEAVER](https://www.usenix.org/system/files/atc25-gao.pdf)

## 长输出与链路

P512→O8192，每个模式测两波并发 8，合计 16 条请求和 131,072 个输出 token。使用固定种子的输入 ID、贪心采样和 ignore EOS。TPOT 是每请求首事件至末 token 的平均间隔，再对请求取中位数。末窗 ITL 统计第 6145–8192 个输出位置，吞吐取两波中位数。历史页 1 组的 P chunk 上限为 2048，新页 16 组为 8192，两组的 P512 均只走一个 chunk。页 16 原生 FlashInfer 提供较弱对照，页 16 原生 TRT-LLM MHA 是同后端的较强对照。 [原始长输出](gb200_long_decode.md) · [后续同配置数据](gb200_single_copy.json)

| Decode 路径 | 页长 | TPOT P50 (ms) | 末窗 ITL P50/P90 (ms) | 输出 token/s |
| --- | ---: | ---: | ---: | ---: |
| 历史原生 FlashInfer | 1 | 3.169 | 3.466 / 3.573 | 2515 |
| 历史 fused v2 远读 | 1 | 6.483 | 9.411 / 10.782 | 1231 |
| 原生 FlashInfer | 16 | 3.174 | 3.466 / 3.575 | 2511 |
| 原生 TRT-LLM MHA | 16 | 2.699 | 2.947 / 3.228 | 2953 |
| 同页同核同 QKV，D 始终直接读远端 | 16 | 6.528 | 9.901 / 10.694 | 1224 |
| 驻留全 TRT + Qwen QKV，静态 | 16 | 3.141 | 3.393 / 3.570 | 2538 |
| 驻留全 TRT + Qwen QKV，自适应（本次阈值 1024） | 16 | 3.138 | 3.386 / 3.574 | 2541 |

![P512→O8192 C8 静态驻留、同核远读与两种本地 KV 原生对照的流式 ITL 中位数](gb200_resident_itl.png)

图左只改变 attention 的执行位置，共用相同的分层页布局、BF16 格式和 Qwen QKV 处理。图右固定静态驻留路径，分别对照本地 KV 的 FlashInfer 与 TRT，两图纵轴尺度不同。自适应数据仅列在上表。执行决策按单个 D 的有效批次计算，C8 的每路 D 通常已有四条 P512 请求，批次起始上下文已高于本次校验的阈值。C1 的两条固定配对请求实际跨过了切换点，因此短请求与切换边界使用独立样本。

同核直接读到静态驻留，末窗 P50 从 9.901 降至 3.393 ms，降低 65.7%，耗时约为原来的 1/2.92。输出吞吐从 1224 增至 2538 token/s。自适应相对原生 TRT 的 TPOT 高 16.25%，末窗 P50 高 14.90%，吞吐低 13.94%。C1 的 P512→O512 用例中，自适应与静态直读的 TPOT 分别为 2.368 和 2.365 ms。旧 fused 的尾段 GPU 图约 9.77 ms，其中远端 attention 主核约 6.80 ms，图内空隙不到 0.1 ms。对约 256 步的独立 NVLink payload 快照，两张 D 卡实收从旧 fused 的 1685.06 GB 降到驻留 Qwen 的 1.77 GB，四卡合计约从 1685.21 降至 4.40 GB。计数覆盖整卡链路活动，单根链路和单 kernel 的归属未测量。 [尾段时间线](gb200_phase_profile.md) · [驻留链路快照](gb200_single_copy.json)

Qwen3-4B 每层有 8 个 KV 头，每头 128 维。BF16 的 K 与 V 合计每个历史 token、每层 4096 字节。按晚段每个 D 同时解码四条、每条约 7692 个历史 token 估算，直接远读 27 层每步需要约 3.40 GB 的有效远端历史数据。驻留依旧对完整历史计算 dense attention。历史保留在 owner 的 HBM，跨卡流量由本步激活与元数据主导。 [历史流量计算与实测](gb200_phase_profile.md)

## 首 token 与混合负载

TTFT 测试先真实预热四种 P/D 配对，再清两侧 prefix cache，用不同种子的请求预热计算。计时用冷 prompt，固定输出 32 token，C1 六波、C4 三波。8K chunk 组的 P 使用 BREAKABLE 图，D 使用 FULL 图，P8192 可一次完成。表按请求计算 P50/P90，单位为 ms。 [逐波数据和配置](gb200_handoff_ttft.json)

| 8192-token chunk | P128 C1 | P128 C4 | P8192 C1 | P8192 C4 |
| --- | ---: | ---: | ---: | ---: |
| 原生 FlashInfer，页 1 | 70.28 / 72.96 | 76.20 / 77.75 | 128.52 / 130.34 | 168.11 / 198.91 |
| 原生 FlashInfer，页 16 | 69.77 / 72.62 | 75.75 / 78.30 | 126.52 / 128.75 | 178.17 / 202.34 |
| 原生 TRT，页 16 | 69.77 / 73.15 | 71.98 / 76.47 | 125.50 / 126.26 | 157.79 / 203.49 |
| 静态驻留全 TRT + Qwen QKV | 66.01 / 68.31 | 69.80 / 79.20 | 123.49 / 125.86 | 138.62 / 202.24 |

保持 2K chunk 时，P8192 C1/C4 的 TTFT P50 为原生 173.50/221.70 ms、最终页直写加 paged prefix 271.28/410.10 ms、最终页直写加连续区间 CUTLASS 204.22/279.59 ms。连续区间减轻了远端 prefix attention，仍慢于同 chunk 的原生对照。早期 OTLP 中 P 完成到 D 就绪约 3 ms，主要差异在 P forward 和分块历史读取。8K 单块与 2K 多块分别测量，单块结果也没有触发续块的区间优化。 [续块算法和数值](gb200_prefill_handoff.md) · [首 token 时间线](gb200_phase_profile.md)

混合负载在八条 P512→O8192 长流都生成至少 1024 token 后，按 4 请求/秒加入 P4096→O4。考虑 P 卡同时承担 owner attention，必须把长流与新请求一起看。原生页 1 FlashInfer 的尾段 P50/P90 从无背景的 3.467/3.575 变为 3.470/3.588 ms。驻留全 TRT 从 3.486/3.608 变为 3.518/4.300 ms。两组在提交窗口内完成全部背景请求，背景 TTFT 分别为 49.34/58.58 与 50.39/53.33 ms，完成约 1.64 万输入 token/s。驻留组 P 卡的 GPU 活跃率采样中位数为 100%，这个利用率指标不等于 SM 饱和。该混合组没有覆盖最终 Qwen 自适应路径，也没有验证更高背景请求率。 [混合数据及 GPU 样本](gb200_single_copy.json)

混合组的全 TRT 驻留在所测速率下维持了接近原生 FlashInfer 的末段中位数，但长流 P90 增加约 0.69 ms，说明共享 P 算力时需要分别看中位数和尾部。上述背景速率是单一控制点，各模式只测一次服务启动。原生页 16 TRT 提供了更强的无背景基线。该后端的带背景差距仍待同配置测量。 [混合用例与独立长输出对照](gb200_single_copy.md)

## 正确性、负结果和故障

最终页写入通过了四卡乱序页、跨副本、半页和取消复用回归。真实取消后的替换请求与对照的输出及 logprob 一致。与原生 TRT 比较，静态驻留全 TRT 及其 Qwen 融合在两档流式长输出中的 ID 全同。两档重用同 16 个 prompt，O2048 和 O8192 分别核对 32,768 和 131,072 个位置，合计 163,840。固定配对的所选 logprob 与 top-4 逐位一致。两路 D 的自适应切换另核对 4,096 个 ID 和所选 logprob，均与静态直读逐位相同。自然并发短测中，最终静态方案的 192/192 个 ID 相同，最大 logprob 差 0.097876，超过 0.08 门槛。旧页 1 驻留 FA2 在一个提示上出现序列分歧。长流 ID、固定配对与自然并发 logprob 分别采用各自的实际口径。 [生成和配对证据](resident_correctness.json) · [物理页、中止与复用](gb200_handoff_validation.json)

同配置的旧 owner FlashInfer 在私有 MPS 下把 TPOT 从 20.750 降到 4.220 ms，两组 16 条中有 10 条输出 ID 完全一致。这组结果支持 context 交接是早期成本。服务主线改为复用既有 worker 的 context。CUDA VMM 无损压缩对真实 Qwen KV 没有稳定加速，owner 历史页 L2 预取也没有得到稳定收益。等待期间预取本地权重在独立板上缩短约 1.5%–1.9%，整服务收益尚待验证。下一步优先在相同页 16 TRT 原生与最终驻留两种配置下，用多个背景请求率重复启动并测 P90，同时固定失配请求的前缀定位 logprob 超差。单一模型、每配置一次服务启动与两波长请求支持这组对照，覆盖范围尚不足以推广到所有负载。 [MPS 对照](gb200_single_copy.md) · [压缩结果](gb200_vmm_compression.md) · [预取配对实测](gb200_owner_attention.md)

北京时间 2026-11-30 04:54:10 启动独立的 owner 投影迁移板，04:56:41 前后在 CUDA event 同步处观察到 719，约 05:00 观察到 GPU 0 的 NVML recovery action 为 Reset。同日北京时间 11:25（原始记录 03:25 UTC）的只读复核仍显示 Reset。当前证据没有确定 Xid、触发根因或物理损坏。投影迁移未得到可使用的数值或性能结果，也未接入服务主线。设备故障后，元数据 glue graph 复用、FA2 后端校验范围和权威零槽保护三项修正仅用 CPU 验证，两个完整模块通过 32 项测试及 6 个子测试。表中的 GPU 数据来自这些修正前已完成的有效运行。本轮没有复位设备或启动新的 GPU 实验。 [独立实验记录](gb200_owner_attention.md#未完成的投影迁移实验) · [CPU 兼容性复核](resident_decode.md#归档后的兼容性复核)

## 复现入口

以下为历史实验的复现命令。研究 preset 默认静态驻留。复现自适应时复制配置文件，设置新的 `socket_path`，并添加 `"resident_direct_max_tokens": 1024`。两张图仍使用同一份物理 KV。原生页 16 对照保留相同容量与 P 预算，使用 `--mode stock --stock-transfer-backend nixl --stock-match-layered-schedule --stock-decode-attention-backend trtllm_mha`，或者把 decode 后端设为 `flashinfer`，并令 `UCX_TLS=tcp,sm,cuda_copy,cuda_ipc`。实验实际用过的配置和输出可从归档取出。 [静态 preset](gb200_resident_qwen3_4b.json) · [已有运行目录归档](gb200_resident_evidence.zip)

```bash
cd /workspace
source layered_kv_env.txt
python examples/runtime/layered_kv/launch.py \
  --config examples/runtime/layered_kv/gb200_resident_qwen3_4b.json \
  --context-length 9216 --chunked-prefill-size 8192 --prefill-graph-max-tokens 8192
```

另一个终端运行以下客户端。每次运行使用不同的输出目录。短 TTFT 把输入长度改为 128。2K chunk 的对照同时把 launcher 的 chunk 和 P 图上限改为 2048，并按分块实验选择 prefix 后端。 [分块复现步骤](gb200_prefill_handoff.md#复现)

```bash
cd /workspace
source layered_kv_env.txt
python examples/runtime/layered_kv/bench_long_decode.py --label resident --output /tmp/resident-speed \
  --input-len 512 --shape 8 8192 --shape 8 2048 --concurrent-rounds 2
python examples/runtime/layered_kv/bench_long_decode.py --label p8192 --output /tmp/resident-ttft \
  --input-len 8192 --shape 1 32 --shape 4 32 --serial-rounds 6 --concurrent-rounds 3 \
  --prime-pd-connections
python examples/runtime/layered_kv/bench_mixed_pd.py --label resident --output /tmp/resident-mixed \
  --rate 4 --background-input 4096
```
