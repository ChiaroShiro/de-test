# 四卡 GB200 单份 KV 结论

长输出的主要变化来自把 attention 移到物理 KV owner。Qwen3-4B BF16、输入 512、输出 8192、并发 8 时，原分层 fused 的末窗 ITL 为 9.411 ms，单份 KV 的驻留全 TRT 加 Qwen QKV 融合为 3.393 ms。它接近原生 FlashInfer 的 3.466 ms。以同页大小、同 TRT 后端的原生实现为强基线，仍慢 15.1%。[长输出证据](gb200_resident_evidence.zip) · [汇总 JSON](gb200_single_copy.json)

四张 NV18 互联的 GB200 依旧按 9/9/9/9 分层，P/D 各两个 TP1 replica。每层只有一块权威 BF16 KV，包含 D0、D1 的最终物理页。P 直接写 D 持有的页租约，P 侧没有权威历史副本或整层 staging。每路 D 有 27 个远端层；这些 owner 用所在卡已有的 P 或 D 进程 CUDA context 计算 attention。远端 GPU 主要交换 Q、O、页表与门铃。每张卡实测约 4.501 GiB 权威 KV，单路 decode 容量为 65536 token。这里使用了 P 卡原有算力；与实际 prefill 并发的影响见下表。 [直接交接](gb200_prefill_handoff.md) · [驻留执行路径](resident_decode.md) · [Owner 计算和算子](gb200_owner_attention.md)

## 长输出对照

每模式两波 C8，各 16 个请求、131072 个生成 token，P512→O8192。TPOT 取各请求的中位数，末窗为第 6145–8192 个输出的 SSE ITL P50/P90，吞吐取两波中位数。历史页 1 组为 2048-token prefill chunk。后续页 16 组为 8192-token chunk 与 P graph 上限，P512 在两种设置下均为单块。页 16 的两个原生对照保留 P FlashInfer，D 分别用 FlashInfer 与 TRT。

| Decode 路径 | 页长 | TPOT (ms) | 末窗 ITL P50 / P90 (ms) | 输出 token/s |
| --- | ---: | ---: | ---: | ---: |
| 历史 stock FlashInfer | 1 | 3.169 | 3.466 / 3.573 | 2515 |
| 历史分层 fused 远读 | 1 | 6.483 | 9.411 / 10.782 | 1231 |
| 原生 FlashInfer | 16 | 3.174 | 3.466 / 3.575 | 2511 |
| 原生 TRT-LLM MHA | 16 | 2.699 | 2.947 / 3.228 | 2953 |
| 驻留 TRT，9 个本地层用 FlashInfer | 16 | 3.396 | 3.626 / 3.740 | 2348 |
| 驻留全 TRT | 16 | 3.256 | 3.476 / 3.564 | 2448 |
| 全 TRT + Qwen QKV，始终在 owner 计算 | 16 | 3.141 | 3.393 / 3.570 | 2538 |
| 全 TRT + Qwen QKV，自适应 | 16 | 3.138 | 3.386 / 3.574 | 2541 |
| 同页同核同 QKV，D 始终直接读远端 | 16 | 6.528 | 9.901 / 10.694 | 1224 |

自适应在每路 D 的实际批次总上下文不超过 1024 token 时选直接读图，超出后切到 owner 图。在长输出实验中，它比原生 TRT 的全程 TPOT 高 16.25%，末窗高 14.90%，吞吐低 13.94%。C1 的 P512→O512 用例则为 2.368 ms，相同 TRT 核的静态直接读为 2.365 ms。固定 P/D 配对的 4096 个输出 token 及所选 logprob 在切换前后与全程直接读逐位一致。该阈值的证据限于已测模型与批形。 [服务与同输入切换验证](resident_decode.md)

在 O8192 的相同推进区间，旧 fused 的两张 D 实收 NVLink payload 为 1685.06 GB，驻留全 TRT 加 Qwen QKV 为 1.77 GB，约减少 950 倍。把四卡所有 Rx 都合计时，约为 1685.21→4.40 GB。计数是每卡全部链路的 payload，覆盖不同长度的采样时段和同样约 256 个生成步。BF16 K/V 维持原格式。独立的 CUDA VMM 无损压缩测试在真实 Qwen KV 上未得到稳定加速。 [历史链路诊断](gb200_phase_profile.md) · [VMM 压缩对照](gb200_vmm_compression.md)

旧的多 context owner FlashInfer 在同配置 P2048→O512 C8 下，用私有 MPS 控制组将 TPOT 中位数从 20.750 ms 降至 4.220 ms，吞吐从 379 提升至 1756 token/s。16 条输出中 10 条完整一致。它支持多进程 context 调度是早期重要成本这一解释。最终路径直接复用现有 worker context，MPS 试验与上表的驻留 TRT 路径各自独立。原始 A/B 在 `/tmp/sglang-layered-phase-profile/owner-{plain,mps}.*`。

## 冷前缀 TTFT

每种服务先真实预热四个 P/D 配对，再清两角色的 prefix cache，并用不同种子的请求预热图与计算。C1 六波，C4 三波，输出固定 32 token。这里的冷是指计时 prompt 没有 prefix cache 命中。表内为单请求 P50/P90，单位 ms。

| 8192-token prefill chunk | P128 C1 | P128 C4 | P8192 C1 | P8192 C4 |
| --- | ---: | ---: | ---: | ---: |
| Stock FlashInfer，页 1 | 70.28 / 72.96 | 76.20 / 77.75 | 128.52 / 130.34 | 168.11 / 198.91 |
| Stock FlashInfer，页 16 | 69.77 / 72.62 | 75.75 / 78.30 | 126.52 / 128.75 | 178.17 / 202.34 |
| Stock TRT，页 16 | 69.77 / 73.15 | 71.98 / 76.47 | 125.50 / 126.26 | 157.79 / 203.49 |
| 驻留全 TRT + Qwen QKV，页 16 | 66.01 / 68.31 | 69.80 / 79.20 | 123.49 / 125.86 | 138.62 / 202.24 |

将 8192 输入固定拆成四个 2048-token chunk，是另一组冷前缀对照。Stock 的 C1/C4 TTFT P50 为 173.50/221.70 ms，单份页的 paged prefix 为 271.28/410.10 ms，连续区间 CUTLASS 为 204.22/279.59 ms。CUTLASS 比同池 paged 快，仍落后于同 chunk 配置的 stock。8192 一次完成时没有续块 prefix，TTFT 不能归因于区间 kernel。原诊断的 P 完成至 D ready 约 3 ms，而 prefill forward 的差异达数十至数百毫秒。图提交与跨 chunk 历史 attention 是主要优化对象。 [逐请求 TTFT 与分块实验](gb200_prefill_handoff.md) · [OTLP 时间线](gb200_phase_profile.md)

## 同时有新 prefill

每臂一波 8 个 P512→O8192 请求。最慢的长流到 1024 个输出后，按 4 请求/秒送入 P4096→O4 背景请求。无背景列和 4 请求/秒列各自独立运行。此组的原生对照为 stock FlashInfer 页 1。

| 路径 | 无背景末窗 P50/P90 (ms) | 有背景末窗 P50/P90 (ms) | 背景 TTFT P50/P90 (ms) | 背景完成输入 token/s |
| --- | ---: | ---: | ---: | ---: |
| Stock FlashInfer | 3.467 / 3.575 | 3.470 / 3.588 | 49.34 / 58.58 | 16440 |
| 驻留 TRT，本地层 FlashInfer | 3.672 / 3.803 | 3.726 / 4.307 | 50.60 / 53.62 | 16399 |
| 驻留全 TRT | 3.486 / 3.608 | 3.518 / 4.300 | 50.39 / 53.33 | 16469 |

背景提交期分别完成 93、106、101 条新请求，无积压越过提交窗口。驻留全 TRT 的长流末窗 P90 从 3.608 增至 4.300 ms。P 卡采样的 GPU 活跃率中位数已为 100%，每卡功耗中位数在有背景时约 348–352 W，无背景约 280 W。Stock P 卡的采样中位数为 0%，短时 prefill 仍可过采样间隔完成。GPU 活跃率只反映采样窗内有工作，不能用来推定 SM 饱和或更高负载的表现。这一混合组未测最终 Qwen QKV 自适应配置。 [混合驱动](bench_mixed_pd.py) · [原始样本](gb200_resident_evidence.zip)

## 数值与边界

- 乱序物理页、跨 DP、半页、取消后槽位复用的 FP32 oracle 已通过。强原生 TRT 对照中，静态全 TRT 与 Qwen QKV 的两档长输出合计 163840 个位置，输出 ID 全同。固定配对时，所选 logprob 和 top-4 也逐位相同。自然并发检查中，静态全 TRT 加 Qwen QKV 匹配 192/192 ID，最大 logprob 差 0.097876，仍超出 0.08 门槛。早期页 1 驻留 FA2 有一处序列分歧。直接交接的两种 chunk 预算也各匹配了 192/192 ID，但最大 logprob 差分别为 0.109069 和 0.088244。 [交接验证](gb200_handoff_validation.json) · [驻留数值记录](resident_correctness.json)
- P4096 背景混合组和旧 MPS 对照使用自然路由。混合全 TRT 对 stock FlashInfer 的八条长流有两条完整 ID 相同，不能由此替代同算法的数值对照。
- 剩余时间包含 owner 请求/回复、进程调度、共享 GPU 竞争及模型处理。每个模式只测一次独立服务启动，差距也没有覆盖所有请求分布。附加的投影迁移板在正式产出前报 CUDA 719。随后只观察到 GPU 0 的 NVML recovery action 为 Reset，尚未定位触发原因。该板在独立脚本中，性能和数值验证未完成。 [投影实验记录](gb200_owner_attention.md#未完成的投影迁移实验)

## 复现

在项目根目录启动驻留实验。文件 [gb200_resident_qwen3_4b.json](gb200_resident_qwen3_4b.json) 保留静态全 TRT 与均衡分层，启用区间 prefix 路径。自适应使用它的独立副本，设置新的 `socket_path`、`resident_direct_max_tokens=1024`。需要逐字复刻实验启动参数时，从归档取相应的 `runs/<mode>/config.json`。

```bash
source layered_kv_env.txt
python examples/runtime/layered_kv/launch.py \
  --config examples/runtime/layered_kv/gb200_resident_qwen3_4b.json \
  --context-length 9216 --chunked-prefill-size 8192 --prefill-graph-max-tokens 8192
```

用相同页 16 配置与预算启动原生对照时，另传 `--mode stock --stock-transfer-backend nixl --stock-match-layered-schedule`，并设置 `--stock-decode-attention-backend trtllm_mha` 或 `flashinfer`。Stock 启动前设置 `UCX_TLS=tcp,sm,cuda_copy,cuda_ipc`。每种运行用新的输出目录。

```bash
source layered_kv_env.txt
python examples/runtime/layered_kv/bench_long_decode.py --label resident --output /tmp/resident-speed \
  --input-len 512 --shape 8 8192 --shape 8 2048 --concurrent-rounds 2
python examples/runtime/layered_kv/bench_long_decode.py --label p8192 --output /tmp/resident-ttft \
  --input-len 8192 --shape 1 32 --shape 4 32 --serial-rounds 6 --concurrent-rounds 3 \
  --prime-pd-connections
python examples/runtime/layered_kv/bench_mixed_pd.py --label resident --output /tmp/resident-mixed \
  --rate 4 --background-input 4096
```

短 TTFT 将输入改为 128。混合无背景对照用 `--rate 0`。完整运行目录位于 `/tmp/sglang-layered-phase-profile`，CUDA 算子实验位于 `/tmp/sglang-layered-kv-operator`。 [运行证据归档](gb200_resident_evidence.zip)
