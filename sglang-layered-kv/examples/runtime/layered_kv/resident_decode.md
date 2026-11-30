# GB200 驻留 attention 与数值复核

Qwen3-4B BF16 在四张 NV18 互联的 GB200 上运行，prefill 和 decode 各两个 TP1 replica。按层号依次将 KV 分配给 GPU 0、1、2、3，每卡持有 9 层。Prefill 直接写 decode 分配的最终物理页。每个层只有一份权威 KV，各请求占用其中相应的槽位。每个 decode replica 的容量为 65,536 token，四卡各持有约 4.5 GiB 权威 KV。实验使用 context 9216，prefill 分块和最大捕获形状均为 8192。

每个现有 worker 在自己的 CUDA context 内处理分配给本卡的层。GPU 0/1 各有两个服务流，分别接收来自两张 decode 卡的请求。GPU 2/3 各用一个服务流接收另一张 decode 卡的请求。每个真实 decode 步先发布本批的页信息，再给三个远端 worker 各提交一次工作。每层的 GPU 票据保证当前 token 的权威 K/V 写入先于读取，输出完成先于下一层消费。模型捕获阶段的预热不向远端提交工作。[控制面](../../../python/sglang/srt/mem_cache/layered_kv/resident_service.py) · [GPU 端点](../../../python/sglang/srt/mem_cache/layered_kv/owner_resident.py)

Broker 按层号分配 CUDA IPC 内存。采用 direct handoff 时，每个层分配仅包含 D0、D1 的最终 K 和 V 槽。P 根据 D 的预留页号在同一内存中直接写入。四张卡的启动日志逐层列出了 9:9:9:9 放置和每卡约 4.5 GiB 权威 KV，历史 staging 为零。独立的四卡物理测试使用真实 page16 分配器、不同 P/D 配对、非连续页及最后一个部分页，对两路 D 的 FP32 输出最大绝对误差分别为 0.003899、0.005679。该物理测试使用 fused 消费者。正式 TRT 服务的证据来自下文的独立模型运行。[Broker](../../../python/sglang/srt/mem_cache/layered_kv/service.py) · [映射布局](../../../python/sglang/srt/mem_cache/layered_kv/client.py) · [最终槽租约](../../../python/sglang/srt/mem_cache/layered_kv/handoff.py) · [四卡物理测试](../../../test/manual/kv_transfer/check_layered_pd_handoff.py)

## 长输出耗时

每种形状使用 512 个输入 token，两波并发 8，每波结束后才开始下一波。表中给出 16 个请求的 TPOT 中位数，以及生成位置 6145–8192 的 ITL 中位数。原生对照使用本地 KV、NIXL、breakable prefill 和 FULL decode，保持相同的页大小、容量和调度设置。数据来自独立启动的单轮服务，保留了每个请求的流式记录。

| Decode | 每页 token | 输出 2048 的 TPOT (ms) | 输出 8192 的 TPOT (ms) | 末窗 ITL (ms) | 输出 8192 的两波吞吐中位数 (token/s) |
| --- | ---: | ---: | ---: | ---: | ---: |
| 驻留 FA2 | 1 | 3.489 | 4.389 | 5.355 | 1818 |
| 驻留 TRT，9 个本地层用 FA2 | 16 | 3.113 | 3.396 | 3.626 | 2348 |
| 驻留 TRT，全部 36 层 | 16 | 3.002 | 3.256 | 3.476 | 2448 |
| 驻留全 TRT，融合 Qwen3 Q/K 归一化、RoPE、当前 KV 写入和 Q 发布 | 16 | 2.866 | 3.141 | 3.393 | 2538 |
| 原生 FlashInfer FA2 | 16 | 2.843 | 3.174 | 3.466 | 2511 |
| 原生 TRT-LLM MHA | 16 | 2.445 | 2.699 | 2.947 | 2953 |

全 TRT 驻留配置的末窗 ITL 比原生 FA2 高 0.3%，比采用相同 TRT 算子的原生配置高 18.0%。全 TRT 共享 decode 卡上的 compact block table，9 个本地层与 27 个远端层采用相同的 NHD TRTLLM-Gen 算术。16-token 页配置按真实物理页号和真实 token 长度刷新 owner 元数据。每个 owner 每步复制固定宽度的 int32 块表和序列长度。以 B4、最大上下文 9216 为例，块表为 4 × 576 × 4 = 9216 字节，另有 16 字节长度。[长输出驱动](bench_long_decode.py)

Qwen3 融合路径在原始 packed QKV 投影上进行 RMSNorm 和 NeoX RoPE，然后把当前 K/V 写入真实物理槽。远端层在同一 kernel 中发布 Q。实际模型权重的单层检查在 batch 1、4、16 上验证了 Q/K/V 逐位相同。加入该优化后末窗 ITL 比原生 FA2 低 2.1%，仍比原生 TRT 高 15.1%。[融合实现](../../../python/sglang/kernels/ops/communication/owner_qwen_qkv.py)

保持 16-token 页、相同 Qwen3 QKV 处理、相同 TRTLLM-Gen、相同分层放置和直写 handoff，只把 27 个远端层的 attention 移回请求方 GPU。此时远端层由 D 直接读取历史，省去逐层的请求/回复。运行相同 16 条 P512→O8192 请求时，TPOT 中位数由驻留的 3.141 ms 增至 6.528 ms，末窗 ITL 由 3.393 ms 增至 9.901 ms，两波吞吐中位数由 2538 降至 1224 token/s。两者逐 token 的长输出 ID 完全相同。

![按生成位置统计的 ITL 中位数。左图使用相同的分层 KV，右图比较两个本地 KV 基线。](gb200_resident_itl.png)

图中阶梯代表基准的生成位置统计区间。每个区间汇集了同一组 16 个请求的流式间隔。两幅图分别给出完整量程和本地 KV 对照所需的细量程。[绘图脚本](plot_resident_itl.py) · [原始流式记录与 CUPTI trace](gb200_resident_evidence.zip)

### 同一个请求中切换执行位置

`resident_direct_max_tokens` 默认为 0。在全 TRT 配置中设为正整数时，运行时按未填充批次的真实 token 总数选一张 FULL graph。总数在阈值以内时直接读远端页，超过阈值时让对应 owner 计算。选择发生在每个 decode 步开始时，两张图使用同一请求页表与既有权威 K/V。每种 batch 大小分别捕获两张图，owner 子图按 batch 复用。

阈值取 1024 时，分别向 P0/D0、P1/D1 各发一条 P512→O2048 请求。两个 decode replica 都实际运行了直接读图，并在各自上下文第一次增至 1025 时运行 owner 图。两条请求合计 4096 个输出 ID 和对应的所选 logprob 与全程直接读的同输入对照逐位一致。C1、P512→O512 的 TPOT 中位数为 2.368 ms，静态直接读为 2.365 ms。[逐步评分驱动](bench_resident_scores.py) · [比较记录](resident_correctness.json)

服务只记录每种 placement 首次提交的日志。两卡第一次记录 `kv_direct` 均为启动预热的总长度 5，第一次记录 `kv_owner` 均为 1025。真实请求的起点由固定提示和选择条件确定。这组跨界评分覆盖每路 B1、直接读到 owner 的切换，B3 填充到 B4 和反向切换需要单独的配对评分。

P512→O8192、C8 的动态服务测得 TPOT 3.138 ms、末窗 ITL 3.386 ms、2541 token/s，与长请求主要采用 owner 图的行为一致。微基准的早期直读实现分别写 K、V，在总长度 2048 时曾测得 owner 略快。改用实际服务的单次 `store_cache` 后，同一 36 层双 D 对照中，B1×2048 的直接读/驻留为 735/794 µs，B4×512 为 775/874 µs。B4×384 为 856/858 µs，接近并列。阈值 1024 已验证真实跨界正确性。进一步确定最佳切点还需 B1 和 B4 在总长度 3072、4096 的配对数据。微基准在 owner 完成 ARM 后开始计时，服务时间包括控制与其余模型算子。[微基准](bench_owner_resident.py) · [两版微基准原始样本](gb200_resident_evidence.zip)

## 首 token 和同时运行的 prefill

同一服务的独立 TTFT 测量使用 32-token 输出。串行档为 6 个请求，并发 4 为 3 波共 12 个请求。下表仅列 TTFT 中位数，单位为 ms。

| 配置 | P128 / C1 | P128 / C4 | P8192 / C1 | P8192 / C4 |
| --- | ---: | ---: | ---: | ---: |
| 原生页 16 FA2 | 69.77 | 75.75 | 126.52 | 178.17 |
| 原生页 16 TRT | 69.77 | 71.98 | 125.50 | 157.79 |
| 驻留全 TRT，融合 Qwen3 | 66.01 | 69.80 | 123.49 | 138.62 |

另一组实验向 8 条长解码同时加入每秒 4 个、输入 4096 token 的后台请求。驻留全 TRT 未融合 Qwen3 的长请求 TPOT 中位数由 3.266 增至 3.434 ms，101 个后台请求全部在供给窗口内完成，后台 TTFT 中位数为 50.39 ms。混合本地 FA2 的对应 TPOT 由 3.407 增至 3.613 ms。该组工作负载测的是已有 P worker 同时承担 prefill 与 owner attention 的影响。[混合负载驱动](bench_mixed_pd.py) · [混合负载原始记录](gb200_resident_evidence.zip)

## 同输入生成与固定前缀

并发正确性检查使用种子 42。输入长度分别为 128、512、2049、8192，每种两个请求，每个请求贪心生成 24 token。出现首个不同 token 后，该请求的后续 logprob 不再对应同一前缀。绝对 logprob 容差预设为 0.08。

| 驻留配置与对照 | 相同 ID 位置 / 192 | 同前缀且选择相同 token 的最大 logprob 差 | 判定 |
| --- | ---: | ---: | --- |
| 驻留 FA2 页 1 / 原生 FA2 页 1 | 190 | 0.057017 | 输入 2049 的一个请求第 23 个生成 token 分歧 |
| 驻留 TRT、本地 FA2 页 16 / 原生 TRT 页 16 | 192 | 0.099450 | 超出 logprob 容差 |
| 驻留全 TRT 页 16 / 原生 TRT 页 16 | 192 | 0.097876 | 超出 logprob 容差 |
| 驻留全 TRT，融合 Qwen3 / 未融合的驻留全 TRT | 192 | 0 | 逐位相同 |

将上述分歧请求固定在 P0/D0 或 P1/D1，分别串行测试两种路径。第一种从原始 2049-token 提示出发，生成 24 token。第二种将基准前 21 个输出拼回提示，再生成 3 token，使原来出现分歧的位置成为新请求的第二个输出。每次还核对 P 返回的首个 token 与 D 返回的首个 token。随后在同一 decode replica 上执行九个不同的 8192-token 请求，共预留 73,728 个 token 槽，超过 65,536 的池容量，再运行同一组检查。

| 固定 P/D 配对的对照 | 原始提示 24 步 | 拼入前缀后 3 步 | 页池复用前后 |
| --- | --- | --- | --- |
| 驻留 FA2 / 原生 FA2，页 1 | 两个配对均为 ID、所选 logprob、top-4 逐位相同 | 原生在边界位置选择 4194。驻留的 4194 与 2038 logprob 均为 −0.9378883，选择了 2038 | 两个实现各自逐位稳定 |
| 驻留全 TRT / 原生 TRT，页 16 | 两个配对均为 ID、所选 logprob、top-4 逐位相同 | 两个配对均为 ID、所选 logprob、top-4 逐位相同 | 两个实现各自逐位稳定 |

流式长输出使用独立的种子 123。驻留全 TRT、融合 Qwen3 的驻留全 TRT，以及原生 TRT 的 8192、2048 两档各 16 个请求。逐一比较各实现的原始输出数组，合计 163,840 个 token 位置，所有 ID 完全相同。此项流式测量记录 ID 与时间戳。融合 Qwen3 的固定配对检查同样与原生 TRT 逐位相同，包括两个 rank 的全部 top-4 和选中 logprob。固定配对、并发检查与逐请求的长输出校验值收录在同一份数据文件中。[数值记录](resident_correctness.json) · [固定配对测试](bench_resident_correctness.py)

## 复现

从仓库根目录读取 `layered_kv_env.txt`。将 `gb200_resident.json` 复制为运行用的配置，设置新的 `socket_path`，将两种容量设为 65536。测全 TRT 时设 `"page_size": 16` 和 `"decode_attention": "resident_all_trt"`。混合方案同样使用页 16，将 `decode_attention` 设为 `resident`。驻留 FA2 采用 `resident` 与页 1。每轮使用单独的输出目录。[配置模板](gb200_resident.json)

Qwen3 专属融合另外设置 `"resident_qwen_qkv": true`。采集位置对照时，可将 `decode_attention` 设为 `direct_all_trt`。该配置仍使用 9:9:9:9 分层的真实页和同一 TRT 后端，36 层 attention 都在请求方 GPU 执行。

Qwen3-4B 的组合配置还开启 `prefill_prefix_attention=cutlass_runs`，用于包含已有前缀的 prefill 分块。上表的独立 decode 对照均采用固定的 512-token 新提示。[组合配置](gb200_resident_qwen3_4b.json)

```bash
source layered_kv_env.txt
python examples/runtime/layered_kv/launch.py --mode layered --config "$CFG" \
  --context-length 9216 --chunked-prefill-size 8192 --prefill-graph-max-tokens 8192
```

原生页 16 对照使用相同的容量和启动形状，另传 `--mode stock --stock-transfer-backend nixl --stock-match-layered-schedule`，并将 `--stock-decode-attention-backend` 设为 `flashinfer` 或 `trtllm_mha`。[启动入口](launch.py)

```bash
python examples/runtime/layered_kv/bench_pd.py --label "$LABEL" --output-dir "$RUN/check" \
  --generation-length 128 --generation-length 512 --generation-length 2049 --generation-length 8192 \
  --shape 128 32 1 --shape 512 32 8 --shape 8192 32 1 --shape 8192 32 4 \
  --num-prompts 12 --warmup-requests 4
python examples/runtime/layered_kv/bench_resident_correctness.py \
  --fixture "$STOCK/check/generation.json" --label "$LABEL" --output "$RUN/teacher.json"
python examples/runtime/layered_kv/bench_long_decode.py --label "$LABEL" --output "$RUN/speed" \
  --input-len 512 --shape 8 8192 --shape 8 2048 --concurrent-rounds 2
```

在基准服务上先生成结果，随后给 `bench_pd.py` 添加 `--reference "$STOCK/check/generation.json"` 比较并发生成，给固定配对测试添加 `--reference "$STOCK/teacher.json"` 比较 top-4。页表诊断单独启动服务，设置 `SGLANG_DEBUG_FLASHINFER_PAGE_LAYOUT_DIR` 为新目录，FA2 在 B4 的平均长度首次达到 7680 时导出物理槽号、计划、地址低位和时钟读数。导出的记录可在同一张卡上重放，比较相同逻辑 K/V 下的真实顺序、紧凑顺序、随机顺序以及 K/V 地址偏移。[页表快照](../../../python/sglang/srt/mem_cache/layered_kv/page_layout_probe.py) · [同卡重放](bench_page_layout.py)

## 研究定位与证据边界

Weaver 已在多模型服务中将新 token 的 Q/K/V 发到另一张 GPU，其 §4.1 描述了任务计数、完成计数及 GPU 轮询。Infinite-LLM 的 DistAttention 沿序列分割 KV，把查询送往持有相应片段的实例并汇总局部计算结果。这些工作构成了远端 attention 与 GPU 发布协议的直接先例。[Weaver，USENIX ATC 2025，§4.1](https://www.usenix.org/system/files/atc25-gao.pdf) · [Infinite-LLM，§4](https://arxiv.org/pdf/2401.02669)

本实现支持检验的系统命题是，在单机 PD 分离服务中先确定每层唯一的物理 owner，并允许 P 使用 D 的最终槽租约，可以让同一份 KV 服务两种执行位置。D 模型图与 owner worker 的子图独立捕获、按步重放，用真实动态页表和 GPU 票据联系。位置切换沿用同一精度和同一算子，Qwen3 的融合准备进一步减少当前行写入和发布开销。位置消融固定了页大小、数值算子、QKV 处理和请求，直接测到了末窗 9.901→3.393 ms 的差异。[D 图的选择与提交](../../../python/sglang/srt/model_executor/runner/decode_cuda_graph_runner.py) · [模型入口](../../../python/sglang/srt/models/qwen3.py) · [attention 后端](../../../python/sglang/srt/layers/attention/flashinfer_backend.py)

这组数据覆盖一个模型、一台四卡超节点、指定的 batch 和序列长度。融合路径的 8192-token TPOT 比匹配页 16 的原生 FA2 低约 1.0%，比原生 TRT 高约 16.4%。并发短 fixture 的 0.08 logprob 容差仍有失败。多个独立冷启动、跨模型与跨节点性能、全部负载的最优放置属于后续验证范围，会议录用取决于独立评审。GPU 0 后续被驱动标记为需要重置，本轮停派新 GPU 工作。resident 页 1 的真实晚期页序与地址相位扫描尚未完成。GPU-scope CTA 内部计数有单核可见性和时延证据，此次服务数据采用原 system-scope 计数。权重预取、CE 及其他预取微板均未计入正式路径。[独立算子结果和实验范围](gb200_owner_attention.md)

完整归档内有 8 种服务的配置、逐请求时间/ID、控制面的带行号日志、原始 GPU trace、物理页测试、页表快照与 15 个分档微基准结果。`manifest.json` 给出原始路径和每项 SHA-256。`runs/verified-direct-handoff/abort-config.json` 对应共用租约层的页 1 fused 取消测试。最终全 TRT 版本在此报告中的回收证据来自正式服务的固定配对测试。最终组合配置新增的 `cutlass_runs` 在单独的 prefill 测试中验证，此处长输出数字来自各配置随附的实际运行文件。[完整证据包](gb200_resident_evidence.zip) · [共享租约复核](runtime_correctness.md)

## 归档后的兼容性复核

设备故障后完成了三项定点修正，其验证方式为 CPU 回归。resident 请求方在可选元数据 glue graph 命中同一批桶时，仍为当前步生成 host 计划，再重放原 FULL 模型图。FA2 tensor-core 要求仅适用于发布该 FA2 计划的页 1 decode 请求方。对于 layered 权威 KV，如果 CUDA `store_cache` 无法加载，会在写入任何槽前报错，以保护预留的零槽。非 layered 池沿用其既有 fallback。这三项合计通过两个完整 CPU 测试模块的 32 项测试及 6 个子测试；表内 GPU 数字采自修正前已完成的运行。[计划与模型回放的 CPU 回归](../../../test/registered/unit/model_executor/runner/test_decode_cuda_graph_runner.py) · [后端与零槽的 CPU 回归](../../../test/registered/unit/disaggregation/test_layered_pd_metadata.py)
