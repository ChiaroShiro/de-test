# 分层 KV 的地址、交接与注意力验证

在四张 GB200 上，broker 为每层做一次独立的 CUDA 分配。兼容的 `prefill_handoff="copy"` 按 P0、P1、D0、D1 划分，每个 replica 先存连续的 K，再存连续的 V，平面维度为 `[slots, KV heads, head dimension]`。交接将有效 token 从 P 页复制到 D 页。新增的 `prefill_handoff="direct"` 仅分配最终的 D0、D1 两段，各占 K 平面和 V 平面的连续区间。P 保留自己的调度页号，使用 D 预留的实际页号写入这一次分配。两种 handoff 均沿用配置的同一组层 owner。Direct 和 fused decode 都把新 token 写回该层的 owner。 [分配](../../../python/sglang/srt/mem_cache/layered_kv/service.py) · [映射](../../../python/sglang/srt/mem_cache/layered_kv/client.py) · [FlashInfer 入口](../../../python/sglang/srt/layers/attention/flashinfer_backend.py)

## 已修复的问题

| 触发条件 | 原行为 | 当前保证 |
| --- | --- | --- |
| 最后一批只占半页 | 发送端按整页展开索引，可用 P 页尾的旧数据覆盖 D 的未发布槽位 | 按调度器传入的实际 token 数截断，只复制有效行 |
| 交接在另一条 CUDA stream 上提交 | 同步发送 stream 可以等到复制完成，先前缺少对 prefill 最后一次写回的显式依赖 | P 在全层写回后记录 event。发送 stream 等该 event，完成复制后再向 D 发布状态 |
| 辅助元数据帧长度错误，随后到达成功帧 | 控制线程拒收坏帧后仍可把请求推进到成功 | 先验证所有行，再写入当前请求的辅助槽位。缺少完整元数据时将请求标为失败 |
| 启动脚本轮询 P/D readiness | `/health` 在检查一次生成结果前先等待 1 秒，旧脚本的读取超时也为 1 秒。8K 用例中，已完成 warmup 的服务仍收到重复健康请求 | 启动器改为读取 P/D 的 `/ready` 和 router 的 `/readiness`，单次读取超时为 3 秒 |

传输管理器从实际 P/D 队列取得当前 replica 的 pool。Decode 图在主机端每次重放前检查 broker 连接。启用调度重叠时，SGLang 的调度 stream 等整个前向的共享读取完成，防止请求表或待接收的 KV 页在旧前向仍访问时复用。 [交接复制](../../../python/sglang/srt/mem_cache/layered_kv/pool.py) · [PD 状态机](../../../python/sglang/srt/disaggregation/layered/conn.py) · [图重放](../../../python/sglang/srt/layers/attention/flashinfer_backend.py) · [启动器](launch.py)

## 已运行的回归

- **分配与地址**。在 broker 端对各层的原始分配调用 `cudaPointerGetAttributes`，验证物理 owner 顺序为 GPU 3、0、2、1。每个 worker 再逐段检查四个 replica 的 K、V 指针、跨度和连续性，所有区段恰好覆盖该层的完整分配。对 IPC 导入别名查询 CUDA 属性可得到导入设备，物理归属检查须在 exporter 的原始分配上进行。另一次四卡实验让两个 D replica 分别在 compute 和 owner CUDA 上下文打开同一分配，经两个方向的写入和读回确认 K、V 别名到正确的 replica 区段。 [四卡回归](../../../test/manual/kv_transfer/check_layered_pd_handoff.py)
- **跨进程交接**。P0 发给 D1，P1 发给 D0。page size 为 4，P 的页号 `[4, 1]` 映到 D 的 `[3, 2]`，两次分别发送 4 和 2 行。生产端和发送端使用不同的 stream。四层的 K、V 与源数据逐位相同，最后一页的两个哨兵保持原值，随后 decode 正确改写第一个空位。 [四卡回归](../../../test/manual/kv_transfer/check_layered_pd_handoff.py)
- **旧 staged 路径**。保留全层 TMA 预取、FlashInfer 计算和新行写回，四卡交接检查通过。D0、D1 相对 FP32 的最大绝对误差分别为 0.00686884 和 0.00734496。这与同样输入的 eager direct 测量结果一致。 [四卡回归](../../../test/manual/kv_transfer/check_layered_pd_handoff.py)
- **Direct 的图回放**。在同一个 batch size 为 2 的 CUDA 图中更换请求行、乱序 token 槽位和序列长度，依次重放 `(193, 1)`、`(129, 255)`、`(3, 17)`，覆盖一个 padding 请求。每层的真实 FlashInfer 输出与输入 BF16 张量对应的 FP32 attention 逐项对照。D0 与 D1 的最大绝对误差分别为 0.00709105 和 0.00769234，保留的 padding 槽位保持原值。该次运行的首个 P chunk 直接写 owner，第二个 chunk 只预取已有的 4-token prefix。 [图回放用例](../../../test/manual/kv_transfer/check_layered_pd_handoff.py)
- **融合算子的图回放**。同一组四卡 PD 交接、乱序槽位、不同长度和 padding 用例中，v2 的 `fused_all` 和 `fused` 在 D0、D1 上相对 FP32 的最大绝对误差均为 0.00709105 和 0.00769234。v1 也通过，两种模式的最大误差分别为 0.00793266 和 0.00769234。本组运行包含设备上的生产者写入、跨进程可见性、最新 token 的写后读、图捕获和重放。 [图回放用例](../../../test/manual/kv_transfer/check_layered_pd_handoff.py) · [逐副本 trace 与误差](gb200_correctness.zip)
- **Owner 上的图回放**。相同的四卡、相同的输入和页表，换成 owner GPU 运行 FlashInfer。D0 与 D1 相对 FP32 的最大绝对误差分别为 0.00709105 和 0.00793266。每个远端 owner 使用独立 CUDA stream 和 FlashInfer 浮点工作区，最后将完成事件交给解码 stream 再继续下一层。Qwen3-4B 的 workspace 为每个选中的远端 owner 512 MiB。四卡均匀放层时，全远端模式的每个 D replica 需要 1.5 GiB 额外工作区，配对模式需要 512 MiB。 [Owner 执行路径](../../../python/sglang/srt/mem_cache/layered_kv/owner_flashinfer.py) · [图回放用例](../../../test/manual/kv_transfer/check_layered_pd_handoff.py)
- **传输控制**。CPU 回归覆盖末行长度错误、过期辅助槽位、逻辑与物理槽号不同的写入，以及只提交部分 prompt 时提前声明成功。验证坏帧无法部分修改已分配的行，P 只更新 D 预留位置，传输必须覆盖全部有效 token 才能提交。四个用例均通过。 [状态机与写入回归](../../../test/registered/unit/disaggregation/test_layered_pd_metadata.py)

### Prefill 直接写入最终页

Prefill 在 bootstrap 确认后，以请求 ID 关联 D 已预留的槽序列。P 的一次 FlashInfer 元数据准备拼接本批实际写入的槽号，chunk 续段的 paged attention 从目标 D 已提交的 prefix 行读取。新行先写入同一层 owner 的最终位置。最后一层记录 CUDA event，完成后发送 AUX 和成功通知。取消与页复用共用请求租约。若某批已规划或其 GPU 写入尚在执行，P 会在写入完成后向 D 确认归还，D 的其他请求随后可以分配这些页。P 侧完整历史 staging 与 P 侧权威 KV 分区均为零。对 Qwen3-4B BF16、两角色容量分别为 65,536 个 token、均衡放层，broker 每卡权威 KV 从约 9 GiB 降至约 4.5 GiB。 [页租约](../../../python/sglang/srt/mem_cache/layered_kv/handoff.py) · [实际 KV 写入](../../../python/sglang/srt/mem_cache/layered_kv/pool.py) · [PD 通知与归还](../../../python/sglang/srt/disaggregation/layered/conn.py)

四卡回归故意使用不同 P/D 槽号，并在同一次 P forward 写两路 D、再取消和复用同一物理页。最终混合 fused graph 的 D0、D1 相对 FP32 的最大绝对误差分别为 0.00709105 和 0.00769234。另用真实服务在 P0→D1 上中断 8192-token 请求，清空已完成的可回收状态后复用同一个 bootstrap room，下一请求的 12 个输出 token 与对应 logprob 均与中断前对照完全一致。改变 room、连续运行及重置分配器的额外控制中，7 个完整请求也得到相同的输出。修复前曾误把 P 调度槽传给实际 KV 写入函数，其 TTFT 与 profile 已撤回。 [四卡回归](../../../test/manual/kv_transfer/check_layered_pd_handoff.py) · [HTTP 中断和复用](../../../test/manual/kv_transfer/check_layered_pd_abort.py)

当分配器页长为 16 时，PD 报文传实际物理页号。标准 FlashInfer prefill wrapper 仍按算子页长 1 规划，因此 P 在请求注册时将物理页展开到 token 槽，并加上 D replica 在层内的位置。四卡用真实 `PagedTokenToKVPoolAllocator` 分配乱序页 3、2，传输页 3 的 16 行及页 2 的前两行，D 通过 `alloc_decode` 顺延到第 34 行。包括两路 D 交叉写入、末页哨兵、取消及图回放在内的回归通过，D0 和 D1 相对 FP32 的最大绝对误差分别为 0.00389886 和 0.00567865。该回归使用 mixed fused decode。 [物理页与注意力验证](../../../test/manual/kv_transfer/check_layered_pd_handoff.py) · [FlashInfer 的页表规划](../../../python/sglang/srt/layers/attention/flashinfer_backend.py)

Qwen3-4B 的端到端样本还包含 2601-token 的跨 chunk 输入。Prefix-only 在这组对照中匹配全部 192 个贪心输出 token，最大 token logprob 差为 0.063377。该指标衡量整次服务运行，仍需单独实验才能将偏差归因到具体算子或批调度。各模式的实测范围和吞吐见主报告。 [Qwen3-4B 端到端结果](gb200_results.md)

### 实际执行的 kernel

另取长度为 `(129, 255)` 的一轮 B=2 CUDA 图重放，使用 CUPTI 记录每个解码进程实际提交的 kernel 名称、设备和运行次序。表中为四层的 attention 主 kernel，省略独立的 split softmax 合并。F 表示 `sglang::peer_decode::decode`，FI 表示 FlashInfer paged decode。各列的物理 KV owner 已从 broker 的原始 CUDA 分配独立验证。 [CUPTI 路由检查](../../../test/manual/kv_transfer/check_layered_pd_handoff.py)

| 模式 | 运算卡 | 第 0 层 (owner 3) | 第 1 层 (owner 0) | 第 2 层 (owner 2) | 第 3 层 (owner 1) |
| --- | ---: | --- | --- | --- | --- |
| fused_all | GPU 2 | F | F | F | F |
| fused_all | GPU 3 | F | F | F | F |
| fused | GPU 2 | F | F | FI | F |
| fused | GPU 3 | FI | F | F | F |

Qwen3-4B 的真实 PD 服务分别以 v1、v2 的 `fused` 路由采集了两个 decode 进程的 trace。每一版都在每卡记录了 12 次完整的 36 层 forward，每次均有 27 个自定义 attention 主核和 9 个 FlashInfer 主核。按版本统计，两个进程各有 324 次自定义、108 次 FlashInfer 调用，CUPTI 记录的执行设备分别始终是 GPU 2 和 GPU 3。本地层分别为层号模 4 等于 2 或 3 的层，与 broker 的循环放置一致。归档包含小型四卡实验的 Chrome trace、整服务中逐次 attention 主核的实际 launch 记录，以及原始 trace 的 SHA-256。 [证据归档](gb200_correctness.zip) · [整服务实验](gb200_results.md)

### 逐 token 的数值偏差

v1 与相同图、调度和 prefix 设置的 direct 相比，192 个贪心 token 均相同，其中一个位置超过预设 logprob 绝对容差 0.08。第一个 128-token 输入的第 14 步（从零计数）均预测 token 2038，v1 的 logprob 为 −0.682304，direct 为 −0.572266，差为 0.110038。Stock 默认设置在同一位置的 logprob 为 −0.678721。v2 重跑相同 192 个 token 全部匹配，最大 logprob 差为 0.073928，通过相同的 0.08 门槛。8K 长输入的并发与串行结果在主报告单列。 [端到端对照](gb200_results.md)

针对该位置另做固定输入实验。用本地 Qwen3-4B BF16 权重，在 Transformers 中固定 batch size 为 1，复用同一份 141-token 前缀缓存，用记录的第 142 个 token 前向。先将每层的同一组 Q/K/V 同时传给 FlashInfer、自定义算子和 FP32 参考。参考使用时间顺序的 K/V，两个被测算子读取相同的打散槽位，K、V 从槽位读回后都逐位匹配。下表取 36 层中各指标的最大值。 [逐层对照程序](../../../test/manual/kv_transfer/check_layered_qwen_logprob.py)

| 同输入 attention | 相对 FP32 的最大绝对误差 | 相对 FP32 的最大相对 RMS | 长度提示从 142 改为 4096 的最大绝对变化 |
| --- | ---: | ---: | ---: |
| FlashInfer | 0.05573 | 0.002485 | — |
| 自定义 v1 | 0.01506 | 0.001896 | 0.0078125 |
| 自定义 v2 | 0.01506 | 0.001812 | 0 |

再分别将两种 DP 放层路由的 attention 输出送回模型，让残差、MLP 与下游所有层传播各自的舍入结果。所有路由仍预测 2038。相对全 FlashInfer，单步最终 logprob 的最大绝对差为 v1 的 0.029532 和 v2 的 0.030591。以 v2 的 D0 路由为例，目标 logit 减少 0.125，log-sum-exp 减少 0.094410，logprob 随之减少 0.030591。另从同一份 128-token prompt KV 开始，将记录的 token 顺序喂入 14 个 decode 步，让每种路由累积自己的 KV。两种 DP 放层路由相对 direct 的最大差分别为 v1 的 0.024868 和 v2 的 0.029076，最终 top token 仍一致。两种受控 B1 实验均未复现实际并发服务的 0.110038，完整来源仍未定位。 [逐层与预测对照](../../../test/manual/kv_transfer/check_layered_qwen_logprob.py) · [输入与四份数值结果](gb200_correctness.zip)

对 8191-token prompt 的第 4 步固定输入重放，各路由均预测 token 17，36 层中 v2 相对 FP32 的最大相对 RMS 为 0.001822（FlashInfer 为 0.002938），两种混合路由相对 direct 的 logprob 差为 −0.076753、+0.022557，完整并发 PD 仍以实测绝对差 0.089180 判为超限。 [8K 固定输入与逐层结果](gb200_correctness.zip)

### 复现命令

两份早期 GB200 对照配置分别选择 direct decode 和 fused decode，均保留了 P→D 的按页复制。严格只存一份 KV 的研究配置使用 `prefill_handoff="direct"`，P 以 BREAKABLE 图将新行写入最终页，D 以 FULL 图执行。默认轮转放层使四张卡各自拥有九层。 [早期 direct decode 对照](gb200.json) · [早期 fused decode 对照](gb200_fused.json) · [最终页直写配置](gb200_direct_handoff.json)

以下命令让 8192-token prompt 在一个 prefill chunk 中完成，并为该形状捕获 P 图。请求超过 chunk 预算时，P 仍按页从最终 owner 读取先前 chunk 的 prefix。 [图和分块对照](gb200_phase_profile.md)

```bash
source layered_kv_env.txt
python examples/runtime/layered_kv/launch.py \
  --config examples/runtime/layered_kv/gb200_direct_handoff.json \
  --context-length 9216 --chunked-prefill-size 8192 --prefill-graph-max-tokens 8192
```

下列回归在仓库根目录执行。四卡脚本使用临时 Unix socket，启动一个 broker 和四个独立 worker。

```bash
source layered_kv_env.txt
python test/registered/unit/disaggregation/test_layered_pd_metadata.py
python test/manual/kv_transfer/check_layered_pd_handoff.py --decode-attention staged
python test/manual/kv_transfer/check_layered_pd_handoff.py --decode-attention direct
python test/manual/kv_transfer/check_layered_pd_handoff.py --decode-attention direct --check-owner-views
python test/manual/kv_transfer/check_layered_pd_handoff.py \
  --decode-attention direct --cuda-graph --prefill-prefix-only
python test/manual/kv_transfer/check_layered_pd_handoff.py \
  --decode-attention owner --cuda-graph --prefill-prefix-only --check-owner-views
python test/manual/kv_transfer/check_layered_pd_handoff.py \
  --decode-attention fused_all --cuda-graph --prefill-prefix-only --profile-dir /tmp/pd-fused-all
python test/manual/kv_transfer/check_layered_pd_handoff.py \
  --decode-attention fused --cuda-graph --prefill-prefix-only --profile-dir /tmp/pd-fused
python test/manual/kv_transfer/check_layered_pd_handoff.py \
  --direct-handoff --page-size 16 --decode-attention fused --cuda-graph
```

复现固定 token 的 v2 对照时，从归档取出 `teacher/generation-case.json`，在同一个已安装 Qwen3-4B 的环境中执行以下命令。追加 `--incremental` 可重放从原 prompt 开始的所有 decode 步。

```bash
python test/manual/kv_transfer/check_layered_qwen_logprob.py \
  --generation teacher/generation-case.json --output /tmp/teacher-v2.json
```
