# GB200 物理 owner 端 attention

两个 decode replica 同时运行时，把远端层的 attention 放到该 owner **已经运行 P 或 D 的进程**中。每张卡共享原有 CUDA 执行上下文，来自两个 decode replica 的任务各用一条独立流。每路 D 每步预先提交该 owner 的全部层，逐层用 GPU 门铃传递最新 Q 和完成状态。默认 36 层仍按 9/9/9/9 放置，每路 D 执行 9 个本地层、提交 27 个远端层。历史 K/V 只保存在物理 owner。模型执行、控制协议和算子有独立入口。 [运行时控制面](../../../python/sglang/srt/mem_cache/layered_kv/resident_service.py) · [owner 图与 IPC 激活区](../../../python/sglang/srt/mem_cache/layered_kv/owner_resident.py) · [CUDA 门铃](../../../python/sglang/kernels/jit/csrc/communication/owner_mailbox.cuh)

每个 D 每步发布一次真正的请求元数据。FA2 路径使用 D 已生成的 15 个整数的调度描述、物理槽位、indptr、拆分/合并表与有效 CTA 掩码，owner 可以把这些元数据复制到本地并跨九层复用。TRTLLM-Gen 路径使用真实对齐的 16-token 物理页，从请求表取得页号和真实序列长度，owner 读取 NHD 缓存的四维视图。新 token 的 K/V 仍写入原槽位。一个请求对应一个 CTA，完成新行写入及 Q 发布后用 system-scope acquire/release 通知 owner。owner 直接把注意力输出写到 D 的激活区，再回应完成序号。服务端等待有设备超时。

WEAVER 已使用共享 GPU 内存、任务计数器和 completion 通知，把 attention 交给其他执行单元。本文测量的交接发生在已有的四个 SGLang P/D worker 之间，各 D 的九个 owner 层一次预提交；同卡的两个 D 通道各自保持独立计划和流。[WEAVER §4](https://www.usenix.org/system/files/atc25-gao.pdf)

### 四个进程、两个同时解码的对照

每路 D 的 batch 为 4，序列长度为 8192，BF16、32 个 Q 头、8 个 KV 头、每头 128 维。输入和权威 K/V 用相同种子生成，物理页随机打散。每步包含 36 层的最新 KV 写入、注意力、输出快照和相关的 GPU 交接，两个 D 同时启动。CUDA event 计时排除了每步主机发送控制消息的耗时。模型 GEMM、prefill 和在线调度未在这组微基准中执行。全本地方案单独启动，每个 D 在本卡分配自己的权威 K/V。表中为各 D 七个样本的中位数，单位为毫秒。[参数、样本与逐 GPU CUPTI 计数](gb200_owner_attention.json)

| 物理页 | 窗口 | D0 | D1 |
| --- | --- | ---: | ---: |
| 1 | 本地 FA2，预置等长页表 | 1.534 | 1.531 |
| 1 | D 直接读远端，真实 FA2 计划 | 9.566 | 9.573 |
| 1 | Owner FA2，读取 D 上的计划 | 3.028 | 3.000 |
| 1 | Owner FA2，元数据每步复制一次到 owner | 2.281 | 2.265 |
| 1 | 上项加合并最新 KV 写入与 Q 发布 | **2.009** | **2.018** |
| 16 | D 直接读远端，真实 FA2 计划 | 8.899 | 8.913 |
| 16 | Owner FA2，元数据本地化及合并写入 | 2.071 | 2.081 |
| 16 | Owner TRTLLM-Gen，真实页表及合并写入 | **1.530** | **1.536** |
| 16 | 本地 TRTLLM-Gen，真实页表 | **1.190** | **1.190** |

在 page-16 的同一份输入上，owner FA2 与直接 FA2 的全部 36 层 BF16 输出逐位相同。TRTLLM-Gen 与 FP32 参考的最大绝对差分别为 0.000362 和 0.000357。另一个 batch=3、上限为 257 的图逐次改变物理页顺序与序列长度，覆盖单 token 和尾部不满一页的情况；两个 D 的 TRTLLM-Gen 最大绝对差为 0.001774、0.002194。所有这些用例也核对了新写入的权威 K/V 行。逐层结果来自合成模型输入。[微基准脚本](bench_owner_resident.py) · [原始样本](gb200_owner_attention.json)

上述历史微基准在普通 direct 和本地层各用一次 `index_copy_` 写 K 和 V。复测与实际服务相同的发布开销时可启用 `--native-store`，由一次 SGLang `store_cache` 同时写两面。远端 `--combine-append` 始终把权威 K/V 写入和 Q 发布合为一次启动。

为隔离 TRTLLM-Gen 的放置差异，另一个四层用例在两路 D 上使用完全相同的查询、最新 K/V、物理页和上下文上限 8191。输入 Q/K/V 是带步长的联合投影视图。图内多次改变页序和序列长度后，直接远端读和 owner 本地读得到的全部 BF16 输出逐位相同，两路对 FP32 的最大绝对差分别为 0.000377 和 0.000335。[同输入对照记录](gb200_owner_attention.json)

原生 TRTLLM-Gen 对真正零长度的输入曾返回非零值。页表发布核把空请求映射到保留页 0 的第一个零 V 向量，并向内核传长度 1，使数学结果等于零。原生和融合的 KV store 均跳过保留槽。修正后的双 D 测试核对保留槽从未被修改，以及空请求和有效请求的输出均与 FP32 数学参考一致；owner 和直接执行的 BF16 结果逐位相同。[零长度回放记录](gb200_owner_attention.json)

### 交接及内存读取的消融

- 固定动态 FA2 前端，复制元数据到 owner 的配对测量为 D0 的 2.885 → 2.281 ms，D1 的 2.914 → 2.265 ms。独立一步 CUPTI 中，两张专职 prefill GPU 上的 owner FA2 main kernel 中位数从约 58.8 µs 降到 33.3 µs。完成门铃另需约 3–4 µs。请求者的等待区间包含真正的远端 attention 和排队，各流累计时长存在重叠。[原始样本](gb200_owner_attention.json)
- 预先把合成 Q 产生在按层固定的 IPC 激活区后，page-1 窗口为 1.939/1.949 ms。此项测量不包含改造模型 Q 投影或 RoPE 的代价。独立硬件 stream-memop 交接测试为 2.405/2.373 ms；这项测试依赖外部进程看门狗，服务仍采用带设备超时的门铃。[原始样本](gb200_owner_attention.json)
- 在同一个 owner 上连续运行八个超出 L2 容量的 FA2 层，额外挂一条仅等待的 CUDA 流。每层耗时中位数为无等待 33.12 µs、轮询本地标志 34.13 µs、轮询对端标志 34.44 µs、较长退避 34.96 µs、同时轮询本地与对端 35.40 µs、对端硬件 memop 34.36 µs。另一组固定页表只切换本卡分配方式，PyTorch 和原生 cudaMalloc 均为 33.06 µs，另一进程在同卡分配并通过 CUDA IPC 导入为 35.67 µs。原始输出记录了 NVML 样本数量，短采样不支持对功率的长期归因。[等待与 IPC 对照](bench_owner_wait_interference.py) · [原始样本](gb200_owner_attention.json)
- 单卡真实物理分页的 append 与 FA2、XQA、TRTLLM-Gen 也作了独立对照。page-1 NHD FA2 为 48.01 µs/层，page-16 NHD FA2 为 46.30 µs，page-16 NHD TRTLLM-Gen 为 39.30 µs。page-32 HND 的对应值为 45.27 和 38.91 µs。XQA 使用自己的首次清零工作区后，page-16 HND 通过 FP32 对照，为 51.07 µs/层。原始数据保留了修正工作区复用前的失败记录。[本地物理页基准](bench_owner_paged_local.py) · [原始样本](gb200_owner_attention.json)

### Qwen3 的 Q/K 处理与权威 KV 发布

以 Qwen3-4B 第 13 层的 BF16 投影权重和 Q/K RMSNorm 权重对合成输入运行真实投影，比较相同 QKV 上的 CUDA 图。单个 kernel 完成 RMSNorm、NeoX RoPE、K/V 写入及可选的 Q 完成门铃。它复用原生 RMSNorm 的规约，并在 RoPE 之前保留 BF16 舍入。位置包括 0、127、8191 和模型最大位置。B1、B4、B16 的 Q、权威 K 和 V 均与分别调用原生算子得到的 BF16 张量逐位相同。两图包含同样的 QKV 输入复原，保证对照的原地变换从相同数据开始。耗时为每次的微秒。[CUDA 实现](../../../python/sglang/kernels/jit/csrc/communication/owner_qwen_qkv.cuh) · [微基准](bench_owner_qwen_qkv.py)

| 使用位置和算子 | B1 | B4 | B16 |
| --- | ---: | ---: | ---: |
| 远端 owner，原生 norm、RoPE、合并写入与 Q 门铃 | 7.30 | 9.86 | 10.11 |
| 远端 owner，单核 | 6.40 | 6.40 | 7.43 |
| 本地 owner，原生 norm、RoPE 和普通 KV store | 4.27 | 4.74 | 4.99 |
| 本地 owner，单核、无需门铃 | 2.82 | 3.07 | 3.33 |

另一次测试只改变单张 D 上各 CTA 之间的计数范围。各 CTA 向同一个 32 位字执行 acquire-release RMW，最后一个 CTA 通过 system-scope release 发布 Q；对端仍以 system-scope acquire 接收。计数从 system-scope 改为 GPU-scope 后，B1/B4/B16 分别为 4.74/5.00/5.15 µs，对照为 6.40/6.40/7.43 µs。两个版本都在 owner 端提前排好等待，在 acquire 之后直接以该 owner 的上下文逐位读取 Q、已发布 K/V 并返回确认。这个推理依赖所有计数操作都属于同一张 GPU、同一 kernel 和同一内存同步域，外部票据仍保持系统范围。[作用域与因果关系](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#memory-model-relations) · [逐位与计时记录](gb200_owner_attention.json)

### 等待 attention 时预取本地权重

另一个八层窗口在 D 发布 Q 之后、获取 O 之前发出 `cp.async.bulk.prefetch.L2.global` 提示。预取对象是 D 上已有的 20 MiB 输出投影权重，以及 Qwen3-4B packed gate/up 矩阵中各占预算一半的连续范围；没有复制任何权重或 KV。窗口使用 checkpoint 中八套不同的权重，并执行 O 投影、RMSNorm、真实双 GEMM SwiGLU 和 down 投影。两路 D 的 batch 各为 4，序列长度为 8192，使用 page-16 owner TRTLLM-Gen。所有模式最终的 BF16 hidden state 逐位相同。[实验代码](bench_owner_weight_prefetch.py) · [硬件指令定义](https://docs.nvidia.com/cuda/parallel-thread-execution/#data-movement-and-conversion-instructions-cp-async-bulk-prefetch)

第一轮十五组配对测量，八层的 D0/D1 中位数分别为 751.26/756.45 µs。提前提示 W_o 加 40 MiB gate/up 后为 742.08/745.76 µs；等待 O 已经完成后才发同量提示，则为 776.86/781.09 µs。只提示 W_o 或加 16 MiB 均未给出稳定优势。两路 D 各有 9/15 轮的 `before-40` 快于同轮对照，尚不足以单凭第一轮数据推断真实服务会获益。[各轮原始样本](gb200_owner_attention.json)

独立重跑时，每个模式测 36 次。D0/D1 的对照为 759.34/761.52 µs，等待期间预取为 744.75/749.70 µs；同轮耗时配对后，分别有 24/36 和 26/36 次缩短，差值中位数为 11.28/13.38 µs。回复已到后才发提示为 775.47/772.40 µs。额外的 CUPTI trace 中，每个 D 各有六个远端层：等待期间预取后，O 投影中位数从 6.35/6.46 降至 5.12/5.14 µs，gate/up 从 18.53/18.34 降至 17.49/17.58 µs，预取 kernel 自身为 3.89/3.94 µs。这是每个模型输入窗口约 1.5–1.9% 的实测，本文没有缓存命中率或实际搬入 L2 的字节计数。[配对复测与各层 CUPTI 汇总](gb200_owner_attention.json)

### Owner 提前读取下一层的权威 KV

在同一块 owner GPU 上，对它之后负责的层发出硬件 L2 预取提示。输入是该 GPU 自己分配的权威指针和已发布的物理页表。每个 page-16 K 或 V 平面有 32 KiB，提示按请求轮流遍历最早的完整历史页，跳过本步仍需 append 的最后一页。除天然 L2 外没有 KV 副本。源码只向 `cp.async.bulk.prefetch.L2.global` 提供源地址和字节数，SM100a 反汇编为 `UBLKPF.L2`，没有 HBM 输出。[页预取 kernel](../../../python/sglang/kernels/jit/csrc/kvcache/owner_page_prefetch.cuh)

每个 D 执行十二层，使用不同层的 checkpoint 权重，两个 D 同时运行 B4×8192。每个物理 owner 负责三层，前两次回复后可提前提示接下来的一层。按 KV 合计 64 MiB 时，每个 D 每步共有六个可提前提示的远端层，合计提示 384 MiB；硬件自由选择实际填入 L2 的缓存线。本机报告的 L2 容量为 135,528,448 字节。两个 D 在同一 owner 上并行时访问各自不同的 KV 区，D 卡还执行本身的模型运算。

| 提示时机与范围 | 双 D 联合窗口中位数，µs | 同轮快于未预取的次数 |
| --- | ---: | ---: |
| 无提示 | 1144.70 | — |
| 上一次回复之后，K 32 MiB | 1176.54 | 4/15 |
| 上一次回复之后，KV 共 32 MiB | 1166.14 | 5/15 |
| 上一次回复之后，KV 共 64 MiB | 1158.75 | 4/15 |
| 前一远端层开始后，K 32 MiB | 1182.37 | 4/15 |
| 前一远端层开始后，KV 共 64 MiB | 1182.18 | 5/15 |
| 本层 Q 到达后，KV 共 64 MiB | 1256.93 | 0/15 |

“前一远端层”按本步匹配代号等待，若紧邻层在 D 本卡执行，则取再前一个远端层的代号。联合窗口使用同机单调钟记录两个 D 的提交时间，以各自 CUDA event 的执行时长计算跨度。上述各状态的最终 BF16 输出逐位一致。[原始样本](gb200_owner_attention.json)

第二次将提示仅放在 P0 和 P1，做三十轮配对。双 D 联合跨度中位数为对照 1127.6 µs，上次回复后提示 K 16 MiB 为 1134.8 µs、KV 32 MiB 为 1134.8 µs、KV 64 MiB 为 1142.9 µs。靠前一远端层提示 K 16 MiB 为 1130.4 µs，14/30 轮快于对照。CUPTI 中，回复后发出的提示距离后续 attention 约 330–345 µs，按前序层触发后缩短至约 81–142 µs。多个模式的首层 attention 未收到提示，其耗时也随两路 D 的相位变化。上述全链路数据没有支持在实际服务中启用 owner KV 提示。[P 所在卡复测与 CUPTI](gb200_owner_attention.json)

### 未完成的投影迁移实验

另一个独立脚本尝试在 D 上传输归一化后的 hidden state，在物理 owner 上计算 Q/K/V 投影和 attention，并可选择在 owner 做输出投影。首轮四层 smoke 在两个 decode worker 的 CUDA event 同步处报 `CUDA_ERROR_LAUNCH_FAILED`（719）；失败前没有输出已验证的数值或延迟，也未定位到具体的 CUDA 指令。随后 GPU 0 的 NVML recovery action 显示需要 reset。这个结果无法区分硬件事件、设备等待超时与实验代码的错误。该脚本没有接入 SGLang 的服务路径。[独立实验脚本](bench_owner_projected_attention.py)

### 复现 36 层板

在项目根目录运行。两个命令使用独立的 GPU 进程组。

```bash
source layered_kv_env.txt
python examples/runtime/layered_kv/bench_owner_resident.py \
  --layers 36 --batch 4 --length 8192 --page-size 16 --shuffle --combine-append \
  --modes direct-plan resident-planlocal resident-trt \
  --output /tmp/sglang-layered-kv-operator/owner-trt-long.json
python examples/runtime/layered_kv/bench_owner_resident.py \
  --layers 36 --batch 4 --length 8192 --page-size 16 --shuffle \
  --modes local-trt --output /tmp/sglang-layered-kv-operator/owner-trt-long-local.json
```
