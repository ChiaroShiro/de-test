# 四卡 GB200 投影迁移实验故障复盘

2026 年 11 月 30 日北京时间 04:54，我在四张 GB200 上启动了一次独立的 decode 实验。约两分半钟后，多个进程在 CUDA 同步时收到错误 719，随后观察到 GPU 0 要求复位。**实验代码有能触发设备端执行异常的路径，但现有记录没有定位首个失败的内核，也没有证据表明显卡发生了物理损伤。** [原始运行日志（实验机临时目录）](/tmp/sglang-layered-kv-operator/projected-smoke.log) · [项目时间线](gb200_project_report_zh.md#正确性负结果和故障)

## 为什么要做这个实验

项目将不同层的 KV Cache 分散在四张 GPU 上，每层在持有它的 GPU（下称 owner）保留一份。已有方案让远端层在 owner 上读取历史 KV 并执行 attention，decode GPU 仍要逐层发送 Q、写入新 K/V、等待 attention 结果，再做输出投影。我想验证，若把 Q/K/V 投影也放到 owner，让 decode GPU 只发送归一化后的 hidden state，能否省去远端 K/V 写入、缩短每步 decode 的等待。再把输出投影移到 owner，可以进一步缩小回传的激活。代价是 owner 要承担更多计算，两路 decode 还可能争用同一张卡，因此需要实测。[前期 owner attention 实验](gb200_owner_attention.md)

这次运行通过 CUDA IPC 映射同机 GPU 的显存。GPU 0–3 按层号轮流持有 KV，GPU 2、3 同时发起 decode。脚本使用 Qwen3-4B 的真实权重、合成 hidden state 和历史 BF16 KV，没有启动 SGLang 在线服务。三种计划比较的模式如下，表中描述的是计算发生在另一张卡上的层。[实验脚本](bench_owner_projected_attention.py)

| 模式 | 输入与计算分工 | owner 返回给 decode GPU 的数据 |
| --- | --- | --- |
| `q-only`（对照） | decode GPU 计算 Q/K/V，将新 K/V 写至 owner，并发布 Q。owner 执行 attention | attention 输出，由 decode GPU 做输出投影 |
| `hidden-qkv` | decode GPU 发送归一化后的 hidden state。owner 计算 Q/K/V、更新本地 KV、执行 attention | attention 输出，由 decode GPU 做输出投影 |
| `hidden-qkvo` | owner 在上一模式的基础上再做输出投影 | 投影后的 hidden state |

按每条请求、每个远端层计算，Q 有 4,096 个 BF16 元素，新 K 和 V 各有 1,024 个。改为发送 hidden state 只需传 2,560 个元素，新 K/V 直接写本地。`hidden-qkvo` 还将回传从 4,096 个元素减到 2,560 个。这些数字描述交接的张量大小，实际链路流量与耗时仍需测量。原计划核对三种模式的最终 hidden state 及各层新写入的 K/V，再比较 CUDA event 记录的 decode 耗时。下面的 `--length` 表示已有 KV 上下文长度。这项微基准没有连续生成 257 或 8192 个输出 token。

## 当时执行的命令

工作目录为 `/workspace`。`layered_kv_env.txt` 将本项目的 Python 源码加入搜索路径，并指定可见设备为 `0,1,2,3`。两次 Python 调用之间的 `&&` 意味着只有第一段成功后才启动第二段。[环境文件](../../../layered_kv_env.txt)

```bash
source layered_kv_env.txt && \
env SGLANG_JIT_CACHE_DIR=/tmp/sglang-layered-kv-operator/jit \
  python -Bu examples/runtime/layered_kv/bench_owner_projected_attention.py \
  --layers 4 --batch 2 --length 257 --samples 3 \
  --output /tmp/sglang-layered-kv-operator/projected-smoke.json \
  > /tmp/sglang-layered-kv-operator/projected-smoke.log 2>&1 && \
env SGLANG_JIT_CACHE_DIR=/tmp/sglang-layered-kv-operator/jit \
  python -Bu examples/runtime/layered_kv/bench_owner_projected_attention.py \
  --layers 12 --batch 4 --length 8192 --samples 18 \
  --trace-dir /tmp/sglang-layered-kv-operator/projected-trace \
  --output /tmp/sglang-layered-kv-operator/projected-long.json \
  > /tmp/sglang-layered-kv-operator/projected-long.log 2>&1
```

实际启动的是**四层小规模验证**，两路 decode 各自 batch 2，上下文 257，每个模式计划采样 3 次。该进程组运行失败，只留下 `projected-smoke.log`，没有生成 `projected-smoke.json`，没有可用的数值校验或延迟结果。后面的 **12 层、batch 4、上下文 8192** 的实验和 trace 采集均未启动。[首轮实验记录](gb200_owner_attention.md#未完成的投影迁移实验)

## 故障发生时的状态

以下时间均为 **2026 年 11 月 30 日，北京时间（UTC+8）**。日志中的 `11-29 20:56:41` 为 UTC，对应北京时间次日 04:56:41。

| 时间 | 当时观察到的情况 |
| --- | --- |
| 04:54:10 | 启动四卡、四层的验证进程。 |
| 04:56:41 前后 | 两个 decode 进程在 `cuEventSynchronize` 收到 719，另一个进程在 `cuStreamSynchronize` 收到同一错误。日志第 26、51、76 行分别保留了驱动返回值。CUDA 可以在同步时报告先前的异步错误，因此日志打印顺序不能用来确定哪张卡或哪个内核最先失败。 |
| 约 05:00 | 观察到 GPU 0 的 NVML `GPU Recovery Action` 为 `Reset`，即驱动报告该设备需要复位。现场没有执行复位。 |
| 11:25 | 已归档的只读复核仍显示 GPU 0 为 `Reset`。这是该时点的记录，本次整理没有查询设备现状或重跑实验。 |

719 表示设备在执行 CUDA 内核期间发生异常。`Reset` 说明驱动要求的恢复动作。两项记录都不包含显卡部件的损伤诊断。核查当时的命令和相关项目调用路径，没有发现调整时钟、电压、功率上限或刷写固件的操作。[原始日志](/tmp/sglang-layered-kv-operator/projected-smoke.log) · [设备状态记录](gb200_project_report_zh.md#正确性负结果和故障) · [NVIDIA 对 719 的定义](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__TYPES.html) · [NVIDIA 对恢复动作的定义](https://docs.nvidia.com/deploy/nvidia-smi/index.html#gpu-recovery-action)

## 可能原因与判断依据

1. **我会先排查跨卡握手超时。** 当前实验先提交 owner 的计算图，让它在 GPU 上等待请求。四个主机进程越过屏障后，decode GPU 才提交自己的图，发布请求并等待回复。两端的设备等待上限均为 8 秒；等待超时时，mailbox 内核直接执行 `__trap()`，中止内核。如果一个进程迟迟未发布请求或回复，这条路径本身就能触发异常。如果对端已因其他原因先失败，等待方也可能随后超时。首轮日志没有记录票据值、哪一端超时或哪一条指令触发异常，不能据此把超时定为首因。[提交顺序与超时参数](bench_owner_projected_attention.py) · [mailbox 等待内核，第 79–93 行](../../../python/sglang/kernels/jit/csrc/communication/owner_mailbox.cuh#L79)
2. **当前投影图有一个可定位的索引生命周期隐患。** 脚本在图捕获前为每个请求方创建页表行索引 `row`（第 248 行），图内通过 `blocks[row, pos // page]` 查找 KV 页（第 310 行）。保存图及其输入时保留了 `blocks`、`lens` 等张量，但没有显式保留 `row`（第 333–337 行）。当同一 owner 为第二个请求方建图后，第一张图仍可能重放旧地址；如果该显存已被复用，可能读到错误页号或引发设备端异常。首轮没有留下实际参与重放的指针、页号或模式记录，也没有完整的旧版源码，因此这项发现只能作为当前代码中的候选原因。[投影图的构造与保存](bench_owner_projected_attention.py#L248) · [NVIDIA 关于图输入张量生命周期的说明](https://docs.nvidia.com/dl-cuda-graph/latest/troubleshooting/numerical-errors.html)
3. **驱动、互联或设备本身的事件仍待区分。** 现存记录没有对应时段的明确 NVIDIA Xid（驱动故障事件码），也没有指向某张卡或链路的硬件诊断。仅凭 GPU 0 随后要求复位，不能确定它是最初出错的设备，更不能确定显卡已永久损坏。要区分这类原因，需要把带时间和设备标识的驱动事件，与各进程首个异常或最后一条成功的握手记录对齐。[现场归档](gb200_project_report_zh.md#正确性负结果和故障)

## 现在的脚本与事发版本

运行时的脚本与仓库中的脚本路径相同。首轮启动后，脚本补了各进程的阶段日志，调整了 `q-only` 对照以复用 `ResidentGraph.from_trt_pages`，为将输出投影直接写入对端缓冲区的矩阵乘法增加了预热，并调整了多进程报错、屏障中止和 IPC 显存引用的保留。当前脚本的修改时间晚于故障日志。工作区中没有找到能逐行还原首轮 Python 脚本的 Git 提交或快照，也没有这版脚本通过 GPU 复测的记录。[当前脚本](bench_owner_projected_attention.py)

当时命令指定的 JIT 缓存保留了构建依赖清单。mailbox 和 Qwen QKV 对应的头文件 SHA-256 前缀分别为 `56db6b4a` 和 `78df79e0`，与当前源码相符，对应的编译产物也早于实验启动。这能确认相关内核代码在事发前已经存在。日志没有记载进程最终加载的二进制，或实际执行到哪一个分支。[mailbox 缓存清单](/tmp/sglang-layered-kv-operator/jit/sm100a/sgl_kernel_jit_layer_owner_mailbox/build-3b4859a2e82cce2b/deps-016ce2727ac9fe1e/sgl_deps.json) · [Qwen QKV 缓存清单](/tmp/sglang-layered-kv-operator/jit/sm100a/sgl_kernel_jit_owner_qwen_qkv_true/build-78ba49176e6c7a07/deps-eb58a4d5818418cc/sgl_deps.json)
