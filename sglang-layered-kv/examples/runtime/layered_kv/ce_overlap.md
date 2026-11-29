# GB200 双缓冲预取下一层 KV 的上界实验

每层的有效 KV 为 32 MiB。预先知道这些行在 owner 上构成一个连续区间时，双缓冲把每层用时从直接远端 FlashInfer 的 120.19 µs 降到 100.41 µs，本卡 FlashInfer 为 81.58 µs。复制整个 16K 容量时，双缓冲仍需 142.37 µs。对随机槽位的 32K 容量，整层复制需 264.41 µs，直接远端读取为 121.94 µs。[原始参数与全部计时样本](ce_overlap.json)

## 测量条件

GPU 0 的独立进程分配权威 BF16 KV 并导出 CUDA IPC 句柄，GPU 2 执行计算。每张图运行八层，八份不同的 KV 和投影权重轮转。每批有四个请求，每个请求有 2048 个 token。计算使用 Qwen3-4B 的 2560 维隐藏状态、9728 维 MLP、32 个 Q 头、8 个 KV 头和 128 维 head dimension。各层依次执行 RMSNorm、QKV 投影、分页 attention、输出投影、门控 SiLU MLP 和残差。权重和激活为合成数据，使用 PyTorch BF16 线性层，未执行 RoPE、PD 路由或服务调度。用时覆盖整个八层图，单位为每层微秒。每个样本运行六次 replay，表中取九个样本的中位数。[实验脚本](bench_ce_prefetch.py) · [Qwen3-4B 配置](https://huggingface.co/Qwen/Qwen3-4B/blob/main/config.json)

| 读取与计算路径 | 16K 容量、连续槽位 | 32K 容量、随机槽位 |
| --- | ---: | ---: |
| 本卡 FlashInfer | 81.58 | 81.96 |
| 直接远端 FlashInfer | 120.19 | 121.94 |
| 直接远端 fused attention | 117.79 | — |
| 串行复制活跃区间，再运行本卡 FlashInfer | 161.54 | — |
| 双缓冲复制活跃区间，运行本卡 FlashInfer | **100.41** | — |
| 串行复制整层，再运行本卡 FlashInfer | 221.77 | 344.59 |
| 双缓冲复制整层，运行本卡 FlashInfer | 142.37 | 264.41 |

连续用例在捕获图前就知道物理槽位 `[1, 8193)`，每层各提交一次 K 和 V 拷贝。整层用例复制连续存放的两块 K/V 平面、预留槽和未使用的容量，每层提交一次拷贝。随机用例从 32K 槽位中打散选取 8192 个 token，整层拷贝的地址与长度固定，attention 通过真实页表选取数据。两个 staging 槽在两种容量下分别合计约 128 MiB 和 256 MiB。

传输流先填充两个 staging 槽，之后在第 `i` 层 attention 读完一个槽时将该槽交给第 `i+2` 层。计算流等相应拷贝完成，再把刚生成的 token 写到权威 KV 和本地 staging，随后运行 FlashInfer。每种拷贝路径和直接远端 FlashInfer 的每层 attention 输出及最终隐藏状态均与本卡结果逐位相同。fused 的最大绝对差为 0.09375，统计范围包含经过八层残差和 MLP 后的隐藏状态。[数据与误差](ce_overlap.json)

## 复制引擎与计算的实际重叠

CUPTI 在 GPU 2 上识别出 `Memcpy PtoP (Device -> Device)`，所有模式的图内大拷贝总字节数都与请求量相符。重叠率为大拷贝时间区间和计算 kernel 时间区间的交集，除以大拷贝占用时间。各串行模式的重叠率均为 0%。[逐模式 CUPTI 统计](ce_overlap.json)

| 双缓冲范围 | 八层图内拷贝次数 | 八层图内拷贝字节 | 每层拷贝引擎忙时 µs | 与计算重叠 |
| --- | ---: | ---: | ---: | ---: |
| 16K 连续池中的活跃区间 | 16 | 268,435,456 | 72.66 | 86.2% |
| 16K 整层 | 8 | 536,903,680 | 131.15 | 64.2% |
| 32K 整层 | 8 | 1,073,774,592 | 252.96 | 33.3% |

预知连续区间的条件为活跃范围预取提供了实测上界。在服务中应用这一结果，还需要在页表随请求和生成步变化时及时获得物理区间，并保持权威 KV 交接和最新 token 的写入顺序。上述整层拷贝实测覆盖了固定图地址读取随机页表的情形。各项仅代表这组八层合成计算窗口的耗时。

## 复现

在项目根目录执行，两个命令分别输出一个 JSON 文件和对应的压缩 CUPTI trace。

```bash
source layered_kv_env.txt
python examples/runtime/layered_kv/bench_ce_prefetch.py \
  --capacity 16384 --trace-dir /tmp/sglang-layered-kv-operator/ce-traces \
  --output /tmp/sglang-layered-kv-operator/ce-16k.json
python examples/runtime/layered_kv/bench_ce_prefetch.py \
  --capacity 32768 --layout fragmented --modes local direct ce-full-serial ce-full-overlap \
  --trace-dir /tmp/sglang-layered-kv-operator/ce-traces \
  --output /tmp/sglang-layered-kv-operator/ce-32k-frag.json
```
