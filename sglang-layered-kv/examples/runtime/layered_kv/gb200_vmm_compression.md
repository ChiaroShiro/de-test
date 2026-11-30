# GB200 硬件无损压缩对 BF16 KV 的影响

**真实 Qwen3-4B KV 没有显示可重复的加速。** GPU 0 支持 generic compression，也实际授予了请求的属性。分配可导出为 POSIX 文件描述符，独立进程在 GPU 2 导入后仍读到 `compressionType=1`，两个方向的写入和读回均成功。用实际模型 K/V 运行本地和跨卡 attention，全部输出以及读回的 BF16 数据与普通 CUDA 分配逐位一致。当前服务保留原 allocator。 [逐次测量、分配属性和 SHA-256](gb200_vmm_compression.json)

NVIDIA 把该属性定义为对具有可压缩模式的数据启用硬件压缩。它可能改善 DRAM 带宽、L2 读取和有效缓存容量。设备声明支持后，还需要用 `cuMemGetAllocationPropertiesFromHandle` 检查每次实际分配的属性。测试同时检查了 2 MiB 探针和完整的 256 MiB 分配。 [CUDA VMM 指南](https://docs.nvidia.com/cuda/archive/13.2.0/cuda-programming-guide/04-special-topics/virtual-memory-management.html#compressible-memory)

## 输入与计时

输入是 8192 个已保存的 token，取自项目技术文档。本地 Qwen3-4B BF16 真正执行一次 prefill，从八个不同层采集旋转位置编码后的 Q/K 和该层 V。每层取最后一个 token 的完整 Q 及其对应的全部 8192-token 历史 K/V。每批四个 lane 分别对应四个不同的真实层样本，总共两批轮转八层。该组合用于复现 B4 的内存访问形状。Qwen KV 的零值占比为 0.01819%。归档包含精确输入 ID、层号以及 Q、K/V 指纹。 [样本](gb200_vmm_compression.json) · [采集与比对程序](bench_vmm_compression.py)

测试同一 page size 16 的 NHD 布局、同一 TRT-LLM decode 实现和固定查询。另用 SM 内核顺序读取全部位模式并保留每个 CTA 的校验值。总工作集为 256 MiB，设备报告的 L2 为 129.25 MiB。每次只持有一种待测 GPU 分配，另一个进程映射同一份数据。首轮按 cudaMalloc、普通 VMM、压缩 VMM 顺序测量，第二轮逆序。表内保留两轮各自的中位数，每轮七个样本。该组 Qwen 数据从固定主机样本拷入，零值控制使用 zero-fill。 [全部样本](gb200_vmm_compression.json)

| 输入 | 分配 | 本地 B4 decode (µs) | GPU 2 跨卡 B4 decode (µs) | 本地顺序读有效 GB/s | 跨卡顺序读有效 GB/s |
| --- | --- | ---: | ---: | ---: | ---: |
| Qwen KV | cudaMalloc | 23.33 / 23.50 | 180.03 / 179.94 | 6989 / 6957 | 778 / 779 |
| Qwen KV | 普通 VMM + FD | 23.20 / 25.57 | 179.84 / 179.97 | 7017 / 6337 | 778 / 778 |
| Qwen KV | generic VMM + FD | 23.54 / 25.29 | 179.51 / 179.32 | 6970 / 6365 | 774 / 775 |
| 全零 | 普通 VMM + FD | 23.38 / 23.62 | 179.50 / 179.76 | 7063 / 6951 | 778 / 778 |
| 全零 | generic VMM + FD | 15.83 / 15.73 | 179.70 / 179.67 | 8953 / 9013 | 775 / 775 |

对真实 KV，本地 decode 的两轮变化方向相反，跨卡 decode 差异均小于 0.4%。全零控制的本地 decode 加速约 1.5 倍，本地顺序读加速约 1.27–1.30 倍，跨卡顺序读约 775–778 GB/s。有效带宽以逻辑字节数除以 CUDA event 时间计算。该实验没有读取压缩后的物理 DRAM 字节计数，不能从计时反推出硬件压缩比。 [数值证据](gb200_vmm_compression.json)

另已准备 `--writer sm_store`，用相同的 SM 存储指令分块写入两种输入，区分数据分布与写入途径。后续 CUDA 故障使该补充控制未运行，因此表中结果只适用于已测的 H2D 和 zero-fill。生产 allocator 保持原配置。 [两种写入途径](bench_vmm_compression.py)

## 复现

在项目根目录执行。第一条命令只检查能力和 FD 跨进程共享。第二条使用归档中相同的 8192 个 token、已在本地的模型和标准 H2D/zero-fill 写入方式。

```bash
source layered_kv_env.txt
python examples/runtime/layered_kv/bench_vmm_compression.py \
  --probe-only --output /tmp/sglang-vmm-probe.json
python examples/runtime/layered_kv/bench_vmm_compression.py \
  --prompt-fixture examples/runtime/layered_kv/gb200_vmm_compression.json \
  --writer host_copy --output /tmp/sglang-vmm-qwen.json
```
