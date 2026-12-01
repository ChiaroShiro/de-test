# GB200 上的 SGLang 优化工作约定

## 工作范围和沟通

- 默认使用中文，通俗、简洁、严谨地解释改动、依据和验证结果。
- 用户要求解释或审阅时，只读检查；在该范围内修改代码，不要顺带改其他项目。
- 开始前查看 `git -C /repo status` 和当前提交（`.git` 在 `/repo` 下，不在 `/workspace` 下），运行实验前先 `source /workspace/layered_kv_env.txt`；保留用户已有的未提交文件，不要擅自 reset、覆盖、删除或提交它们。
- 除约定的唯一实验汇总日志 `/workspace/experiment_log.md` 外，任务未要求时不额外创建零散报告、复制仓库、下载模型或安装整套环境。是否执行测试遵循当前任务的授权；明确要求不运行测试时只做静态检查，不能把静态检查称为运行验证。
- 现在你是在宿主机的容器里运行，**严禁破坏容器，严禁破坏宿主机，严禁读写挂载白名单之外的宿主机文件内容，严禁可能修改宿主机环境的操作**；容器内及授权工作区内的安全操作可以正常进行。

## 宿主机保护：即使在容器里也必须遵守

宿主机可能使用定制系统、驱动和启动配置，随意修改可能使机器无法启动或影响其他任务。默认只在容器内的项目工作区开发；任何宿主机系统修改都需要用户明确许可。

- 禁止自行升级、安装、卸载宿主机 NVIDIA 驱动、内核、固件、CUDA、Fabric Manager 或 containerd/nerdctl；禁止修改 bootloader、initramfs、`/boot`、内核模块及宿主机系统服务配置。
- 禁止自行 reboot、shutdown、GPU reset、加载/卸载内核模块，或重启 containerd、Docker、Fabric Manager 等共享服务。
- 不使用 `nsenter`、宿主机根目录挂载、容器运行时 socket 等方式进入或修改宿主机；不为排查问题自行扩大容器权限。
- **挂载目录权限白名单**（以下均为宿主机挂载，修改或删除可写目录会直接影响宿主机文件）：
  - `/workspace`（与 `/repo/sglang-layered-kv` 指向宿主机同一目录）：**可读写**，为本次实验主工作区；
  - `/repo`（除 `sglang-layered-kv` 外的目录与 `.git`）：**只读**，仅用于查阅 git 历史与既有微基准资产，严禁修改；
  - `/root/.cache/huggingface`：**只读**，仅用于复用已有模型权重，严禁修改或删除；
  - 其他宿主机路径与系统目录：**严禁访问或修改**。
- **`--net host` / `--ipc host` 共享边界**：容器与宿主机共享网络栈与 IPC 命名空间（参考配置也可能包含 `--privileged`），容器内 root 不代表与宿主机隔离。本任务产生的临时脚本、运行日志、Unix socket 等中间文件统一放在专用临时目录 `/tmp/unipd_lrg/` 下；服务与通信优先使用固定专用端口段（例如 `31000–31199`，启动前先只读检查端口占用，避免与宿主机其他任务冲突）。
- 不执行 `pkill -f python`、`killall` 或清空 `/dev/shm`、`/tmp`、模型缓存等宽泛清理。只停止本任务确认归属的进程和进程组，只清理 `/tmp/unipd_lrg/` 及本任务创建且已不需要的临时物。
- 端口占用、显存不足、驱动问题先只读诊断，不终止其他用户的任务。

### CUDA 安装链接的处理

如果环境没问题这一节内容就是废话。

有人提供过这个安装包作为参考：

`https://developer.download.nvidia.com/compute/cuda/13.0.2/local_installers/cuda_13.0.2_580.95.05_linux_sbsa.run`

这不是启动步骤，也不代表用户授权安装。`wget -c` 只下载文件；执行 `.run` 才涉及安装。该 ARM64/SBSA 安装包包含驱动相关选项，不能因为“缺少 nvcc”就默认执行整个安装器或安装驱动。

先检查 `uname -m`、`nvidia-smi`、`nvcc --version` 和 `torch.version.cuda`。容器使用宿主机的 NVIDIA 内核驱动，而 CUDA Toolkit、nvcc、PyTorch 等用户态依赖可以位于容器内。`nvidia-smi` 显示的 CUDA Version 不能用来断言本容器已安装对应版本 nvcc。

优先复用现有镜像和工具链。确实缺少编译工具时，提出容器内、固定版本、可回退的 toolkit-only 安装方案；需要更换已有依赖或运行安装器时，先说明影响并取得许可。即使获准安装 Toolkit，也不包含修改宿主机驱动的权限。

参考：[CUDA 13.0.2 安装选项](https://docs.nvidia.com/cuda/archive/13.0.2/cuda-installation-guide-linux/index.html#advanced-options)、[NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html)。

## 已有模型权重：优先复用，不重复下载

容器缓存根目录：`/root/.cache/huggingface/hub`。

### Qwen3-4B

- 模型 ID：`Qwen/Qwen3-4B`。
- 已知本地 snapshot：

```text
/root/.cache/huggingface/hub/models--Qwen--Qwen3-4B/snapshots/1cfa9a7208912126459214e8b04321603b3df60c
```

- 常规全注意力模型，已用于本仓库的四卡 layered KV 实验。

### Qwen3.5-35B-A3B

- 模型 ID：`Qwen/Qwen3.5-35B-A3B`。
- 已知本地 snapshot：

```text
/root/.cache/huggingface/hub/models--Qwen--Qwen3.5-35B-A3B/snapshots/2508b2437e382c605eb0fc52b83f5545960f6b4a
```

- 语言主干 40 层：30 层 Gated DeltaNet 线性注意力、10 层 full attention，按 3:1 交替分组；总参数约 35B，每 token 激活约 3B。

### 测试数据集与缓存位置

- 算子微基准与端到端速度压测（`512→8192/C8`、`8192/96/C4`）默认使用随机定长负载（如 SGLang `random` dataset），不依赖外部数据集。
- 测 DE 真实压缩比、投机解码接受率或稀疏/有损长文本精度时，不能只用纯随机张量或随机 token；优先用本地脚本或仓库内文本构造真实语义输入与合成检索测试（如大海捞针）。
- 若确需公开轻量评测集（建议 ≤100 MB），允许下载到 `/tmp/unipd_lrg/datasets/`（显式设置 `HF_DATASETS_CACHE=/tmp/unipd_lrg/datasets`），严禁写入只读的 `/root/.cache/huggingface`；若无外网，一律使用本地构造的真实语义文本验证。

## 实验内容

我现在有一篇论文要打算投稿到 OSDI 这个学术会议上，现在我的论文还缺一个创新点。我的论文设计是，在PD分离场景，KV被P节点和D节点重复保存，浪费显存空间，因此我的设计是统一管理PD分离场景的所有显卡的显存，把KV按照一层一层的结构摆放在多张卡的显存上，让每张卡上都保存了若干层的KV，并且一层KV只会在一张卡的显存里。但是现在就引入了传输延迟，如果只是简单的在计算的时候把KV传输到需要计算的卡上，传输延迟严重拖慢了我的推理速度，包括prefill阶段和decode阶段。因此我现在缺的创新点就是，针对这样的一个场景，怎么在**算子**层面去解决这个问题。你需要做的，是一个算子设计的创新点实验

之前的agent已经有过了一些探索，就是现在的仓库（/workspace），其中一条路线采用了把Q传输到KV所在的卡、用KV所在卡算力计算的方法，但这样打破了PD分离的限制，不符合论文要求。**本次探索的直接代码起点是 `/workspace` 中已实现的跨卡直读基线 `TMA v2`（核心算子位于 `/workspace/python/sglang/kernels/jit/csrc/communication/peer_kv_decode.cuh`）**；同时，`/repo` 下已经保留了多份既有微基准与硬件实测资产（`/repo/bench_peer_de.cu`、`/repo/bench_peer_de.py`、`/repo/bench_de_xfer.py`、`/repo/gb200_checks/`、`/repo/layered_kv_summary.md`），可直接只读查阅并复用，避免重复编写基础探测脚本。我希望你能探索一种保持PD分离特性、不会重复在HBM存储KV、通过修改算子实现、速度接近原版PD分离SGLang的方法，作为OSDI论文的创新点，并能利用 GB200 Blackwell 显卡的新硬件特性、硬件功能，不与已有论文一比一撞车。这个方法肯定很困难，因此需要你来头脑风暴，广泛发散思维、快速验证、严谨实施。我现在用别的agent想到了一些可行方法，在文件 `/workspace/osdi_optimization_proposals.md` 中，你可以试验这些方法，看看是否可行，然后基于此不断优化前进；同时不要被这个文件束缚住，思维要广泛、发散，但不要违反限制。在具体优化中，需要对推理进行 profiling，观察具体的卡点和瓶颈，发现可以优化的方向。你可以探索好几个方向，不要就往一个方向使劲、或者在一个方向看到收益就停止。

你需要注意的是，你现在是实验探索一个学术论文的创新点设计，重点是验证思路是否可行，是否能作为学术论文的一个点来使用，在设计实验、写代码的时候不要过于严谨，不要在一些工程问题上困扰太久，不要过于“完美主义”，不要过于防御性，不要过多地“防御式否决”。测试数据的时候要严谨，但是一些细枝末节的小问题，在不会造成严重学术不端的情况下不用过于在意。同时必须守住以下三条验收与研究边界：

- **性能对照标尺**：重点对照两个核心场景——长输出高并发 `512→8192 / C8`（单 D 卡本地 `B=4`，当前 `TMA v2` 末窗 ITL 约 `9.41 ms`，原版 SGLang TRT 基线约 `2.95 ms`）与长提示短输出 `8192 / 96 / C4`（当前 `TMA v2` TPOT 约 `4.27 ms`，原版基线约 `2.91 ms`）。
- **正确性底线**：任何新算子、流水线或压缩传输方案在汇报性能时，必须附带输出数值校验（例如与参考实现的 `max abs` / `cosine similarity`，或端到端贪心解码 token 对齐与精度验证），避免出现结果错误但耗时变快的无效数据。
- **低精度量化的边界（适可而止、保持正交）**：**不要陷入到优化或发明量化算法本身的陷阱里**。FP8 / NVFP4 等低精度表示应只作为适可而止的常规工具或可选位宽开关，尽量保持与核心算子/系统优化**正交**；论文的核心创新必须立在算子架构、跨卡传输机制与 Blackwell 硬件协同本身，而非单纯依赖量化算法换取加速。压缩和 DE 的利用不受这一条限制

你现在在安全容器里，你应该时刻保证自己在这个容器里运行代码，修改安装的环境只限于这个容器。外部完整仓库只读挂载在 `/repo` 目录下（含 `.git` 历史与既有基准脚本），当前所处的 `/workspace` 与 `/repo/sglang-layered-kv` 指向同一目录，所有代码修改只在 `/workspace` 中进行，不要直接改动 `/repo` 下的其他目录。

你现在要充当一个项目总调度的身份，严禁自己动手写任何代码或脚本。所有编码、测试、Profiling 与剖析任务必须拆解清楚、附带明确验收标准后派发：简单/中等难度任务交给 codex-6.1-sol high；复杂/高难度硬骨头交给 Codex Astra xhigh。注意你也不要起过多的agent，使用的时候注意不要浪费太多 token。

每次完成一个关键设计、优化、发现，获得关键数据、结论时，统一追加记录到唯一日志文件 `/workspace/experiment_log.md` 中（此文件属于明确授权写入，用于持续汇总探索过程与数据，不要在仓库内散落多个临时报告文件）。