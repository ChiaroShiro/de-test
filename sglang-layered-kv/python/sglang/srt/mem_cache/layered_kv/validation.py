"""Validate PD topology, layer-owned KV representation, and attention execution."""

from __future__ import annotations

import logging
import os


def configure_layered_kv(server_args):
    from sglang.srt.arg_groups.overrides import (
        declare_resolution,
        model_config_of,
        resolving_view,
    )
    from sglang.srt.environ import envs

    from .config import load_config

    cfg = resolving_view(server_args)
    if not cfg.enable_layered_kv:
        if cfg.disaggregation_transfer_backend == "layered":
            raise ValueError(
                "--disaggregation-transfer-backend layered requires --enable-layered-kv"
            )
        return
    if os.name != "posix" or cfg.device not in (None, "cuda"):
        raise ValueError("Layered KV requires single-host Linux/CUDA")
    if cfg.disaggregation_mode not in ("prefill", "decode"):
        raise ValueError("Layered KV requires --disaggregation-mode prefill or decode")
    if (
        cfg.tp_size != 1
        or cfg.dp_size != 2
        or any(
            getattr(cfg, key) != 1
            for key in (
                "pp_size",
                "attn_dp_size",
                "attn_cp_size",
                "dcp_size",
                "nnodes",
            )
        )
    ):
        raise ValueError("Layered KV requires one host, DP=2 per role, TP/PP/CP=1")
    if cfg.nccl_port is not None or cfg.dist_init_addr is not None:
        raise ValueError(
            "Layered KV uses independent DP process groups: omit --nccl-port "
            "and --dist-init-addr so each replica gets its own rendezvous port"
        )
    config = load_config(cfg.layered_kv_config)
    if cfg.page_size is not None and cfg.page_size != config.page_size:
        raise ValueError("--page-size must match layered-kv-config")
    if cfg.kv_cache_dtype not in ("auto", "bf16", "bfloat16"):
        raise ValueError(
            "Layered KV supports FP16/BF16 KV only. Use --dtype float16 "
            "--kv-cache-dtype auto for FP16, or --kv-cache-dtype bfloat16 "
            "for BF16; upstream does not accept fp16/float16 KV dtype names."
        )
    if cfg.disaggregation_transfer_backend not in ("mooncake", "layered"):
        raise ValueError("Layered KV uses its own layered transfer backend")
    if cfg.disaggregation_decode_allocation_policy != "early":
        raise ValueError("Layered KV requires early decode allocation")
    if cfg.disaggregation_decode_retraction_backup not in (None, "none"):
        raise ValueError("Layered KV does not support CPU/host KV retraction backup")
    incompatible = (
        "enable_dp_attention",
        "enable_prefill_cp",
        "enable_kv_cache_sharding",
        "enable_hierarchical_cache",
        "enable_hisparse",
        "enable_unified_memory",
        "enable_page_major_kv_layout",
        "enable_memory_saver",
        "enable_torch_compile",
        "enable_two_batch_overlap",
        "enable_single_batch_overlap",
        "enable_pdmux",
        "enable_pd_role_switch",
        "disaggregation_decode_enable_offload_kvcache",
        "disaggregation_decode_enable_radix_cache",
        "disaggregation_enable_kv_checksum",
        "enable_lora",
        "encoder_only",
        "language_only",
        "prefill_only_disable_kv_cache",
        "enable_nvidia_megakernel",
        "enable_amd_monokernel",
        "enable_deterministic_inference",
    )
    enabled = [name for name in incompatible if getattr(cfg, name, False)]
    if cfg.speculative_algorithm is not None:
        enabled.append("speculative_algorithm")
    if cfg.rl_on_policy_target is not None:
        enabled.append("rl_on_policy_target")
    if cfg.cpu_offload_gb or cfg.offload_group_size > 0:
        enabled.append("weight offloading")
    if cfg.decoupled_spec_role != "null":
        enabled.append("decoupled speculation")
    if cfg.disaggregation_decode_host_receive_threshold != 1:
        enabled.append("host receive")
    if enabled:
        raise ValueError("Layered KV is incompatible with: " + ", ".join(enabled))
    for name in (
        "SGLANG_ENABLE_POST_CAPTURE_KV_SIZING",
        "SGLANG_USE_HND_KVCACHE",
        "SGLANG_DISAGG_STAGING_BUFFER",
        "SGLANG_RUST_SERVER",
        "SGLANG_MOONCAKE_CUSTOM_MEM_POOL",
        "SGLANG_ONE_VISIBLE_DEVICE_PER_PROCESS",
        "SGLANG_ENABLE_TORCH_COMPILE",
    ):
        if getattr(envs, name).get():
            raise ValueError(f"Layered KV is incompatible with {name}")
    if not envs.SGLANG_DISAGGREGATION_DEFERRED_DECODE_KV_RELEASE.get():
        raise ValueError(
            "Layered KV requires SGLANG_DISAGGREGATION_DEFERRED_DECODE_KV_RELEASE=1"
        )
    for name in (
        "attention_backend",
        "prefill_attention_backend",
        "decode_attention_backend",
    ):
        if getattr(cfg, name) not in (None, "flashinfer"):
            raise ValueError("Layered KV currently requires FlashInfer attention")
    # An explicit JSON graph configuration overrides the convenience disable
    # flags upstream. Reject it rather than accidentally capture staging state.
    if cfg.cuda_graph_config is not None or cfg.debug_cuda_graph:
        raise ValueError("Set decode_cuda_graph in the shared layered KV configuration")
    graph_decode = config.decode_cuda_graph and cfg.disaggregation_mode == "decode"
    decode_backend = "full" if graph_decode else "disabled"
    graph_prefill = config.prefill_cuda_graph and cfg.disaggregation_mode == "prefill"
    prefill_backend = "breakable" if graph_prefill else "disabled"
    if config.prefill_handoff == "direct" and cfg.optimistic_prefill_attempts:
        raise ValueError(
            "Direct handoff requires the decode reservation before prefill"
        )
    overlap = cfg.disaggregation_mode == "decode" and config.decode_overlap_schedule
    if overlap and cfg.disable_overlap_schedule:
        raise ValueError("--disable-overlap-schedule conflicts with layered-kv-config")
    if cfg.cuda_graph_backend_prefill not in (None, prefill_backend) or (
        graph_prefill and (cfg.disable_prefill_cuda_graph or cfg.disable_cuda_graph)
    ):
        raise ValueError("Prefill CUDA graph flags conflict with layered-kv-config")
    if cfg.cuda_graph_backend_decode not in (None, decode_backend) or (
        graph_decode and (cfg.disable_decode_cuda_graph or cfg.disable_cuda_graph)
    ):
        raise ValueError("Decode CUDA graph flags conflict with layered-kv-config")
    model = model_config_of(server_args)
    if config.prefill_prefix_attention == "cutlass_runs" and (
        str(model.dtype) != "torch.bfloat16" or model.head_dim != 128
    ):
        raise ValueError("CUTLASS prefix runs require BF16 and head dimension 128")
    if config.decode_attention in ("fused", "fused_all") and (
        str(model.dtype) != "torch.bfloat16" or model.head_dim != 128
    ):
        raise ValueError(
            "Fused layered decode requires BF16 query tensors and head_dim=128; "
            "other supported shapes can use direct or staged decode."
        )
    arch = model.hf_config.architectures or []
    if config.resident_qwen_qkv and (
        arch != ["Qwen3ForCausalLM"]
        or model.head_dim != 128
        or str(model.dtype) != "torch.bfloat16"
        or cfg.quantization is not None
    ):
        raise ValueError(
            "resident_qwen_qkv requires unquantized BF16 Qwen3 with head_dim=128"
        )
    if len(arch) != 1 or arch[0] not in (
        "LlamaForCausalLM",
        "Qwen2ForCausalLM",
        "Qwen3ForCausalLM",
    ):
        raise ValueError(
            "Layered KV currently supports dense Llama, Qwen2 and Qwen3 full-attention models"
        )
    # Qwen2 commonly retains a non-null window size with its explicit
    # use_sliding_window switch disabled. Check whether attention uses it.
    uses_sliding_window = bool(getattr(model.hf_config, "sliding_window", None))
    if hasattr(model.hf_config, "use_sliding_window"):
        uses_sliding_window &= bool(model.hf_config.use_sliding_window)
    if (
        uses_sliding_window
        or model.is_hybrid_swa
        or getattr(model, "is_multimodal", False)
    ):
        raise ValueError(
            "Layered KV does not support sliding-window or multimodal models"
        )
    if cfg.disaggregation_mode == "prefill" and cfg.load_balance_method == "auto":
        # Run before handle_load_balance_method: its ordinary PD default uses
        # bootstrap_room modulo DP size, which conflicts with an independently
        # selected routed_dp_rank from the DP-aware router. Round-robin honors
        # external rank routing and makes the sender register its actual rank.
        declare_resolution(
            server_args, "configure_layered_kv", load_balance_method="round_robin"
        )
    declare_resolution(
        server_args,
        "configure_layered_kv",
        disaggregation_transfer_backend="layered",
        attention_backend="flashinfer",
        prefill_attention_backend="flashinfer",
        decode_attention_backend="flashinfer",
        page_size=config.page_size,
        disable_prefill_cuda_graph=not graph_prefill,
        cuda_graph_backend_prefill=prefill_backend,
        cuda_graph_backend_decode=decode_backend,
        disable_decode_cuda_graph=not graph_decode,
        disable_overlap_schedule=not overlap,
        disable_radix_cache=True,
        disaggregation_decode_retraction_backup="none",
    )
    logging.getLogger(__name__).warning(
        "Experimental layered KV enabled: fixed P/D token quotas across four layer owners; "
        "%s prefill handoff (CUDA graph %s), %s decode (CUDA graph %s), scheduler overlap %s. "
        "Start the memory service and both DP2/TP1 servers concurrently.",
        config.prefill_handoff,
        prefill_backend,
        config.decode_attention,
        decode_backend,
        overlap,
    )
