"""Isolate decode attention arithmetic for one observed Qwen3 prediction.

The recorded teacher tokens fix the entire context. All routes start from
the same Transformers BF16 prefix cache. During the FlashInfer route the
three attention implementations receive identical per-layer Q/K/V tensors.
"""

import argparse
import copy
import hashlib
import json
from pathlib import Path
from unittest.mock import patch

import torch


@torch.inference_mode()
def main():
    from flashinfer import BatchDecodeWithPagedKVCacheWrapper
    from transformers import AutoModelForCausalLM
    from transformers.models.qwen3 import modeling_qwen3

    from sglang.kernels.ops.communication.peer_kv_decode import peer_kv_decode

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--generation", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", default="Qwen/Qwen3-4B")
    parser.add_argument("--request", type=int, default=0)
    parser.add_argument(
        "--step", type=int, default=14, help="Zero-based predicted output-token index"
    )
    parser.add_argument("--length-hint", type=int, default=4096)
    parser.add_argument(
        "--incremental",
        action="store_true",
        help="Apply each route at all prior decode steps using the recorded teacher tokens",
    )
    parser.add_argument(
        "--kernel-library",
        type=Path,
        help="Compare an already built version of the peer-KV TVM-FFI module",
    )
    args = parser.parse_args()
    sample = json.loads(args.generation.read_text())[args.request]
    entries = sample["output_logprobs"]
    if not 0 < args.step < len(entries):
        parser.error("--step must be a decode output index within the saved generation")
    target = entries[args.step][1]
    ids = sample["input_ids"] + [entry[1] for entry in entries[: args.step]]
    length = len(ids)
    if args.length_hint < length:
        parser.error("--length-hint must accommodate the teacher context")
    device = torch.device("cuda", torch.cuda.current_device())
    torch.set_float32_matmul_precision("highest")
    model = (
        AutoModelForCausalLM.from_pretrained(
            args.model,
            dtype=torch.bfloat16,
            local_files_only=True,
            attn_implementation="eager",
        )
        .eval()
        .to(device)
    )
    cfg = model.config
    hq, hk, dim = cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim
    if cfg.model_type != "qwen3" or dim != 128:
        raise ValueError(
            "This diagnostic expects a dense Qwen3 checkpoint with head_dim 128"
        )

    inputs = torch.tensor([ids], device=device)
    prefix_length = len(sample["input_ids"]) if args.incremental else length - 1
    prefix = model(
        inputs[:, :prefix_length], use_cache=True, logits_to_keep=1
    ).past_key_values
    rng = torch.Generator(device=device).manual_seed(2026)
    slots = torch.randperm(length, device=device, generator=rng) + 1
    table = torch.zeros((1, args.length_hint), dtype=torch.int32, device=device)
    table[0, :length] = slots.int()
    reqs = torch.zeros(1, device=device, dtype=torch.int64)
    lens = torch.tensor([length], device=device, dtype=torch.int64)
    cache_k = torch.empty((length + 1, hk, dim), dtype=torch.bfloat16, device=device)
    cache_v = torch.empty_like(cache_k)
    scale = dim**-0.5
    archived_kernel = None
    if args.kernel_library is not None:
        from tvm_ffi import load_module

        archived_kernel = load_module(args.kernel_library)
    wrapper = BatchDecodeWithPagedKVCacheWrapper(
        torch.empty(64 << 20, dtype=torch.uint8, device=device),
        "NHD",
        backend="fa2",
        use_tensor_cores=True,
    )
    report = {
        "model": args.model,
        "dtype": "bfloat16",
        "request": args.request,
        "step": args.step,
        "context_tokens": length,
        "shared_prefill_tokens": prefix_length,
        "target_token": target,
        "split_length_hint": args.length_hint,
        "source_logprob": entries[args.step][0],
        "kernel_library_sha256": (
            hashlib.sha256(args.kernel_library.read_bytes()).hexdigest()
            if args.kernel_library
            else None
        ),
        "same_input_layers": [],
        "prediction": {},
    }

    def direct(q):
        return wrapper.run(q, (cache_k, cache_v))

    def fused(q, hint):
        if archived_kernel is not None:
            out = torch.empty_like(q)
            archived_kernel.run(
                q, cache_k, cache_v, table, reqs, lens, out, hint, scale, 0.0, 1.0
            )
            return out
        return peer_kv_decode(q, cache_k, cache_v, table, reqs, lens, hint, scale)

    def reference(q, k, v):
        # Read the chronological tensors returned by the model's cache, before
        # scatter. This oracle does not share the indexed readers' address math.
        groups = hq // hk
        keys = k[0].repeat_interleave(groups, 0).float()
        values = v[0].repeat_interleave(groups, 0).float()
        weights = torch.einsum("hd,hnd->hn", q[0].float(), keys) * scale
        return torch.einsum("hn,hnd->hd", weights.softmax(-1), values)[None]

    def error(actual, expected):
        delta = actual.float() - expected.float()
        return {
            "max_abs": delta.abs().max().item(),
            "rms": delta.square().mean().sqrt().item(),
            "relative_rms": (
                delta.norm() / expected.float().norm().clamp_min(1e-16)
            ).item(),
        }

    for route in ("direct", "mixed_dp0", "mixed_dp1", "fused_all", "fp32_attention"):

        def attention(layer, query, key, value, attention_mask, scaling, **kwargs):
            if query.shape != (1, hq, 1, dim) or key.shape != (1, hk, live_length, dim):
                raise ValueError(
                    f"Unexpected decode shapes: {query.shape}, {key.shape}"
                )
            if scaling != scale or layer.sliding_window is not None:
                raise ValueError(
                    "Expected ordinary full causal attention at its final position"
                )
            if attention_mask is not None:
                mask = attention_mask[..., :live_length]
                all_allowed = (
                    mask.all() if mask.dtype == torch.bool else (mask == 0).all()
                )
                if not all_allowed.item():
                    raise ValueError("The single query cannot read the complete prefix")
            q = query[:, :, 0].contiguous()
            cache_k.index_copy_(0, live_slots, key[0].transpose(0, 1))
            cache_v.index_copy_(0, live_slots, value[0].transpose(0, 1))
            idx = layer.layer_idx
            if route == "direct":
                out = direct(q)
                if live_length != length:
                    return out[:, None], None
                assert torch.equal(cache_k[live_slots], key[0].transpose(0, 1))
                assert torch.equal(cache_v[live_slots], value[0].transpose(0, 1))
                alternate = fused(q, args.length_hint)
                oracle = reference(q, key, value)
                report["same_input_layers"].append(
                    {
                        "layer": idx,
                        "direct_to_fp32": error(out, oracle),
                        "fused_to_fp32": error(alternate, oracle),
                        "fused_to_direct": error(alternate, out),
                        "graph_to_eager_hint": error(alternate, fused(q, length)),
                    }
                )
            elif route == "fp32_attention":
                out = reference(q, key, value).to(q.dtype)
            elif route == "fused_all" or idx % 4 != (2 if route == "mixed_dp0" else 3):
                out = fused(q, args.length_hint)
            else:
                out = direct(q)
            return out[:, None], None

        cache = copy.deepcopy(prefix)
        with patch.object(modeling_qwen3, "eager_attention_forward", attention):
            for live_length in range(prefix_length + 1, length + 1):
                live_slots = slots[:live_length]
                lens.fill_(live_length)
                wrapper.plan(
                    torch.tensor([0, live_length], dtype=torch.int32, device=device),
                    live_slots.int(),
                    torch.ones(1, dtype=torch.int32, device=device),
                    hq,
                    hk,
                    dim,
                    1,
                    q_data_type=torch.bfloat16,
                    kv_data_type=torch.bfloat16,
                    sm_scale=scale,
                )
                logits = (
                    model(
                        inputs[:, live_length - 1 : live_length],
                        past_key_values=cache,
                        use_cache=True,
                        logits_to_keep=1,
                    )
                    .logits[0, -1]
                    .float()
                )
        logp = logits.log_softmax(-1)
        report["prediction"][route] = {
            "top_token": logits.argmax().item(),
            "target_logit": logits[target].item(),
            "target_logprob": logp[target].item(),
            "log_normalizer": logits.logsumexp(0).item(),
        }
        del cache
    assert len(report["same_input_layers"]) == cfg.num_hidden_layers
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report["prediction"], indent=2))


if __name__ == "__main__":
    main()
