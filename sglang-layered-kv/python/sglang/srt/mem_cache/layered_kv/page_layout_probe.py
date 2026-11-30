"""One opt-in late-decode physical page/FA2 plan snapshot per GB200 worker."""

from __future__ import annotations

import hashlib
import json
import logging
import subprocess
from collections import Counter
from pathlib import Path

import numpy as np

from .owner_resident import flash_plan_sizes


def _geometry(tensor):
    return {
        "shape": list(tensor.shape),
        "strides": list(tensor.stride()),
        "ptr_mod_2m": tensor.data_ptr() % (2 << 20),
        "storage_offset": tensor.storage_offset(),
    }


class PageLayoutProbe:
    def __init__(self, runner, directory):
        self.pool = runner.token_to_kv_pool
        self.allocator = runner.token_to_kv_pool_allocator
        self.q_heads = runner.model_config.get_max_num_attention_heads()
        self.directory = Path(directory)
        self.queries = {}

    def observe_query(self, layer, q, name):
        # B4 model-graph capture records the same query addresses subsequently
        # replayed by D. The stock/local FlashInfer call materializes a
        # contiguous query when QKV is packed.
        self.queries.setdefault(layer.layer_id, {})[name] = _geometry(
            q.reshape(-1, layer.tp_q_head_num, layer.head_dim)
        )

    def save(self, wrapper, batch):
        signature = tuple(wrapper._plan_info)
        ints, _ = flash_plan_sizes(signature, batch, self.q_heads, self.pool.head_num)
        indptr = wrapper._paged_kv_indptr_buf[: batch + 1].cpu().numpy()
        ids = wrapper._paged_kv_indices_buf[: int(indptr[-1])].cpu().numpy()
        descriptors = wrapper._int_workspace_buffer[:ints].view(-1).cpu().numpy()
        last = wrapper._paged_kv_last_page_len_buf[:batch].cpu().numpy()
        groups = np.split(ids, indptr[1:-1])
        counter = Counter(int(v) for rows in groups for v in np.diff(rows))
        device = wrapper._float_workspace_buffer.device.index
        rows_per_layer = [
            {"k": _geometry(k), "v": _geometry(v)}
            for k, v in zip(self.pool.k_buffer, self.pool.v_buffer, strict=True)
        ]
        unique = np.unique(ids)
        result = {
            "device": device,
            "pool": type(self.pool).__name__,
            "allocator": type(self.allocator).__name__,
            "sort_freed_pages": self.allocator.need_sort,
            "capacity": self.pool.size,
            "page_size": self.pool.page_size,
            "q_heads": self.q_heads,
            "kv_heads": self.pool.head_num,
            "lengths": np.diff(indptr).tolist(),
            "min_slot": int(unique[0]),
            "max_slot": int(unique[-1]),
            "unique_slots": int(unique.size),
            "total_slots": int(ids.size),
            "per_request_top_strides": counter.most_common(12),
            "contiguous_successors": counter[1],
            "slots_sha256": hashlib.sha256(ids.tobytes()).hexdigest(),
            "unique_slots_sha256": hashlib.sha256(unique.tobytes()).hexdigest(),
            "plan_info": signature,
            "int_workspace_bytes": ints,
            "kv_chunk_size": int(
                descriptors[signature[9] : signature[9] + 4].view(np.int32)[0]
            ),
            "valid_work_tiles": (
                int(
                    np.count_nonzero(
                        descriptors[signature[12] : signature[12] + signature[0]]
                    )
                )
                if signature[13] and signature[14]
                else None
            ),
            "kv_geometry": rows_per_layer,
            "capture_queries": self.queries,
        }
        self.directory.mkdir(parents=True, exist_ok=True)
        prefix = self.directory / f"gpu-{device}"
        # Only allocator slot numbers and execution metadata are exported.
        # Prompt IDs, query weights and KV contents do not enter the archive.
        np.savez_compressed(
            prefix.with_suffix(".npz"),
            indices=ids,
            indptr=indptr,
            last_page_len=last,
            int_workspace=descriptors,
            plan_info=np.asarray(signature, dtype=np.int64),
        )
        clock = subprocess.run(
            [
                "nvidia-smi",
                "-i",
                str(device),
                "--query-gpu=index,clocks.sm,clocks.mem,power.draw",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        result["clock_sm_mhz_mem_mhz_power_w"] = clock.stdout.strip()
        prefix.with_suffix(".json").write_text(json.dumps(result, indent=2) + "\n")
        logging.getLogger(__name__).info(
            "Captured B4 FlashInfer page geometry in %s", prefix
        )
