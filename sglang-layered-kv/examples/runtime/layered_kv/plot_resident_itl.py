"""Render streaming ITL by output position from the archived two-wave runs."""

import argparse
import json
import zipfile
from pathlib import Path

import matplotlib.pyplot as plt


def draw(ax, archive, mode, label, color):
    summary = json.loads(archive.read(f"runs/{mode}/speed/summary.json"))
    case = next(c for c in summary["cases"] if c["output_tokens_per_request"] == 8192)
    bins = case["position_itl"]
    edges = [bins[0]["first_token_position"], *(b["last_token_position"] + 1 for b in bins)]
    ax.stairs([b["p50_ms"] for b in bins], edges, baseline=None, label=label,
              linewidth=2.1, color=color)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    folder = Path(__file__).resolve().parent
    parser.add_argument("--archive", type=Path, default=folder / "gb200_resident_evidence.zip")
    parser.add_argument("--output", type=Path, default=folder / "gb200_resident_itl.png")
    args = parser.parse_args()
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 3.6), constrained_layout=True)
    with zipfile.ZipFile(args.archive) as archive:
        draw(axes[0], archive, "trt-pull-qkv-r1", "Requester's GPU reads peer KV", "#b8590e")
        for ax in axes:
            draw(ax, archive, "resident-qwen-qkv-r1", "Layer owner, fused Qwen3", "#007277")
        draw(axes[1], archive, "stock-p16-flashinfer", "Local KV, FlashInfer FA2", "#4164ab")
        draw(axes[1], archive, "stock-p16-trtllm_mha", "Local KV, TRT-LLM", "#753b77")
    for ax,title,ylims in zip(axes,("Same layer-owned KV","Native local-KV controls"),((0,10.8),(2.1,4.2))):
        ax.set(title=title,xlabel="Output token position",xlim=(0,8192),ylim=ylims)
        ax.set_xticks([0,2048,4096,6144,8192])
        ax.grid(axis="y",alpha=.2)
        ax.legend(loc="upper left",frameon=False,fontsize=8)
        ax.spines[["right","top"]].set_visible(False)
        ax.set_ylabel("Median streaming ITL (ms)")
    fig.savefig(args.output,dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()
