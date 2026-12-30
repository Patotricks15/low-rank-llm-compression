"""Paired multi-layer low-rank Qwen experiment; all inputs must be local."""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits
from transformers import AutoModelForCausalLM, AutoTokenizer

from common import checked_path
from study import MODEL, REVISION, factorized_linear

LAYERS = (0, 12)
RANKS = (64, 128, 256)
SEEDS = (2026, 2027, 2028)


def random_factors(weight: torch.Tensor, rank: int, seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    generator = torch.Generator(device=weight.device).manual_seed(seed)
    basis = torch.randn((weight.shape[0], rank), generator=generator, dtype=weight.dtype, device=weight.device)
    left = torch.linalg.qr(basis, mode="reduced").Q
    return left, left.T @ weight


def score_windows(model, tokens: torch.Tensor, context: int, window: int) -> list[dict]:
    if tokens.ndim != 1 or context < 2 or window < context or window % context or len(tokens) < window or len(tokens) % window:
        raise ValueError("Tokens must fill windows containing whole context blocks")
    rows = []
    with torch.inference_mode():
        for start in range(0, len(tokens), window):
            total, count = 0.0, 0
            for offset in range(start, start + window, context):
                chunk = tokens[offset:offset + context]
                logits = model(input_ids=chunk.unsqueeze(0)).logits[0, :-1, :]
                total += float(torch.nn.functional.cross_entropy(logits, chunk[1:], reduction="sum"))
                count += len(chunk) - 1
            rows.append({"start_token": start, "scored_tokens": count, "nll": total / count})
    return rows


def make_row(model, tokens, context, window, method, layer, rank, seed, error, baseline_parameters):
    windows = score_windows(model, tokens, context, window)
    count = sum(w["scored_tokens"] for w in windows)
    nll = sum(w["nll"] * w["scored_tokens"] for w in windows) / count
    return {"method": method, "layer": layer, "rank": rank, "seed": seed,
            "relative_frobenius_error": error,
            "total_parameters": sum(p.numel() for p in model.parameters()),
            "baseline_parameters": baseline_parameters,
            "scored_tokens": count, "nll": nll, "perplexity": float(np.exp(nll)), "windows": windows}


def plot_results(rows: list[dict], folder: Path) -> None:
    baseline = rows[0]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), sharey=True)
    for ax, layer in zip(axes, LAYERS):
        selected = [r for r in rows[1:] if r["layer"] == layer]
        for method, color, marker in (("svd", "#256a8a", "o"), ("random_subspace", "#bd6744", "x")):
            group = [r for r in selected if r["method"] == method]
            for i, row in enumerate(group):
                ax.scatter(row["relative_frobenius_error"], row["nll"] - baseline["nll"],
                           color=color, marker=marker, s=60, label=method if i == 0 else None)
                ax.annotate(str(row["rank"]) if method == "svd" else str(row["seed"]),
                            (row["relative_frobenius_error"], row["nll"] - baseline["nll"]),
                            xytext=(4, 4), textcoords="offset points", fontsize=8)
        ax.axhline(0, color="grey", linestyle="--", linewidth=1)
        ax.set(title=f"Query projection, layer {layer}", xlabel="Relative Frobenius weight error")
        ax.grid(alpha=.2)
        ax.legend()
    axes[0].set_ylabel("Mean token NLL difference vs original (nats)")
    fig.suptitle("One projection replaced at a time; SVD labels = rank, random labels = seed")
    fig.tight_layout()
    fig.savefig(folder / "error_vs_nll.png", dpi=160)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), sharey=True)
    for ax, layer in zip(axes, LAYERS):
        group = [r for r in rows[1:] if r["layer"] == layer]
        labels = [f"SVD {r['rank']}" if r["method"] == "svd" else f"Random {r['seed']}" for r in group]
        for i, row in enumerate(group):
            diffs = [w["nll"] - b["nll"] for w, b in zip(row["windows"], baseline["windows"])]
            ax.scatter([i] * len(diffs), diffs, color="#568a9c", alpha=.7, s=30)
            ax.scatter(i, row["nll"] - baseline["nll"], color="#c65339", marker="_", s=160, linewidths=2)
        ax.axhline(0, color="grey", linestyle="--", linewidth=1)
        ax.set(title=f"Layer {layer}", xticks=range(len(labels)), xticklabels=labels)
        ax.tick_params(axis="x", labelrotation=45)
        ax.grid(axis="y", alpha=.2)
    axes[0].set_ylabel("Paired window NLL difference (nats)")
    fig.suptitle("Dots: four consecutive 512-token windows; red bars: pooled mean")
    fig.tight_layout()
    fig.savefig(folder / "paired_windows.png", dpi=160)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    for ax, layer in zip(axes, LAYERS):
        group = [r for r in rows[1:] if r["layer"] == layer and r["method"] == "svd"]
        for row in group:
            diffs = [w["nll"] - b["nll"] for w, b in zip(row["windows"], baseline["windows"])]
            ax.scatter([row["rank"]] * len(diffs), diffs, color="#568a9c", alpha=.7, s=30)
        ax.plot([r["rank"] for r in group], [r["nll"] - baseline["nll"] for r in group],
                color="#c65339", marker="o", label="Pooled mean")
        ax.axhline(0, color="grey", linestyle="--", linewidth=1)
        ax.set(title=f"Layer {layer}", xlabel="SVD rank", xticks=RANKS)
        ax.grid(alpha=.2)
    axes[0].set_ylabel("Paired NLL difference (nats)")
    axes[1].legend()
    fig.suptitle("SVD detail: dots are windows, line is pooled mean")
    fig.tight_layout()
    fig.savefig(folder / "svd_detail.png", dpi=160)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results/expanded"))
    parser.add_argument("--tokens", type=int, default=2048)
    parser.add_argument("--context", type=int, default=128)
    parser.add_argument("--window", type=int, default=512)
    parser.add_argument("--threads", type=int, default=3)
    args = parser.parse_args()
    if not 1 <= args.threads <= 3 or args.context < 2 or args.window < args.context or args.window % args.context or args.tokens < args.window or args.tokens % args.window:
        parser.error("Require 1–3 threads and positive, whole windows of context blocks")
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(args.threads)
    with threadpool_limits(limits=args.threads):
        tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION, local_files_only=True)
        model = AutoModelForCausalLM.from_pretrained(MODEL, revision=REVISION, dtype=torch.float32, local_files_only=True).eval()
        path = checked_path("wikitext-test.parquet")
        text = "\n".join(pd.read_parquet(path)["text"].astype(str).tolist())
        tokens = tokenizer(text, return_tensors="pt", add_special_tokens=False, truncation=True, max_length=args.tokens)["input_ids"][0]
        if len(tokens) != args.tokens:
            raise ValueError("Insufficient dataset tokens")
        total = sum(p.numel() for p in model.parameters())
        rows = [make_row(model, tokens, args.context, args.window, "original", None, None, None, 0.0, total)]
        print(f"original: NLL={rows[0]['nll']:.6f}", flush=True)
        for layer_idx in LAYERS:
            attention = model.model.layers[layer_idx].self_attn
            original = attention.q_proj
            weight = original.weight.detach().clone()
            bias = original.bias.detach().clone() if original.bias is not None else None
            u, s, vh = torch.linalg.svd(weight, full_matrices=False)
            conditions = [("svd", rank, None) for rank in RANKS] + [("random_subspace", 128, seed) for seed in SEEDS]
            for method, rank, seed in conditions:
                left, right = (u[:, :rank] * s[:rank], vh[:rank, :]) if method == "svd" else random_factors(weight, rank, seed)
                attention.q_proj = factorized_linear(left, right, bias)
                error = float(torch.linalg.norm(weight - left @ right) / torch.linalg.norm(weight))
                row = make_row(model, tokens, args.context, args.window, method, layer_idx, rank, seed, error, total)
                rows.append(row)
                print(f"layer={layer_idx} {method} rank={rank} seed={seed}: NLL={row['nll']:.6f}", flush=True)
            attention.q_proj = original
    result = {"dataset": "WikiText-2 raw test", "dataset_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
              "model": MODEL, "revision": REVISION, "dtype": "float32", "layers": list(LAYERS),
              "matrix": "self_attn.q_proj", "ranks": list(RANKS), "random_seeds": list(SEEDS),
              "input_tokens": len(tokens), "token_ids_sha256_le_int64": hashlib.sha256(tokens.numpy().astype('<i8').tobytes()).hexdigest(),
              "context": args.context, "window": args.window, "threads": args.threads,
              "python": sys.version, "platform": platform.platform(), "torch": torch.__version__,
              "transformers": __import__("transformers").__version__, "numpy": np.__version__, "pandas": pd.__version__,
              "notes": "Consecutive test prefix; independent context blocks; no transitions across blocks. One projection replaced at a time, no fine-tuning. Random seeds vary only the projection subspace.", "rows": rows}
    (args.output / "summary.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    plot_results(rows, args.output)


if __name__ == "__main__":
    main()
