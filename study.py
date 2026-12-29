"""Low-rank approximation of one LLM weight matrix, evaluated on WikiText-2."""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits
from torch import nn
from transformers import AutoModelForCausalLM, AutoTokenizer

from common import RESULTS, SEED, checked_path, save_result

MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
REVISION = "7ae557604adf67be50417f59c2c2f167def9a775"


def factorized_linear(left: torch.Tensor, right: torch.Tensor, bias: torch.Tensor | None) -> nn.Sequential:
    if left.ndim != 2 or right.ndim != 2 or left.shape[1] != right.shape[0]:
        raise ValueError("Incompatible factor shapes")
    first = nn.Linear(right.shape[1], right.shape[0], bias=False)
    second = nn.Linear(left.shape[1], left.shape[0], bias=bias is not None)
    with torch.no_grad():
        first.weight.copy_(right)
        second.weight.copy_(left)
        if bias is not None:
            if second.bias is None:
                raise RuntimeError("Factorized layer unexpectedly has no bias")
            second.bias.copy_(bias)
    return nn.Sequential(first, second).eval()


def evaluate(model: nn.Module, tokens: torch.Tensor, context: int) -> dict:
    if tokens.ndim != 1 or len(tokens) < 2 or context < 2:
        raise ValueError("Expected at least two tokens and context >= 2")
    chunks = [tokens[i:i + context] for i in range(0, len(tokens), context) if len(tokens[i:i + context]) >= 2]
    with torch.inference_mode():
        model(input_ids=chunks[0][:min(len(chunks[0]), 32)].unsqueeze(0))
        total_loss, total_tokens = 0.0, 0
        start = time.perf_counter()
        for chunk in chunks:
            logits = model(input_ids=chunk.unsqueeze(0)).logits[0, :-1, :]
            labels = chunk[1:]
            total_loss += float(nn.functional.cross_entropy(logits, labels, reduction="sum"))
            total_tokens += len(labels)
        seconds = time.perf_counter() - start
    nll = total_loss / total_tokens
    return {"nll": nll, "perplexity": float(np.exp(nll)), "scored_tokens": total_tokens,
            "elapsed_seconds": seconds, "tokens_per_second": total_tokens / seconds}


def plot_language(rows: list[dict], output: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    labels = ["original" if row["rank"] is None else f"{row['method']} {row['rank']}" for row in rows]
    y = np.arange(len(rows))
    axes[0].barh(y, [(1 - row["total_model_parameter_ratio"]) * 100 for row in rows], color="#397e91")
    axes[0].set(yticks=y, yticklabels=labels, xlabel="Whole-model parameter reduction (%)",
                title="Only one matrix compressed")
    axes[1].scatter([row["perplexity"] for row in rows], y, color="#d57858", zorder=3)
    axes[1].axvline(rows[0]["perplexity"], color="#777", linestyle="--", label="Original")
    axes[1].set(yticks=y, yticklabels=labels, xlabel="Test perplexity", title="WikiText-2 prefix")
    for ax in axes:
        ax.invert_yaxis()
        ax.grid(axis="x", alpha=0.2)
    axes[1].legend()
    fig.suptitle("Qwen2.5-0.5B: first-layer attention query matrix only")
    fig.tight_layout()
    fig.savefig(output, dpi=160)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=RESULTS)
    parser.add_argument("--threads", type=int, default=3)
    parser.add_argument("--tokens", type=int, default=1024)
    parser.add_argument("--context", type=int, default=128)
    args = parser.parse_args()
    if args.threads < 1 or args.tokens < 2 or args.context < 2:
        parser.error("threads must be positive; tokens and context must be at least 2")
    folder = args.output / "06-low-rank-llm"
    if folder.exists() and any(folder.iterdir()):
        raise FileExistsError(f"Output directory is not empty: {folder}")
    torch.set_num_threads(args.threads)
    with threadpool_limits(limits=args.threads):
        tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION, local_files_only=True)
        model = AutoModelForCausalLM.from_pretrained(
            MODEL, revision=REVISION, dtype=torch.float32, local_files_only=True
        ).eval()
        frame = pd.read_parquet(checked_path("wikitext-test.parquet"))
        text = "\n".join(frame["text"].astype(str).tolist())
        ids = tokenizer(text, return_tensors="pt", add_special_tokens=False,
                        truncation=True, max_length=args.tokens)["input_ids"][0]
        if len(ids) != args.tokens:
            raise ValueError("WikiText did not provide the requested number of tokens")
        layer = model.model.layers[0].self_attn
        original = layer.q_proj
        weight = original.weight.detach().clone()
        bias = original.bias.detach().clone() if original.bias is not None else None
        total_params = sum(param.numel() for param in model.parameters())
        print(f"Matrix shape: {tuple(weight.shape)}; computing full SVD", flush=True)
        u, s, vh = torch.linalg.svd(weight, full_matrices=False)
        rows = []
        conditions = [("original", None), ("svd", 64), ("svd", 128), ("random_subspace", 128), ("svd", 256)]
        for method, rank in conditions:
            if method == "original":
                layer.q_proj = original
                relative_error = 0.0
            else:
                if rank is None or rank > min(weight.shape):
                    raise ValueError("Invalid rank")
                if method == "svd":
                    left = u[:, :rank] * s[:rank]
                    right = vh[:rank, :]
                else:
                    generator = torch.Generator().manual_seed(SEED)
                    basis = torch.randn((weight.shape[0], rank), generator=generator, dtype=weight.dtype)
                    left = torch.linalg.qr(basis, mode="reduced").Q
                    right = left.T @ weight
                layer.q_proj = factorized_linear(left, right, bias)
                relative_error = float(torch.linalg.norm(weight - left @ right) / torch.linalg.norm(weight))
            param_count = sum(param.numel() for param in model.parameters())
            score = evaluate(model, ids, args.context)
            rows.append({"method": method, "rank": rank, "relative_weight_frobenius_error": relative_error,
                         "total_model_parameters": param_count,
                         "total_model_parameter_ratio": param_count / total_params, **score})
            print(f"{method} rank={rank}: perplexity={score['perplexity']:.3f}", flush=True)
    result = {"dataset": "WikiText-2 raw test", "model": MODEL, "revision": REVISION, "seed": SEED,
              "matrix": "model.layers.0.self_attn.q_proj", "matrix_shape": list(weight.shape),
              "n_input_tokens": len(ids), "context_tokens": args.context, "threads": args.threads,
              "rows": rows, "notes": "Single matrix replaced; dense float32 factors. Timing is one CPU run per condition; no speedup claimed."}
    folder = save_result("06-low-rank-llm", result, args.output)
    plot_language(rows, folder / "figure.png")


if __name__ == "__main__":
    main()
