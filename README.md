# Low-rank approximation of LLM weights

A small, reproducible CPU study of whether truncated SVD can replace **one** attention projection in a pretrained language model. This is not a demonstration of whole-model compression or faster inference.

## Study design

We evaluate [Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct), revision `7ae557604adf67be50417f59c2c2f167def9a775`, in float32 on the [WikiText-2 raw test set](https://huggingface.co/datasets/Salesforce/wikitext). The expanded experiment uses the first 2,048 tokens, partitioned into four consecutive 512-token windows, each split into four independent 128-token contexts. Each context scores 127 next-token predictions (2,032 total); context boundaries are not scored. All conditions use identical tokens and contexts.

Separately replace the 896 × 896 query projection (`q_proj`) in layer 0 or 12, restoring it before testing the other layer. Compare the original model with truncated SVD at ranks 64, 128 and 256, and with a rank-128 random orthonormal output subspace, independently seeded 2026, 2027 and 2028. For random basis Q, the approximation is QQᵀW; SVD uses UᵣΣᵣVᵣᵀ. Each approximation is implemented as two dense linear layers, preserving the original bias; no fine-tuning is performed. Rank r replaces 896² weight parameters with 2 × 896 × r; all other model parameters remain unchanged. The output JSON includes actual model parameter counts, Frobenius errors, per-window and pooled NLL, perplexity and input checksums.

## Results

Results are in [expanded summary](results/expanded/summary.json), with per-window paired differences and experimental metadata. The previous pilot, its results and original script remain available in [results/06-low-rank-llm](results/06-low-rank-llm/summary.json) and `study.py`.

The original model's perplexity was **32.244**. The following perplexities score the same 2,032 predictions:

| Replaced query matrix | SVD 64 | SVD 128 | SVD 256 | Random 128 (three seeds, range) |
|---|---:|---:|---:|---:|
| Layer 0 | 32.278 | 32.247 | 32.252 | 35.848–36.488 |
| Layer 12 | 32.395 | 32.318 | 32.245 | 32.820–33.003 |

For this prefix, SVD has a smaller NLL increase than each random rank-128 control; the effect varies by layer. SVD rank 64 reduces the **whole-model** parameter count by just 0.139%. These descriptive comparisons do not establish population-level differences.

![Weight reconstruction error against change in NLL](results/expanded/error_vs_nll.png)

![Paired window NLL differences](results/expanded/paired_windows.png)

![SVD paired window detail](results/expanded/svd_detail.png)

The random control's three seeds assess variability in the random subspace, not training or dataset variability. Points in the second figure are the four ordered text windows; red bars are pooled token NLL differences, not confidence intervals. Lower NLL/perplexity is better. A negative difference does not by itself establish an improvement.

## Limitations

One model, one dataset prefix, two query matrices and a handful of ranks cannot establish general language-model quality, task performance, or corpus-wide effects. Windows are contiguous and not independent population samples. The test set is exploratory, not a held-out confirmation after method selection. Layer-wise replacements are independent, not jointly compressed. Frobenius error is not itself task quality. Factors are dense, and parameter counts exclude runtime activation, serialization, quantization and metadata overhead; reduced parameter counts do not guarantee lower latency, memory use or energy. No inference speedup is claimed. Numerical results can vary across hardware and library versions. Consult source model and dataset licenses before reuse.

## Reproduction

Use Python 3.12 and the packages pinned in `requirements.txt`; run tests with `python -m unittest -v`. This study loads only a locally cached model revision (`local_files_only=True`) and checksum-validates `data/wikitext-test.parquet`. Data and model weights are not committed; `download_data.py` and the model's Hugging Face page describe how to obtain them. The parquet SHA-256 is `5f1bea067869d04849c0f975a2b29c4ff47d867f484f5010ea5e861eab246d91`. Obtain inputs separately before an offline run. Do not treat arbitrary alternate inputs as equivalent.

```bash
# Run into a new directory; the script refuses to overwrite an existing one.
OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3 MKL_NUM_THREADS=3 \
  TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
  python expanded_study.py --output reproductions/expanded --threads 3
```

Defaults are 2,048 tokens, 128-token contexts and 512-token windows. `--tokens`, `--context` and `--window` can be changed to whole multiples, but results will then differ. On a shared machine, serialize compute with the site's lock. Plots and JSON are generated directly from the measured runs. No internet access is required once inputs and dependencies are present.

## Reference

Eckart and Young (1936), [The Approximation of One Matrix by Another of Lower Rank](https://doi.org/10.1007/BF02288367).
