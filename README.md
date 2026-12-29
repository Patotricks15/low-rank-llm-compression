# Low-Rank Approximation of LLM Weights

An independent, exploratory research pilot using public data. Results are specific to the setup below and are not general conclusions.

## Research question

How does replacing one attention weight matrix with low-rank factors affect language-model perplexity?

## Method

In Qwen2.5-0.5B-Instruct at revision `7ae557604adf67be50417f59c2c2f167def9a775`, replace only the 896 × 896 first-layer query projection with two dense factors, preserving bias. Compare truncated SVD at ranks 64, 128 and 256 with the original matrix and a random rank-128 subspace. Score the first 1,024 WikiText-2 raw test tokens in independent 128-token blocks: 1,016 token predictions are measured and transitions across blocks are omitted.

**Public data:** [WikiText-2](https://huggingface.co/datasets/Salesforce/wikitext); [Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct). Consult the original licenses before reuse.

## Results

Perplexity is **30.263** for the original, **30.274** for rank-64 SVD, **30.242** for rank-128 SVD and **34.702** for the random rank-128 subspace. Rank 64 reduces the **whole model's** parameter count by approximately **0.139%**, not the entire model size by a large factor.

![Study results](results/06-low-rank-llm/figure.png)

[Full numerical results](results/06-low-rank-llm/summary.json)

## Limitations

One matrix and one short prefix do not establish preservation of practical task quality or general compression. Both factors are dense. Timings are single CPU runs per condition and do not establish speedup.

## Reproduce

Use Python 3.12 and a CPU environment. Data files and model weights are not included. The downloader validates SHA-256 checksums; if an upstream file changes, it fails rather than silently accepting different data.

```bash
python -m pip install -r requirements.txt
python download_data.py
python -m unittest -v
```

The LLM experiment loads a fixed model revision from the local Hugging Face cache. Download it once before running:

```bash
python -c "from huggingface_hub import snapshot_download; snapshot_download('Qwen/Qwen2.5-0.5B-Instruct', revision='7ae557604adf67be50417f59c2c2f167def9a775')"
```

Re-run into a new output directory; existing results are never overwritten:

```bash
python study.py --output reproductions
```

Default seed: 2026; 3 CPU threads. The JSON file records the measured conditions. Minor numerical differences across hardware or dependency versions are possible.

## Reference

[Eckart and Young, The Approximation of One Matrix by Another of Lower Rank](https://doi.org/10.1007/BF02288367), 1936.
