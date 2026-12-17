# End-to-End Benchmark (`benchmark_e2e.py`)

Async load-testing harness that benchmarks **Direct LLM** (`qwen3-1.7b`) vs. the full **3-Model RAG Pipeline** (`qwen3-embedding-0.6b` → `azile-qdrant` → `qwen3-reranker-0.6b` → `qwen3-1.7b`) across concurrency levels while querying Prometheus for peak GPU and KV-cache metrics.

## Prerequisites

```bash
pip install -q httpx
```

## Usage

```bash
# Run with default settings (localhost:8002 router, 6335 Qdrant, 9091 Prometheus)
python3 benchmark_e2e.py

# Custom run example
python3 benchmark_e2e.py \
  --router-url http://127.0.0.1:8002 \
  --qdrant-url http://127.0.0.1:6335 \
  --prom-url http://127.0.0.1:9091 \
  --collection streamlit_knowledge_base \
  --kb-name KB_Slurm \
  --requests 12 \
  --concurrencies 1,2,4,8
```

Results are printed as an aligned terminal table and saved to `benchmark_results.json`.

## Reference Results (NVIDIA RTX A4000, 12 Requests/Stage, 128 Max Tokens)

| Mode | Conc | Req/s | TTFT p50 | TTFT p95 | E2E p50 | E2E p95 | Tok/s | Embed ms | Qdrant ms | Rerank ms | Peak GPU% | Temp°C | Power W | KV% |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `direct` | 1 | 0.78 | 0.028s | 0.028s | 1.288s | 1.290s | 101.6 | 0.0 | 0.0 | 0.0 | 0.0% | 48.0 | 15.8 | 0.0% |
| `direct` | 2 | 1.51 | 0.033s | 0.034s | 1.325s | 1.326s | 99.1 | 0.0 | 0.0 | 0.0 | 0.0% | 47.0 | 15.5 | 0.3% |
| `direct` | 4 | 2.97 | 0.043s | 0.044s | 1.347s | 1.349s | 98.1 | 0.0 | 0.0 | 0.0 | 0.0% | 47.0 | 15.5 | 0.3% |
| `direct` | 8 | 4.35 | 0.051s | 0.051s | 1.401s | 1.402s | 95.9 | 0.0 | 0.0 | 0.0 | 0.0% | 47.0 | 15.5 | 0.3% |
| `rag-3model` | 1 | 0.74 | 0.028s | 0.029s | 1.355s | 1.358s | 100.6 | 17.6 | 2.2 | 35.4 | 100.0% | 76.0 | 139.8 | 2.6% |
| `rag-3model` | 2 | 1.41 | 0.042s | 0.043s | 1.415s | 1.418s | 97.8 | 21.0 | 2.1 | 47.0 | 100.0% | 76.0 | 139.8 | 2.6% |
| `rag-3model` | 4 | 2.56 | 0.064s | 0.093s | 1.564s | 1.581s | 93.8 | 31.9 | 2.3 | 88.4 | 100.0% | 76.0 | 139.8 | 2.6% |
| `rag-3model` | 8 | 3.69 | 0.077s | 0.102s | 1.740s | 1.881s | 89.1 | 34.9 | 4.0 | 125.5 | 100.0% | 76.0 | 139.8 | 2.6% |


![Benchmark Results](./images/end-to-end-benchmark.png)
