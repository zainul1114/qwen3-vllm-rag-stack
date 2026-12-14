import argparse
import json
import subprocess
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import requests
from requests.adapters import HTTPAdapter

DEFAULT_URL = "http://localhost:8002/v1"

RERANK_PREFIX = (
    '<|im_start|>system\n'
    'Judge whether the Document meets the requirements based on the Query and '
    'the Instruct provided. Note that the answer can only be "yes" or "no".<|im_end|>\n'
    '<|im_start|>user\n'
)
RERANK_SUFFIX = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
TASK_INSTRUCTION = "Given a web search query, retrieve relevant passages that answer the query"

SAMPLE_PASSAGES = [
    "The NVIDIA RTX 4000 features 16 GB of GDDR6 memory (15.61 GB usable in CUDA) and Ampere Compute Capability 8.6.",
    "vllm-router listens on port 8002 and dispatches OpenAI-compatible traffic to qwen3-1.7b, qwen3-embedding-0.6b, and qwen3-reranker-0.6b.",
    "Qwen3-1.7B uses 39% GPU memory utilization (~6.1 GB) with prefix caching enabled for fast multi-turn and RAG prompts.",
    "Qwen3-Embedding-0.6B and Qwen3-Reranker-0.6B each use 27% GPU memory utilization (~4.2 GB) with --enforce-eager.",
    "Two-stage RAG retrieval first narrows candidates with dense vector search and then rescores top passages with a cross-encoder.",
    "PagedAttention partitions KV cache memory into non-contiguous blocks to minimize fragmentation and boost concurrency.",
    "Time to First Token (TTFT) measures prefill responsiveness, while Time Per Output Token (TPOT) measures steady decode speed.",
    "FlashAttention-2 fuses attention operations on Ampere GPUs to reduce high-bandwidth memory reads and writes.",
]

GLOSSARY_ROWS = [
    ["TTFT", "Time to First Token", "Elapsed time (ms) from sending a chat prompt until the first streamed token arrives."],
    ["TPOT", "Time Per Output Token", "Average decode time (ms) per generated token after the first token: (E2E - TTFT) / (tokens - 1)."],
    ["ITL", "Inter-Token Latency", "Raw time gap (ms) between consecutive streamed SSE chunks during generation."],
    ["E2E", "End-to-End Latency", "Total wall-clock time (ms) from request start until the final token or response finishes."],
    ["Goodput", "SLO-Compliant Throughput %", "Percentage of requests meeting both TTFT and TPOT latency targets."],
    ["Prefix Cache", "KV Prefix Caching", "Reuses computed KV blocks for shared system/context prompts (WARM vs. COLD)."],
    ["P50 / P95 / P99", "50th / 95th / 99th Percentile", "Median, tail, and worst-case latency thresholds across completed requests."],
    ["ms", "Milliseconds", "One thousandth of a second (1,000 ms = 1 second)."],
    ["RPS / QPS", "Requests / Queries Per Second", "Completed single-API requests (RPS) or full 3-stage RAG queries (QPS) per second."],
    ["Tok/s", "Tokens Per Second", "Aggregate output tokens generated per second across active streams."],
    ["Err %", "Error Rate Percentage", "Percentage of requests that failed or timed out during the load step."],
    ["Conc", "Concurrency", "Number of parallel worker threads sending simultaneous requests."],
    ["VRAM", "Video Random Access Memory", "Dedicated GPU memory (15.61 GB / 15,984 MiB usable on RTX 4000 16 GB)."],
]


def percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    k = (len(ordered) - 1) * (pct / 100.0)
    f = int(k)
    c = min(f + 1, len(ordered) - 1)
    if f == c:
        return ordered[f]
    return ordered[f] + (ordered[c] - ordered[f]) * (k - f)


def build_session(pool_size: int = 32) -> requests.Session:
    """Create a thread-safe HTTP session with connection pooling."""
    session = requests.Session()
    adapter = HTTPAdapter(pool_connections=pool_size, pool_maxsize=pool_size, max_retries=0)
    session.mount("http://", adapter)
    session.mount("https://", adapter)
    return session


class GPUMonitor:
    """Background thread sampling nvidia-smi metrics during benchmark execution."""

    def __init__(self, interval_sec: float = 0.25):
        self.interval_sec = interval_sec
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self.samples: list[dict] = []
        self.available = True

    def _query_gpu(self) -> dict | None:
        try:
            out = subprocess.check_output(
                [
                    "nvidia-smi",
                    "--query-gpu=name,memory.used,memory.total,utilization.gpu,power.draw,temperature.gpu",
                    "--format=csv,noheader,nounits",
                ],
                stderr=subprocess.DEVNULL,
                text=True,
                timeout=2,
            ).strip()
            if not out:
                return None
            parts = [p.strip() for p in out.splitlines()[0].split(",")]
            return {
                "name": parts[0],
                "mem_used_mib": float(parts[1]),
                "mem_total_mib": float(parts[2]),
                "gpu_util_pct": float(parts[3]),
                "power_w": float(parts[4]),
                "temp_c": float(parts[5]),
            }
        except Exception:
            return None

    def _run(self) -> None:
        while not self._stop_event.is_set():
            sample = self._query_gpu()
            if sample is None:
                self.available = False
                return
            self.samples.append(sample)
            self._stop_event.wait(self.interval_sec)

    def start(self) -> None:
        first = self._query_gpu()
        if first is None:
            self.available = False
            return
        self.samples.append(first)
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def stop(self) -> dict:
        self._stop_event.set()
        if self._thread:
            self._thread.join(timeout=2)
        if not self.samples:
            return {"available": False}

        mem_used = [s["mem_used_mib"] for s in self.samples]
        mem_total = self.samples[-1]["mem_total_mib"]
        gpu_util = [s["gpu_util_pct"] for s in self.samples]
        power = [s["power_w"] for s in self.samples]
        temp = [s["temp_c"] for s in self.samples]

        return {
            "available": True,
            "gpu_name": self.samples[-1]["name"],
            "samples": len(self.samples),
            "vram_min_mib": min(mem_used),
            "vram_peak_mib": max(mem_used),
            "vram_total_mib": mem_total,
            "vram_peak_pct": (max(mem_used) / max(mem_total, 1.0)) * 100.0,
            "gpu_util_avg_pct": sum(gpu_util) / len(gpu_util),
            "gpu_util_peak_pct": max(gpu_util),
            "power_peak_w": max(power),
            "temp_peak_c": max(temp),
        }


def print_table(
    title: str,
    headers: list[str],
    rows: list[list[str]],
    right_align_cols: set[int] | None = None,
) -> None:
    right_align_cols = right_align_cols or set()
    widths = [len(h) for h in headers]
    for row in rows:
        for idx, cell in enumerate(row):
            widths[idx] = max(widths[idx], len(str(cell)))

    def format_row(cells: list[str]) -> str:
        formatted = []
        for idx, cell in enumerate(cells):
            text = str(cell)
            formatted.append(text.rjust(widths[idx]) if idx in right_align_cols else text.ljust(widths[idx]))
        return "| " + " | ".join(formatted) + " |"

    sep_cells = [
        ("-" * (w - 1) + ":") if idx in right_align_cols else (":" + "-" * (w - 1))
        for idx, w in enumerate(widths)
    ]

    print(f"\n### {title}")
    print(format_row(headers))
    print("| " + " | ".join(sep_cells) + " |")
    for row in rows:
        print(format_row(row))


def print_glossary() -> None:
    print_table(
        title="Help & Glossary: Full Forms and Metric Definitions",
        headers=["Abbreviation", "Full Form", "Meaning in This Benchmark"],
        rows=GLOSSARY_ROWS,
        right_align_cols=set(),
    )


def warmup(session: requests.Session, base_url: str) -> None:
    session.post(
        f"{base_url}/embeddings",
        json={"model": "qwen3-embedding-0.6b", "input": ["warmup text"]},
        timeout=30,
    ).raise_for_status()

    session.post(
        f"{base_url}/rerank",
        json={
            "model": "qwen3-reranker-0.6b",
            "query": f"{RERANK_PREFIX}<Instruct>: {TASK_INSTRUCTION}\n<Query>: warmup\n",
            "documents": [f"<Document>: warmup passage{RERANK_SUFFIX}"],
        },
        timeout=30,
    ).raise_for_status()

    session.post(
        f"{base_url}/chat/completions",
        json={
            "model": "qwen3-1.7b",
            "messages": [{"role": "user", "content": "Hi"}],
            "max_tokens": 8,
            "chat_template_kwargs": {"enable_thinking": False},
        },
        timeout=30,
    ).raise_for_status()


def bench_embeddings(
    session: requests.Session,
    base_url: str,
    concurrency: int,
    num_requests: int,
    batch_size: int,
) -> tuple[list[str], dict]:
    payload = {
        "model": "qwen3-embedding-0.6b",
        "input": [SAMPLE_PASSAGES[i % len(SAMPLE_PASSAGES)] for i in range(batch_size)],
    }

    def single_call() -> float:
        t0 = time.perf_counter()
        r = session.post(f"{base_url}/embeddings", json=payload, timeout=60)
        r.raise_for_status()
        return (time.perf_counter() - t0) * 1000.0

    latencies: list[float] = []
    errors = 0
    wall_start = time.perf_counter()
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        futures = [pool.submit(single_call) for _ in range(num_requests)]
        for fut in as_completed(futures):
            try:
                latencies.append(fut.result())
            except Exception:
                errors += 1
    wall_sec = time.perf_counter() - wall_start

    ok_count = len(latencies)
    rps = ok_count / max(wall_sec, 1e-6)
    texts_per_sec = (ok_count * batch_size) / max(wall_sec, 1e-6)
    err_pct = (errors / max(num_requests, 1)) * 100.0

    metrics = {
        "batch_size": batch_size,
        "concurrency": concurrency,
        "p50_ms": round(percentile(latencies, 50), 2),
        "p95_ms": round(percentile(latencies, 95), 2),
        "p99_ms": round(percentile(latencies, 99), 2),
        "rps": round(rps, 2),
        "texts_per_sec": round(texts_per_sec, 2),
        "err_pct": round(err_pct, 1),
    }
    row = [
        f"batch={batch_size}",
        str(concurrency),
        f"{metrics['p50_ms']:.1f}",
        f"{metrics['p95_ms']:.1f}",
        f"{metrics['p99_ms']:.1f}",
        f"{metrics['rps']:.1f}",
        f"{metrics['texts_per_sec']:.1f}",
        f"{metrics['err_pct']:.1f}%",
    ]
    return row, metrics


def bench_rerank(
    session: requests.Session,
    base_url: str,
    concurrency: int,
    num_requests: int,
    top_k: int,
) -> tuple[list[str], dict]:
    query = (
        f"{RERANK_PREFIX}<Instruct>: {TASK_INSTRUCTION}\n"
        f"<Query>: How is GPU memory split across the vLLM containers?\n"
    )
    docs = [
        f"<Document>: {SAMPLE_PASSAGES[i % len(SAMPLE_PASSAGES)]}{RERANK_SUFFIX}"
        for i in range(top_k)
    ]
    payload = {
        "model": "qwen3-reranker-0.6b",
        "query": query,
        "documents": docs,
    }

    def single_call() -> float:
        t0 = time.perf_counter()
        r = session.post(f"{base_url}/rerank", json=payload, timeout=60)
        r.raise_for_status()
        return (time.perf_counter() - t0) * 1000.0

    latencies: list[float] = []
    errors = 0
    wall_start = time.perf_counter()
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        futures = [pool.submit(single_call) for _ in range(num_requests)]
        for fut in as_completed(futures):
            try:
                latencies.append(fut.result())
            except Exception:
                errors += 1
    wall_sec = time.perf_counter() - wall_start

    ok_count = len(latencies)
    rps = ok_count / max(wall_sec, 1e-6)
    pairs_per_sec = (ok_count * top_k) / max(wall_sec, 1e-6)
    err_pct = (errors / max(num_requests, 1)) * 100.0

    metrics = {
        "candidates": top_k,
        "concurrency": concurrency,
        "p50_ms": round(percentile(latencies, 50), 2),
        "p95_ms": round(percentile(latencies, 95), 2),
        "p99_ms": round(percentile(latencies, 99), 2),
        "rps": round(rps, 2),
        "pairs_per_sec": round(pairs_per_sec, 2),
        "err_pct": round(err_pct, 1),
    }
    row = [
        f"{top_k} docs",
        str(concurrency),
        f"{metrics['p50_ms']:.1f}",
        f"{metrics['p95_ms']:.1f}",
        f"{metrics['p99_ms']:.1f}",
        f"{metrics['rps']:.1f}",
        f"{metrics['pairs_per_sec']:.1f}",
        f"{metrics['err_pct']:.1f}%",
    ]
    return row, metrics


def bench_chat_stream(
    session: requests.Session,
    base_url: str,
    concurrency: int,
    num_requests: int,
    enable_thinking: bool,
    cached_prefix: bool,
    max_tokens: int,
    ttft_slo_ms: float,
    tpot_slo_ms: float,
) -> tuple[list[str], dict]:
    shared_context = "\n".join(f"- {p}" for p in SAMPLE_PASSAGES)

    def single_stream() -> dict:
        salt = "" if cached_prefix else f"[Session-{uuid.uuid4().hex[:8]}] "
        payload = {
            "model": "qwen3-1.7b",
            "messages": [
                {"role": "system", "content": "Answer concisely using only the provided context."},
                {
                    "role": "user",
                    "content": (
                        f"{salt}Context:\n{shared_context}\n\n"
                        f"Question: Summarize the VRAM allocation and router port."
                    ),
                },
            ],
            "temperature": 0.6,
            "max_tokens": max_tokens,
            "stream": True,
            "stream_options": {"include_usage": True},
            "chat_template_kwargs": {"enable_thinking": enable_thinking},
        }

        t_start = time.perf_counter()
        first_token_t: float | None = None
        last_token_t: float | None = None
        itls: list[float] = []
        chunk_tokens = 0
        usage_tokens = 0

        with session.post(
            f"{base_url}/chat/completions", json=payload, stream=True, timeout=120
        ) as resp:
            resp.raise_for_status()
            for raw_line in resp.iter_lines(decode_unicode=True):
                if not raw_line or not raw_line.startswith("data: "):
                    continue
                data_str = raw_line[6:]
                if data_str == "[DONE]":
                    break

                event = json.loads(data_str)
                if event.get("usage"):
                    usage_tokens = event["usage"].get("completion_tokens", 0)

                choices = event.get("choices") or []
                if not choices:
                    continue

                delta = choices[0].get("delta") or {}
                piece = (
                    delta.get("content")
                    or delta.get("reasoning")
                    or delta.get("reasoning_content")
                )
                if piece:
                    now = time.perf_counter()
                    if first_token_t is None:
                        first_token_t = now
                    else:
                        itls.append((now - last_token_t) * 1000.0)
                    last_token_t = now
                    chunk_tokens += 1

        t_end = time.perf_counter()
        ttft_ms = ((first_token_t - t_start) * 1000.0) if first_token_t else (t_end - t_start) * 1000.0
        e2e_ms = (t_end - t_start) * 1000.0
        out_tokens = usage_tokens or chunk_tokens
        tpot_ms = ((e2e_ms - ttft_ms) / (out_tokens - 1)) if out_tokens > 1 else 0.0
        slo_ok = (ttft_ms <= ttft_slo_ms) and (tpot_ms <= tpot_slo_ms)
        return {
            "ttft": ttft_ms,
            "tpot": tpot_ms,
            "itls": itls,
            "e2e": e2e_ms,
            "tokens": out_tokens,
            "slo_ok": slo_ok,
        }

    ttfts, tpots, all_itls, e2es = [], [], [], []
    total_tokens = 0
    slo_hits = 0
    errors = 0

    wall_start = time.perf_counter()
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        futures = [pool.submit(single_stream) for _ in range(num_requests)]
        for fut in as_completed(futures):
            try:
                res = fut.result()
                ttfts.append(res["ttft"])
                tpots.append(res["tpot"])
                all_itls.extend(res["itls"])
                e2es.append(res["e2e"])
                total_tokens += res["tokens"]
                if res["slo_ok"]:
                    slo_hits += 1
            except Exception:
                errors += 1
    wall_sec = time.perf_counter() - wall_start

    mode_label = f"think={'ON' if enable_thinking else 'OFF'} | {'WARM' if cached_prefix else 'COLD'}"
    tok_per_sec = total_tokens / max(wall_sec, 1e-6)
    goodput_pct = (slo_hits / max(num_requests, 1)) * 100.0
    err_pct = (errors / max(num_requests, 1)) * 100.0

    metrics = {
        "mode": mode_label,
        "concurrency": concurrency,
        "ttft_p50_ms": round(percentile(ttfts, 50), 2),
        "ttft_p95_ms": round(percentile(ttfts, 95), 2),
        "tpot_p50_ms": round(percentile(tpots, 50), 2),
        "itl_p50_ms": round(percentile(all_itls, 50), 2),
        "e2e_p50_ms": round(percentile(e2es, 50), 2),
        "out_tok_per_sec": round(tok_per_sec, 2),
        "goodput_pct": round(goodput_pct, 1),
        "err_pct": round(err_pct, 1),
    }
    row = [
        mode_label,
        str(concurrency),
        f"{metrics['ttft_p50_ms']:.1f}",
        f"{metrics['ttft_p95_ms']:.1f}",
        f"{metrics['tpot_p50_ms']:.1f}",
        f"{metrics['itl_p50_ms']:.1f}",
        f"{metrics['e2e_p50_ms']:.1f}",
        f"{metrics['out_tok_per_sec']:.1f}",
        f"{metrics['goodput_pct']:.0f}%",
        f"{metrics['err_pct']:.1f}%",
    ]
    return row, metrics


def bench_rag_e2e(
    session: requests.Session,
    base_url: str,
    concurrency: int,
    num_requests: int,
) -> tuple[list[str], dict]:
    user_query = "How much VRAM does each container use on the RTX 4000?"

    def single_rag_turn() -> tuple[float, float, float, float]:
        t0 = time.perf_counter()
        session.post(
            f"{base_url}/embeddings",
            json={
                "model": "qwen3-embedding-0.6b",
                "input": [f"Instruct: {TASK_INSTRUCTION}\nQuery: {user_query}"],
            },
            timeout=30,
        ).raise_for_status()
        t1 = time.perf_counter()

        rerank_resp = session.post(
            f"{base_url}/rerank",
            json={
                "model": "qwen3-reranker-0.6b",
                "query": f"{RERANK_PREFIX}<Instruct>: {TASK_INSTRUCTION}\n<Query>: {user_query}\n",
                "documents": [f"<Document>: {p}{RERANK_SUFFIX}" for p in SAMPLE_PASSAGES],
                "top_n": 3,
            },
            timeout=30,
        )
        rerank_resp.raise_for_status()
        t2 = time.perf_counter()

        top_indices = [r["index"] for r in rerank_resp.json()["results"][:3]]
        ctx = "\n".join(SAMPLE_PASSAGES[i] for i in top_indices)

        session.post(
            f"{base_url}/chat/completions",
            json={
                "model": "qwen3-1.7b",
                "messages": [
                    {"role": "system", "content": "Answer briefly using only the context."},
                    {"role": "user", "content": f"Context:\n{ctx}\n\nQuestion: {user_query}"},
                ],
                "temperature": 0.6,
                "max_tokens": 128,
                "chat_template_kwargs": {"enable_thinking": False},
            },
            timeout=60,
        ).raise_for_status()
        t3 = time.perf_counter()

        return (
            (t1 - t0) * 1000.0,
            (t2 - t1) * 1000.0,
            (t3 - t2) * 1000.0,
            (t3 - t0) * 1000.0,
        )

    embed_ms, rerank_ms, llm_ms, total_ms = [], [], [], []
    errors = 0
    wall_start = time.perf_counter()
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        futures = [pool.submit(single_rag_turn) for _ in range(num_requests)]
        for fut in as_completed(futures):
            try:
                e, r, l, tot = fut.result()
                embed_ms.append(e)
                rerank_ms.append(r)
                llm_ms.append(l)
                total_ms.append(tot)
            except Exception:
                errors += 1
    wall_sec = time.perf_counter() - wall_start

    ok_count = len(total_ms)
    qps = ok_count / max(wall_sec, 1e-6)
    err_pct = (errors / max(num_requests, 1)) * 100.0

    metrics = {
        "concurrency": concurrency,
        "embed_p50_ms": round(percentile(embed_ms, 50), 2),
        "rerank_p50_ms": round(percentile(rerank_ms, 50), 2),
        "llm_p50_ms": round(percentile(llm_ms, 50), 2),
        "total_p50_ms": round(percentile(total_ms, 50), 2),
        "total_p95_ms": round(percentile(total_ms, 95), 2),
        "rag_qps": round(qps, 2),
        "err_pct": round(err_pct, 1),
    }
    row = [
        str(concurrency),
        f"{metrics['embed_p50_ms']:.1f}",
        f"{metrics['rerank_p50_ms']:.1f}",
        f"{metrics['llm_p50_ms']:.1f}",
        f"{metrics['total_p50_ms']:.1f}",
        f"{metrics['total_p95_ms']:.1f}",
        f"{metrics['rag_qps']:.2f}",
        f"{metrics['err_pct']:.1f}%",
    ]
    return row, metrics


def main() -> None:
    epilog_text = "Acronyms & Full Forms:\n" + "\n".join(
        f"  {abbr:<16} = {full}" for abbr, full, _ in GLOSSARY_ROWS
    )
    parser = argparse.ArgumentParser(
        description="Enhanced benchmark suite for 3-model vllm-router deployment.",
        epilog=epilog_text,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--url", default=DEFAULT_URL, help="vllm-router base URL (default: %(default)s)")
    parser.add_argument("--requests", type=int, default=20, help="Requests per benchmark stage (default: %(default)s)")
    parser.add_argument("--concurrency", type=int, default=4, help="Concurrent worker threads (default: %(default)s)")
    parser.add_argument(
        "--stages",
        default="embed,rerank,chat,rag",
        help="Comma-separated stages to run: embed,rerank,chat,rag (default: %(default)s)",
    )
    parser.add_argument("--ttft-slo", type=float, default=250.0, help="TTFT SLO target in ms for Goodput (default: %(default)s)")
    parser.add_argument("--tpot-slo", type=float, default=35.0, help="TPOT SLO target in ms for Goodput (default: %(default)s)")
    parser.add_argument("--json-out", default="", help="Optional path to save full benchmark report as JSON")
    parser.add_argument(
        "--glossary",
        action="store_true",
        help="Print the full forms and metric definitions table and exit.",
    )
    args = parser.parse_args()

    if args.glossary:
        print_glossary()
        return

    selected_stages = {s.strip().lower() for s in args.stages.split(",") if s.strip()}
    session = build_session(pool_size=max(32, args.concurrency * 4))

    print(f"Benchmarking {args.url} | stages={sorted(selected_stages)} | requests={args.requests} | concurrency={args.concurrency}")
    print("Running warm-up pass across all 3 engines...")
    warmup(session, args.url)

    gpu_monitor = GPUMonitor(interval_sec=0.25)
    gpu_monitor.start()

    report: dict = {
        "config": {
            "url": args.url,
            "requests": args.requests,
            "concurrency": args.concurrency,
            "ttft_slo_ms": args.ttft_slo,
            "tpot_slo_ms": args.tpot_slo,
        },
        "results": {},
    }

    if "embed" in selected_stages:
        r1, m1 = bench_embeddings(session, args.url, concurrency=1, num_requests=args.requests, batch_size=1)
        r2, m2 = bench_embeddings(session, args.url, concurrency=args.concurrency, num_requests=args.requests, batch_size=16)
        report["results"]["embeddings"] = [m1, m2]
        print_table(
            title="1. Embedding Benchmark (qwen3-embedding-0.6b)",
            headers=["Batch Size", "Conc", "P50 (ms)", "P95 (ms)", "P99 (ms)", "RPS", "Texts/s", "Err %"],
            rows=[r1, r2],
            right_align_cols={1, 2, 3, 4, 5, 6, 7},
        )

    if "rerank" in selected_stages:
        r1, m1 = bench_rerank(session, args.url, concurrency=1, num_requests=args.requests, top_k=8)
        r2, m2 = bench_rerank(session, args.url, concurrency=args.concurrency, num_requests=args.requests, top_k=8)
        report["results"]["rerank"] = [m1, m2]
        print_table(
            title="2. Reranker Benchmark (qwen3-reranker-0.6b)",
            headers=["Candidates", "Conc", "P50 (ms)", "P95 (ms)", "P99 (ms)", "RPS", "Pairs/s", "Err %"],
            rows=[r1, r2],
            right_align_cols={1, 2, 3, 4, 5, 6, 7},
        )

    if "chat" in selected_stages:
        n_fast = max(8, args.requests // 2)
        n_think = max(4, args.requests // 4)
        c1, cm1 = bench_chat_stream(session, args.url, 1, n_fast, False, False, 128, args.ttft_slo, args.tpot_slo)
        c2, cm2 = bench_chat_stream(session, args.url, 1, n_fast, False, True, 128, args.ttft_slo, args.tpot_slo)
        c3, cm3 = bench_chat_stream(session, args.url, args.concurrency, n_fast, False, True, 128, args.ttft_slo, args.tpot_slo)
        c4, cm4 = bench_chat_stream(session, args.url, 1, n_think, True, True, 512, args.ttft_slo, args.tpot_slo)
        report["results"]["chat"] = [cm1, cm2, cm3, cm4]
        print_table(
            title=f"3. Chat LLM Streaming Benchmark (qwen3-1.7b | SLO: TTFT <= {args.ttft_slo:.0f} ms, TPOT <= {args.tpot_slo:.0f} ms)",
            headers=["Mode | Cache", "Conc", "TTFT P50", "TTFT P95", "TPOT P50", "ITL P50", "E2E P50", "Out Tok/s", "Goodput", "Err %"],
            rows=[c1, c2, c3, c4],
            right_align_cols={1, 2, 3, 4, 5, 6, 7, 8, 9},
        )

    if "rag" in selected_stages:
        n_rag = max(6, args.requests // 2)
        g1, gm1 = bench_rag_e2e(session, args.url, concurrency=1, num_requests=n_rag)
        g2, gm2 = bench_rag_e2e(session, args.url, concurrency=args.concurrency, num_requests=n_rag)
        report["results"]["rag_e2e"] = [gm1, gm2]
        print_table(
            title="4. End-to-End 3-Stage RAG Pipeline (Embed -> Rerank -> Generate)",
            headers=["Conc", "Embed P50", "Rerank P50", "LLM P50", "Total P50", "Total P95", "RAG QPS", "Err %"],
            rows=[g1, g2],
            right_align_cols={0, 1, 2, 3, 4, 5, 6, 7},
        )

    gpu_stats = gpu_monitor.stop()
    report["gpu_telemetry"] = gpu_stats
    if gpu_stats.get("available"):
        print_table(
            title=f"5. Live GPU Hardware Telemetry ({gpu_stats['gpu_name']})",
            headers=["Samples", "VRAM Min (MiB)", "VRAM Peak (MiB)", "VRAM Total (MiB)", "VRAM Peak %", "GPU Util Avg/Peak", "Power Peak", "Temp Peak"],
            rows=[[
                str(gpu_stats["samples"]),
                f"{gpu_stats['vram_min_mib']:.0f}",
                f"{gpu_stats['vram_peak_mib']:.0f}",
                f"{gpu_stats['vram_total_mib']:.0f}",
                f"{gpu_stats['vram_peak_pct']:.1f}%",
                f"{gpu_stats['gpu_util_avg_pct']:.0f}% / {gpu_stats['gpu_util_peak_pct']:.0f}%",
                f"{gpu_stats['power_peak_w']:.1f} W",
                f"{gpu_stats['temp_peak_c']:.0f} C",
            ]],
            right_align_cols={0, 1, 2, 3, 4, 5, 6, 7},
        )

    if args.json_out:
        Path(args.json_out).write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"\nSaved JSON report to {args.json_out}")

    print_glossary()


if __name__ == "__main__":
    main()
