import argparse
import asyncio
import json
import statistics
import time
import httpx

PROMPTS = [
    "Explain how Slurm schedules jobs across compute nodes.",
    "What are the main components of a 3-model RAG pipeline?",
    "How does Qdrant filter vectors using payload metadata?",
    "Summarize the difference between TTFT and end-to-end latency in vLLM.",
]

def pct(values, p):
    if not values:
        return 0.0
    s = sorted(values)
    k = max(0, min(len(s) - 1, int(round((p / 100.0) * (len(s) - 1)))))
    return s[k]

async def query_prom(client, prom_url, expr):
    try:
        r = await client.get(f"{prom_url}/api/v1/query", params={"query": expr}, timeout=5.0)
        data = r.json().get("data", {}).get("result", [])
        return max((float(x["value"][1]) for x in data), default=0.0)
    except Exception:
        return 0.0

async def run_direct_llm(client, router_url, model, prompt, max_tokens):
    t0 = time.perf_counter()
    ttft = None
    streamed_chunks = 0
    usage_tokens = None

    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.2,
        "stream": True,
        "stream_options": {"include_usage": True},
    }

    async with client.stream("POST", f"{router_url}/v1/chat/completions", json=payload, timeout=120.0) as resp:
        resp.raise_for_status()
        async for line in resp.aiter_lines():
            if not line.startswith("data: "):
                continue
            chunk = line[6:].strip()
            if chunk == "[DONE]":
                break
            data = json.loads(chunk)

            if data.get("usage") and data["usage"].get("completion_tokens") is not None:
                usage_tokens = data["usage"]["completion_tokens"]

            choices = data.get("choices") or []
            if not choices:
                continue
            delta = choices[0].get("delta") or {}
            token_text = (
                delta.get("content")
                or delta.get("reasoning_content")
                or delta.get("reasoning")
            )
            if token_text:
                if ttft is None:
                    ttft = time.perf_counter() - t0
                streamed_chunks += 1

    total = time.perf_counter() - t0
    out_tokens = usage_tokens if usage_tokens is not None else streamed_chunks
    gen_time = max(total - (ttft or 0.0), 1e-6)
    return {
        "ttft_s": ttft if ttft is not None else total,
        "e2e_s": total,
        "out_tokens": out_tokens,
        "tok_s": out_tokens / gen_time if out_tokens > 0 else 0.0,
    }

async def run_rag_3model(client, args, prompt):
    t_start = time.perf_counter()

    # 1. Embed
    t0 = time.perf_counter()
    emb_resp = await client.post(
        f"{args.router_url}/v1/embeddings",
        json={"model": args.embed_model, "input": prompt},
        timeout=30.0,
    )
    emb_resp.raise_for_status()
    vector = emb_resp.json()["data"][0]["embedding"]
    embed_ms = (time.perf_counter() - t0) * 1000

    # 2. Qdrant Search
    t0 = time.perf_counter()
    q_body = {"vector": vector, "limit": args.top_k, "with_payload": True}
    if args.kb_name:
        q_body["filter"] = {"must": [{"key": "kb_name", "match": {"value": args.kb_name}}]}
    q_resp = await client.post(
        f"{args.qdrant_url}/collections/{args.collection}/points/search",
        json=q_body,
        timeout=30.0,
    )
    q_resp.raise_for_status()
    hits = q_resp.json().get("result", [])
    qdrant_ms = (time.perf_counter() - t0) * 1000

    docs = [h.get("payload", {}).get("text", "") for h in hits if h.get("payload", {}).get("text")]

    # 3. Rerank
    t0 = time.perf_counter()
    if docs:
        rr_resp = await client.post(
            f"{args.router_url}/v1/rerank",
            json={"model": args.rerank_model, "query": prompt, "documents": docs},
            timeout=30.0,
        )
        rr_resp.raise_for_status()
        ranked = sorted(rr_resp.json().get("results", []), key=lambda x: x["relevance_score"], reverse=True)
        top_docs = [docs[r["index"]] for r in ranked[:3]]
    else:
        top_docs = []
    rerank_ms = (time.perf_counter() - t0) * 1000

    # 4. LLM Generation
    context = "\n\n".join(top_docs)
    rag_prompt = f"Use the context below to answer concisely.\n\nContext:\n{context}\n\nQuestion: {prompt}"
    llm = await run_direct_llm(client, args.router_url, args.llm_model, rag_prompt, args.max_tokens)

    return {
        "embed_ms": embed_ms,
        "qdrant_ms": qdrant_ms,
        "rerank_ms": rerank_ms,
        "ttft_s": llm["ttft_s"],
        "e2e_s": time.perf_counter() - t_start,
        "out_tokens": llm["out_tokens"],
        "tok_s": llm["tok_s"],
    }

async def bench_stage(client, mode, concurrency, total_requests, args):
    sem = asyncio.Semaphore(concurrency)
    results = []

    async def worker(idx):
        prompt = PROMPTS[idx % len(PROMPTS)]
        async with sem:
            if mode == "direct":
                res = await run_direct_llm(client, args.router_url, args.llm_model, prompt, args.max_tokens)
            else:
                res = await run_rag_3model(client, args, prompt)
            results.append(res)

    t0 = time.perf_counter()
    await asyncio.gather(*(worker(i) for i in range(total_requests)))
    wall_s = time.perf_counter() - t0

    gpu_util = await query_prom(client, args.prom_url, "max_over_time((DCGM_FI_DEV_GPU_UTIL_RATIO * 100)[1m:])")
    gpu_temp = await query_prom(client, args.prom_url, "max_over_time(DCGM_FI_DEV_GPU_TEMP_CELSIUS[1m:])")
    gpu_pwr  = await query_prom(client, args.prom_url, "max_over_time(DCGM_FI_DEV_BOARD_POWER_WATTS[1m:])")
    kv_cache = await query_prom(client, args.prom_url, "max_over_time((vllm:kv_cache_usage_perc * 100)[1m:])")

    return {
        "mode": mode,
        "concurrency": concurrency,
        "requests": total_requests,
        "req_per_s": round(total_requests / wall_s, 2),
        "ttft_p50_s": round(pct([r["ttft_s"] for r in results], 50), 3),
        "ttft_p95_s": round(pct([r["ttft_s"] for r in results], 95), 3),
        "e2e_p50_s": round(pct([r["e2e_s"] for r in results], 50), 3),
        "e2e_p95_s": round(pct([r["e2e_s"] for r in results], 95), 3),
        "avg_tok_s": round(statistics.mean(r["tok_s"] for r in results), 1),
        "embed_p50_ms": round(pct([r.get("embed_ms", 0) for r in results], 50), 1),
        "qdrant_p50_ms": round(pct([r.get("qdrant_ms", 0) for r in results], 50), 1),
        "rerank_p50_ms": round(pct([r.get("rerank_ms", 0) for r in results], 50), 1),
        "peak_gpu_util_pct": round(gpu_util, 1),
        "peak_gpu_temp_c": round(gpu_temp, 1),
        "peak_gpu_power_w": round(gpu_pwr, 1),
        "peak_kv_cache_pct": round(kv_cache, 1),
    }

async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--router-url", default="http://127.0.0.1:8002")
    ap.add_argument("--qdrant-url", default="http://127.0.0.1:6335")
    ap.add_argument("--prom-url", default="http://127.0.0.1:9091")
    ap.add_argument("--llm-model", default="qwen3-1.7b")
    ap.add_argument("--embed-model", default="qwen3-embedding-0.6b")
    ap.add_argument("--rerank-model", default="qwen3-reranker-0.6b")
    ap.add_argument("--collection", default="streamlit_knowledge_base")
    ap.add_argument("--kb-name", default="KB_Slurm")
    ap.add_argument("--top-k", type=int, default=8)
    ap.add_argument("--max-tokens", type=int, default=128)
    ap.add_argument("--requests", type=int, default=12)
    ap.add_argument("--concurrencies", default="1,2,4,8")
    args = ap.parse_args()

    concs = [int(c) for c in args.concurrencies.split(",")]
    report = []

    async with httpx.AsyncClient() as client:
        for mode in ["direct", "rag-3model"]:
            for c in concs:
                print(f"Running {mode} | concurrency={c} | requests={args.requests} ...")
                row = await bench_stage(client, mode, c, args.requests, args)
                report.append(row)

    with open("benchmark_results.json", "w") as f:
        json.dump(report, f, indent=2)

    headers = [
        "Mode", "Conc", "Req/s", "TTFT p50", "TTFT p95",
        "E2E p50", "E2E p95", "Tok/s", "Embed ms", "Qdrant ms",
        "Rerank ms", "GPU %", "Temp C", "Power W", "KV %"
    ]
    rows = [
        [
            r["mode"],
            str(r["concurrency"]),
            f"{r['req_per_s']:.2f}",
            f"{r['ttft_p50_s']:.3f}s",
            f"{r['ttft_p95_s']:.3f}s",
            f"{r['e2e_p50_s']:.3f}s",
            f"{r['e2e_p95_s']:.3f}s",
            f"{r['avg_tok_s']:.1f}",
            f"{r['embed_p50_ms']:.1f}",
            f"{r['qdrant_p50_ms']:.1f}",
            f"{r['rerank_p50_ms']:.1f}",
            f"{r['peak_gpu_util_pct']:.1f}%",
            f"{r['peak_gpu_temp_c']:.1f}",
            f"{r['peak_gpu_power_w']:.1f}",
            f"{r['peak_kv_cache_pct']:.1f}%",
        ]
        for r in report
    ]

    widths = [max(len(headers[i]), *(len(row[i]) for row in rows)) for i in range(len(headers))]
    sep = "+" + "+".join("-" * (w + 2) for w in widths) + "+"

    def fmt_row(cols):
        cells = []
        for i, val in enumerate(cols):
            cells.append(f" {val:<{widths[i]}} " if i == 0 else f" {val:>{widths[i]}} ")
        return "|" + "|".join(cells) + "|"

    print("\n" + sep)
    print(fmt_row(headers))
    print(sep)
    for row in rows:
        print(fmt_row(row))
    print(sep)

if __name__ == "__main__":
    asyncio.run(main())
