import math
import sys
import time
import requests

BASE_URL = "http://localhost:8002/v1"
EXPECTED_MODELS = {
    "qwen3-1.7b",
    "qwen3-embedding-0.6b",
    "qwen3-reranker-0.6b",
}


def cosine_similarity(vec_a: list[float], vec_b: list[float]) -> float:
    dot = sum(a * b for a, b in zip(vec_a, vec_b))
    norm_a = math.sqrt(sum(a * a for a in vec_a))
    norm_b = math.sqrt(sum(b * b for b in vec_b))
    return dot / max(norm_a * norm_b, 1e-12)


def test_models() -> None:
    t0 = time.perf_counter()
    resp = requests.get(f"{BASE_URL}/models", timeout=15)
    resp.raise_for_status()
    elapsed = (time.perf_counter() - t0) * 1000

    registered = {item["id"] for item in resp.json().get("data", [])}
    missing = EXPECTED_MODELS - registered
    assert not missing, f"Missing models in /v1/models: {missing}"
    print(f"[PASS] GET  /v1/models           ({elapsed:6.1f} ms) -> {sorted(registered)}")


def test_embeddings() -> None:
    t0 = time.perf_counter()
    instruction = "Given a web search query, retrieve relevant passages that answer the query"
    inputs = [
        f"Instruct: {instruction}\nQuery: How much VRAM does the RTX 4000 have?",
        "The NVIDIA RTX 4000 features 16 GB of GDDR6 memory.",
        "Sourdough bread fermentation relies on wild lactobacilli and yeast.",
    ]
    resp = requests.post(
        f"{BASE_URL}/embeddings",
        json={"model": "qwen3-embedding-0.6b", "input": inputs},
        timeout=30,
    )
    resp.raise_for_status()
    elapsed = (time.perf_counter() - t0) * 1000

    vectors = [item["embedding"] for item in resp.json()["data"]]
    assert len(vectors) == 3 and len(vectors[0]) > 0, "Invalid embedding payload"

    sim_relevant = cosine_similarity(vectors[0], vectors[1])
    sim_unrelated = cosine_similarity(vectors[0], vectors[2])
    assert sim_relevant > sim_unrelated, (
        f"Unexpected similarity order: {sim_relevant:.4f} <= {sim_unrelated:.4f}"
    )
    print(
        f"[PASS] POST /v1/embeddings       ({elapsed:6.1f} ms) -> "
        f"dim={len(vectors[0])}, sim_rel={sim_relevant:.4f} > sim_unrel={sim_unrelated:.4f}"
    )


def test_rerank() -> None:
    t0 = time.perf_counter()
    prefix = (
        '<|im_start|>system\n'
        'Judge whether the Document meets the requirements based on the Query and '
        'the Instruct provided. Note that the answer can only be "yes" or "no".<|im_end|>\n'
        '<|im_start|>user\n'
    )
    suffix = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"

    query = (
        f"{prefix}<Instruct>: Given a web search query, retrieve relevant passages that answer the query\n"
        f"<Query>: How much VRAM does the RTX 4000 have?\n"
    )
    docs = [
        f"<Document>: The NVIDIA RTX 4000 features 16 GB of GDDR6 memory.{suffix}",
        f"<Document>: Sourdough bread fermentation relies on wild lactobacilli and yeast.{suffix}",
    ]

    resp = requests.post(
        f"{BASE_URL}/rerank",
        json={"model": "qwen3-reranker-0.6b", "query": query, "documents": docs},
        timeout=30,
    )
    resp.raise_for_status()
    elapsed = (time.perf_counter() - t0) * 1000

    results = sorted(resp.json()["results"], key=lambda r: r["relevance_score"], reverse=True)
    assert results[0]["index"] == 0, f"Expected doc 0 to rank first, got {results}"
    print(
        f"[PASS] POST /v1/rerank           ({elapsed:6.1f} ms) -> "
        f"top_idx={results[0]['index']}, score_rel={results[0]['relevance_score']:.4f} > "
        f"score_unrel={results[1]['relevance_score']:.4f}"
    )


def test_chat() -> None:
    t0 = time.perf_counter()
    resp = requests.post(
        f"{BASE_URL}/chat/completions",
        json={
            "model": "qwen3-1.7b",
            "messages": [
                {
                    "role": "user",
                    "content": "State the VRAM capacity of an RTX 4000 16GB in one short sentence.",
                }
            ],
            "temperature": 0.6,
            "max_tokens": 1024,
            # Set "enable_thinking": False below to skip <think> reasoning tokens for faster responses
            "chat_template_kwargs": {"enable_thinking": True},
        },
        timeout=60,
    )
    resp.raise_for_status()
    elapsed = (time.perf_counter() - t0) * 1000

    body = resp.json()
    msg = body["choices"][0]["message"]
    content = (msg.get("content") or "").strip()
    reasoning = msg.get("reasoning") or msg.get("reasoning_content")
    usage = body.get("usage", {})
    reasoning_tokens = (usage.get("completion_tokens_details") or {}).get("reasoning_tokens", 0)

    assert content, f"Empty completion content returned (reasoning={reasoning!r})"
    print(
        f"[PASS] POST /v1/chat/completions ({elapsed:6.1f} ms) -> "
        f"total_tokens={usage.get('total_tokens')} (reasoning={reasoning_tokens}) | reply={content!r}"
    )


def main() -> int:
    print(f"Running smoke tests against {BASE_URL}...\n")
    tests = [test_models, test_embeddings, test_rerank, test_chat]
    failures = 0

    for fn in tests:
        try:
            fn()
        except Exception as exc:
            failures += 1
            print(f"[FAIL] {fn.__name__}: {exc}")

    print()
    if failures:
        print(f"Completed with {failures} failure(s).")
        return 1

    print("All 4 vllm-router endpoints passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
