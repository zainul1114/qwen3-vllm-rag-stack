import argparse
import hashlib
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import requests
from openai import OpenAI
from pypdf import PdfReader
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams

DEFAULT_BASE_URL = "http://localhost:8002/v1"
DEFAULT_QDRANT_PATH = "./qdrant_storage"
DEFAULT_COLLECTION = "my_knowledge_base"

EMBED_MODEL = "qwen3-embedding-0.6b"
RERANK_MODEL = "qwen3-reranker-0.6b"
LLM_MODEL = "qwen3-1.7b"

EMBED_INSTRUCTION = "Given a web search query, retrieve relevant passages that answer the query"
RERANK_PREFIX = (
    '<|im_start|>system\n'
    'Judge whether the Document meets the requirements based on the Query and '
    'the Instruct provided. Note that the answer can only be "yes" or "no".<|im_end|>\n'
    '<|im_start|>user\n'
)
RERANK_SUFFIX = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"

SUPPORTED_EXTENSIONS = {".pdf", ".md", ".txt"}


@dataclass
class RetrievedChunk:
    text: str
    source: str
    page: int | None
    chunk_index: int
    vector_score: float
    rerank_score: float = 0.0


def chunk_text(text: str, chunk_size: int = 800, overlap: int = 150) -> list[str]:
    """Split text into overlapping chunks while respecting paragraph boundaries."""
    cleaned = "\n".join(line.strip() for line in text.splitlines()).strip()
    if not cleaned:
        return []

    paragraphs = [p.strip() for p in cleaned.split("\n\n") if p.strip()]
    chunks: list[str] = []
    current = ""

    for para in paragraphs:
        if len(para) > chunk_size:
            if current:
                chunks.append(current.strip())
                current = ""
            start = 0
            step = max(chunk_size - overlap, 1)
            while start < len(para):
                piece = para[start : start + chunk_size].strip()
                if piece:
                    chunks.append(piece)
                start += step
            continue

        candidate = f"{current}\n\n{para}".strip() if current else para
        if len(candidate) <= chunk_size:
            current = candidate
        else:
            chunks.append(current.strip())
            tail = current[-overlap:].strip() if overlap > 0 else ""
            current = f"{tail}\n\n{para}".strip() if tail else para

    if current.strip():
        chunks.append(current.strip())

    return chunks


def extract_file_sections(file_path: Path) -> list[tuple[str, int | None]]:
    """Return (text, page_number) tuples from .pdf, .md, or .txt files."""
    ext = file_path.suffix.lower()
    if ext == ".pdf":
        reader = PdfReader(str(file_path))
        sections: list[tuple[str, int | None]] = []
        for page_num, page in enumerate(reader.pages, start=1):
            page_text = page.extract_text() or ""
            if page_text.strip():
                sections.append((page_text, page_num))
        return sections

    if ext in {".md", ".txt"}:
        content = file_path.read_text(encoding="utf-8", errors="ignore")
        return [(content, None)] if content.strip() else []

    raise ValueError(f"Unsupported file extension: {ext}")


class QdrantQwenRAG:
    """Persistent local RAG pipeline backed by Qdrant and vllm-router."""

    def __init__(
        self,
        base_url: str = DEFAULT_BASE_URL,
        qdrant_path: str = DEFAULT_QDRANT_PATH,
        collection_name: str = DEFAULT_COLLECTION,
        embed_model: str = EMBED_MODEL,
        rerank_model: str = RERANK_MODEL,
        llm_model: str = LLM_MODEL,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.qdrant_path = qdrant_path
        self.collection_name = collection_name
        self.embed_model = embed_model
        self.rerank_model = rerank_model
        self.llm_model = llm_model

        self.http = requests.Session()
        self.openai = OpenAI(base_url=self.base_url, api_key="EMPTY")
        self.qdrant = QdrantClient(path=self.qdrant_path)

    def _embed_texts(self, texts: list[str], batch_size: int = 16) -> list[list[float]]:
        vectors: list[list[float]] = []
        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]
            resp = self.http.post(
                f"{self.base_url}/embeddings",
                json={"model": self.embed_model, "input": batch},
                timeout=60,
            )
            resp.raise_for_status()
            data = sorted(resp.json()["data"], key=lambda item: item["index"])
            vectors.extend(item["embedding"] for item in data)
        return vectors

    def ensure_collection(self, reset: bool = False) -> None:
        if reset and self.qdrant.collection_exists(self.collection_name):
            self.qdrant.delete_collection(self.collection_name)

        if not self.qdrant.collection_exists(self.collection_name):
            probe_vec = self._embed_texts(["dimension probe"])[0]
            self.qdrant.create_collection(
                collection_name=self.collection_name,
                vectors_config=VectorParams(size=len(probe_vec), distance=Distance.COSINE),
            )

    def collection_count(self) -> int:
        if not self.qdrant.collection_exists(self.collection_name):
            return 0
        return self.qdrant.count(collection_name=self.collection_name, exact=True).count

    def ingest_texts(
        self,
        records: list[dict[str, Any]],
        chunk_size: int = 800,
        overlap: int = 150,
    ) -> int:
        """Chunk, embed, and upsert text records into Qdrant idempotently."""
        self.ensure_collection(reset=False)
        prepared: list[dict[str, Any]] = []

        for rec in records:
            source = str(rec.get("source", "inline"))
            page = rec.get("page")
            chunks = chunk_text(rec["text"], chunk_size=chunk_size, overlap=overlap)
            for idx, chunk in enumerate(chunks):
                digest = hashlib.sha256(f"{source}:{page}:{idx}:{chunk}".encode("utf-8")).hexdigest()
                point_id = str(uuid.uuid5(uuid.NAMESPACE_URL, digest))
                prepared.append(
                    {
                        "id": point_id,
                        "text": chunk,
                        "source": source,
                        "page": page,
                        "chunk_index": idx,
                    }
                )

        if not prepared:
            return 0

        embeddings = self._embed_texts([item["text"] for item in prepared])
        points = [
            PointStruct(
                id=item["id"],
                vector=vec,
                payload={
                    "text": item["text"],
                    "source": item["source"],
                    "page": item["page"],
                    "chunk_index": item["chunk_index"],
                },
            )
            for item, vec in zip(prepared, embeddings)
        ]
        self.qdrant.upsert(collection_name=self.collection_name, points=points)
        return len(points)

    def ingest_path(self, target: str | Path, chunk_size: int = 800, overlap: int = 150) -> int:
        """Ingest a single .pdf/.md/.txt file or recursively ingest a directory."""
        path = Path(target)
        if not path.exists():
            raise FileNotFoundError(f"Path not found: {path}")

        files = (
            [path]
            if path.is_file()
            else sorted(p for p in path.rglob("*") if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS)
        )

        total_chunks = 0
        for file_path in files:
            sections = extract_file_sections(file_path)
            records = [
                {"text": text, "source": file_path.name, "page": page}
                for text, page in sections
            ]
            added = self.ingest_texts(records, chunk_size=chunk_size, overlap=overlap)
            total_chunks += added
            print(f"[INGEST] {file_path.name}: {added} chunks upserted")

        return total_chunks

    def retrieve(self, query: str, top_k: int = 10) -> list[RetrievedChunk]:
        """Run dense vector search in Qdrant using instruction-prefixed query embedding."""
        if self.collection_count() == 0:
            return []

        formatted_query = f"Instruct: {EMBED_INSTRUCTION}\nQuery: {query}"
        query_vec = self._embed_texts([formatted_query])[0]

        hits = self.qdrant.query_points(
            collection_name=self.collection_name,
            query=query_vec,
            limit=top_k,
            with_payload=True,
        ).points

        results: list[RetrievedChunk] = []
        for hit in hits:
            payload = hit.payload or {}
            results.append(
                RetrievedChunk(
                    text=payload.get("text", ""),
                    source=payload.get("source", "unknown"),
                    page=payload.get("page"),
                    chunk_index=payload.get("chunk_index", 0),
                    vector_score=float(hit.score),
                )
            )
        return results

    def rerank(
        self,
        query: str,
        candidates: list[RetrievedChunk],
        top_n: int = 3,
    ) -> list[RetrievedChunk]:
        """Rescore dense candidates with Qwen3-Reranker-0.6B via /v1/rerank."""
        if not candidates:
            return []

        formatted_query = f"{RERANK_PREFIX}<Instruct>: {EMBED_INSTRUCTION}\n<Query>: {query}\n"
        formatted_docs = [f"<Document>: {c.text}{RERANK_SUFFIX}" for c in candidates]

        resp = self.http.post(
            f"{self.base_url}/rerank",
            json={
                "model": self.rerank_model,
                "query": formatted_query,
                "documents": formatted_docs,
                "top_n": min(top_n, len(candidates)),
            },
            timeout=60,
        )
        resp.raise_for_status()

        ranked: list[RetrievedChunk] = []
        for item in resp.json().get("results", []):
            chunk = candidates[item["index"]]
            chunk.rerank_score = float(item["relevance_score"])
            ranked.append(chunk)

        ranked.sort(key=lambda c: c.rerank_score, reverse=True)
        return ranked[:top_n]

    def ask(
        self,
        question: str,
        top_k: int = 10,
        top_n: int = 3,
        enable_thinking: bool = False,
        max_tokens: int = 1024,
    ) -> dict[str, Any]:
        """Execute full 3-stage RAG: Retrieve -> Rerank -> Generate cited response."""
        candidates = self.retrieve(question, top_k=top_k)
        if not candidates:
            return {
                "answer": "Knowledge base is empty. Ingest documents first using --ingest <file_or_dir>.",
                "citations": [],
            }

        top_chunks = self.rerank(question, candidates, top_n=top_n)
        context_blocks: list[str] = []
        for idx, chunk in enumerate(top_chunks, start=1):
            page_tag = f", page {chunk.page}" if chunk.page is not None else ""
            context_blocks.append(f"[{idx}] (Source: {chunk.source}{page_tag})\n{chunk.text}")

        system_prompt = (
            "You are a precise technical assistant. Answer the user's question using ONLY "
            "the numbered context passages below. Cite supporting passages inline using [1], [2], etc. "
            "If the context does not contain the answer, state that clearly."
        )
        user_prompt = f"Context:\n\n" + "\n\n---\n\n".join(context_blocks) + f"\n\nQuestion: {question}"

        completion = self.openai.chat.completions.create(
            model=self.llm_model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.3,
            max_tokens=max_tokens,
            extra_body={"chat_template_kwargs": {"enable_thinking": enable_thinking}},
        )

        msg = completion.choices[0].message
        answer = (msg.content or "").strip()
        return {
            "answer": answer,
            "citations": top_chunks,
        }


def seed_demo_knowledge_base(rag: QdrantQwenRAG) -> None:
    """Populate initial deployment notes if the collection has zero points."""
    demo_docs = [
        {
            "source": "architecture_notes.md",
            "page": None,
            "text": (
                "The single-GPU vLLM production stack runs on a 16 GB NVIDIA RTX 4000 GPU (15.61 GB usable VRAM). "
                "vllm-llm serves Qwen3-1.7B in BF16 with 0.39 gpu-memory-utilization (~6.1 GB) and max-model-len 8192. "
                "vllm-embed serves Qwen3-Embedding-0.6B with 0.27 gpu-memory-utilization (~4.2 GB) and --enforce-eager. "
                "vllm-rerank serves Qwen3-Reranker-0.6B with 0.27 gpu-memory-utilization (~4.2 GB) and --enforce-eager."
            ),
        },
        {
            "source": "networking_guide.md",
            "page": None,
            "text": (
                "All containers communicate over the vllm-net Docker bridge network using dotted .local aliases: "
                "vllm-llm.local:8000, vllm-embed.local:8000, and vllm-rerank.local:8000. "
                "vllm-router exposes a unified OpenAI-compatible API on host port 8002 (/v1/models, /v1/embeddings, "
                "/v1/rerank, and /v1/chat/completions)."
            ),
        },
    ]
    added = rag.ingest_texts(demo_docs)
    print(f"[SEED] Added {added} sample chunks to '{rag.collection_name}' ({rag.qdrant_path}).")


def print_result(result: dict[str, Any]) -> None:
    print("\n=== Answer ===")
    print(result["answer"])
    if result["citations"]:
        print("\n=== Citations ===")
        for idx, c in enumerate(result["citations"], start=1):
            page_info = f", page {c.page}" if c.page is not None else ""
            print(
                f"[{idx}] {c.source}{page_info} "
                f"(rerank={c.rerank_score:.4f}, dense={c.vector_score:.4f})"
            )


def main() -> None:
    parser = argparse.ArgumentParser(description="Persistent Qdrant RAG pipeline via vllm-router")
    parser.add_argument("--url", default=DEFAULT_BASE_URL, help="vllm-router base URL")
    parser.add_argument("--qdrant-path", default=DEFAULT_QDRANT_PATH, help="Local Qdrant storage directory")
    parser.add_argument("--collection", default=DEFAULT_COLLECTION, help="Qdrant collection name")
    parser.add_argument("--ingest", default="", help="Path to a .pdf/.md/.txt file or directory to ingest")
    parser.add_argument("--query", default="", help="Question to ask the RAG pipeline")
    parser.add_argument("--interactive", action="store_true", help="Start interactive Q&A loop")
    parser.add_argument("--top-k", type=int, default=10, help="Dense retrieval candidate count")
    parser.add_argument("--top-n", type=int, default=3, help="Reranked chunks passed to LLM")
    parser.add_argument("--thinking", action="store_true", help="Enable Qwen3 <think> reasoning tokens")
    parser.add_argument("--reset", action="store_true", help="Reset the Qdrant collection before ingesting")
    args = parser.parse_args()

    rag = QdrantQwenRAG(
        base_url=args.url,
        qdrant_path=args.qdrant_path,
        collection_name=args.collection,
    )

    if args.reset:
        rag.ensure_collection(reset=True)
        print(f"[RESET] Cleared collection '{args.collection}'.")

    if args.ingest:
        rag.ingest_path(args.ingest)

    if rag.collection_count() == 0:
        seed_demo_knowledge_base(rag)

    if args.interactive:
        print(f"\nInteractive RAG ready ({rag.collection_count()} chunks indexed). Type 'exit' to quit.")
        while True:
            try:
                user_q = input("\nQuery> ").strip()
            except (EOFError, KeyboardInterrupt):
                break
            if not user_q or user_q.lower() in {"exit", "quit"}:
                break
            res = rag.ask(user_q, top_k=args.top_k, top_n=args.top_n, enable_thinking=args.thinking)
            print_result(res)
        return

    question = args.query or "How is GPU VRAM split across the models and which port does vllm-router use?"
    print(f"\nQuery: {question}")
    res = rag.ask(question, top_k=args.top_k, top_n=args.top_n, enable_thinking=args.thinking)
    print_result(res)


if __name__ == "__main__":
    main()
