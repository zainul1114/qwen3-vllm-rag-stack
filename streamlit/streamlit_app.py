import base64
import hashlib
import hmac
import html
import inspect
import json
import os
import secrets
import textwrap
import time
import urllib.parse
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import requests
import streamlit as st
import streamlit.components.v1 as components
from openai import OpenAI
from pypdf import PdfReader
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams

# ---------------------------------------------------------------------------
# Configuration & Constants (Pinned to Project Directory)
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
DEFAULT_BASE_URL = os.getenv("OPENAI_BASE_URL", "http://localhost:8002/v1")
SESSIONS_FILE = BASE_DIR / "chat_sessions.json"
USERS_FILE = BASE_DIR / "users.json"
BOT_IMAGE_PATH = BASE_DIR / "bot.png"
QDRANT_PATH = str(BASE_DIR / "qdrant_storage")
COLLECTION_NAME = "streamlit_knowledge_base"

LLM_MODEL = "qwen3-1.7b"
EMBED_MODEL = "qwen3-embedding-0.6b"
RERANK_MODEL = "qwen3-reranker-0.6b"

EMBED_INSTRUCTION = "Given a web search query, retrieve relevant passages that answer the query"
RERANK_PREFIX = (
    '<|im_start|>system\n'
    'Judge whether the Document meets the requirements based on the Query and '
    'the Instruct provided. Note that the answer can only be "yes" or "no".<|im_end|>\n'
    '<|im_start|>user\n'
)
RERANK_SUFFIX = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"

# ---------------------------------------------------------------------------
# Custom SVG Icons
# ---------------------------------------------------------------------------
SVG_RECENT_CHATS = (
    '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24">'
    '<circle cx="12" cy="12" r="11" fill="#58b347"/>'
    '<circle cx="12" cy="12" r="6.8" fill="#ffffff"/>'
    '<path d="M8.6 15.1c0-2.7 1.7-4.3 4.4-4.3h1.0V8.6l3.8 3.4-3.8 3.4v-2.2h-.9c-1.7 0-2.8.7-3.4 2.2-.2.4-.6.3-.9-.1-.1-.1-.2-.1-.2-.2z" fill="#58b347"/>'
    '</svg>'
)

SVG_CHAT = (
    '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24">'
    '<path d="M12 2.5C6.75 2.5 2.5 6.45 2.5 11.35c0 2.35.98 4.48 2.58 6.06L3.2 21.2l4.42-1.35c1.34.48 2.82.75 4.38.75 5.25 0 9.5-3.95 9.5-8.85S17.25 2.5 12 2.5z" fill="#29b6f6"/>'
    '<circle cx="8.3" cy="11.4" r="1.45" fill="#ffffff"/>'
    '<circle cx="12.0" cy="11.4" r="1.45" fill="#ffffff"/>'
    '<circle cx="15.7" cy="11.4" r="1.45" fill="#ffffff"/>'
    '</svg>'
)

SVG_SEARCH = (
    '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24">'
    '<circle cx="10.5" cy="10.5" r="6.8" fill="#e0f2fe" stroke="#1e293b" stroke-width="2.3"/>'
    '<path d="M7.8 8.2a4 4 0 0 1 4.2-1.1" fill="none" stroke="#38bdf8" stroke-width="1.8" stroke-linecap="round"/>'
    '<line x1="15.6" y1="15.6" x2="21" y2="21" stroke="#1e293b" stroke-width="2.6" stroke-linecap="round"/>'
    '</svg>'
)

SVG_INTEGRATION = (
    '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24">'
    '<rect x="2.5" y="19.5" width="8.5" height="2.5" rx="0.8" fill="#2563eb" stroke="#182232" stroke-width="1.2"/>'
    '<path d="M5 19.5L3.8 11.5l2.8-.6 1.8 8.6z" fill="#2998d8" stroke="#182232" stroke-width="1.2" stroke-linejoin="round"/>'
    '<path d="M4.5 10.5L12.5 5.2l1.6 2.5-8 5.3z" fill="#2998d8" stroke="#182232" stroke-width="1.2" stroke-linejoin="round"/>'
    '<path d="M13.5 6.2l5.2 3.6-1.2 1.8-5.2-3.6z" fill="#2998d8" stroke="#182232" stroke-width="1.1" stroke-linejoin="round"/>'
    '<circle cx="6.8" cy="18.2" r="2.1" fill="#fbbf24" stroke="#182232" stroke-width="1.2"/>'
    '<circle cx="4.8" cy="11.2" r="2.0" fill="#fbbf24" stroke="#182232" stroke-width="1.2"/>'
    '<circle cx="13.2" cy="6.2" r="2.1" fill="#fbbf24" stroke="#182232" stroke-width="1.2"/>'
    '<circle cx="13.2" cy="6.2" r="0.9" fill="#ef4444"/>'
    '<g transform="rotate(24 18 13)">'
    '<rect x="16.2" y="4.2" width="3.6" height="3.0" rx="0.8" fill="#6d5cae" stroke="#182232" stroke-width="1.1"/>'
    '<rect x="16.2" y="7.2" width="3.6" height="10.2" fill="#2998d8" stroke="#182232" stroke-width="1.1"/>'
    '<polygon points="16.2,17.4 19.8,17.4 18.0,21.2" fill="#f5e6d3" stroke="#182232" stroke-width="1.1" stroke-linejoin="round"/>'
    '<polygon points="17.3,19.8 18.7,19.8 18.0,21.2" fill="#2563eb"/>'
    '</g>'
    '<circle cx="18.2" cy="10.5" r="1.6" fill="#fbbf24" stroke="#182232" stroke-width="1.1"/>'
    '</svg>'
)

SVG_MODEL = (
    '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24">'
    '<line x1="12" y1="6.2" x2="12" y2="8.2" stroke="#0f294a" stroke-width="1.5"/>'
    '<line x1="12" y1="12.2" x2="12" y2="14.2" stroke="#0f294a" stroke-width="1.5"/>'
    '<line x1="7.5" y1="18.2" x2="7.5" y2="20.4" stroke="#0f294a" stroke-width="1.5"/>'
    '<line x1="12" y1="18.2" x2="12" y2="20.4" stroke="#0f294a" stroke-width="1.5"/>'
    '<line x1="16.5" y1="18.2" x2="16.5" y2="20.4" stroke="#0f294a" stroke-width="1.5"/>'
    '<rect x="4" y="2.2" width="16" height="4.2" rx="1.1" fill="#ffb300"/>'
    '<circle cx="6.3" cy="4.3" r="0.85" fill="#0f294a"/>'
    '<circle cx="8.8" cy="4.3" r="0.85" fill="#0f294a"/>'
    '<line x1="11" y1="3.5" x2="18.2" y2="3.5" stroke="#0f294a" stroke-width="1.0"/>'
    '<line x1="11" y1="5.1" x2="18.2" y2="5.1" stroke="#0f294a" stroke-width="1.0"/>'
    '<rect x="4" y="8.2" width="16" height="4.2" rx="1.1" fill="#ff7043"/>'
    '<circle cx="6.3" cy="10.3" r="0.85" fill="#0f294a"/>'
    '<circle cx="8.8" cy="10.3" r="0.85" fill="#0f294a"/>'
    '<line x1="11" y1="9.5" x2="18.2" y2="9.5" stroke="#0f294a" stroke-width="1.0"/>'
    '<line x1="11" y1="11.1" x2="18.2" y2="11.1" stroke="#0f294a" stroke-width="1.0"/>'
    '<rect x="4" y="14.2" width="16" height="4.2" rx="1.1" fill="#ffb300"/>'
    '<circle cx="6.3" cy="16.3" r="0.85" fill="#0f294a"/>'
    '<circle cx="8.8" cy="16.3" r="0.85" fill="#0f294a"/>'
    '<line x1="11" y1="15.5" x2="18.2" y2="15.5" stroke="#0f294a" stroke-width="1.0"/>'
    '<line x1="11" y1="17.1" x2="18.2" y2="17.1" stroke="#0f294a" stroke-width="1.0"/>'
    '<circle cx="7.5" cy="21.4" r="1.35" fill="#ffffff" stroke="#29b6f6" stroke-width="1.3"/>'
    '<circle cx="12" cy="21.4" r="1.35" fill="#ffffff" stroke="#29b6f6" stroke-width="1.3"/>'
    '<circle cx="16.5" cy="21.4" r="1.35" fill="#ffffff" stroke="#29b6f6" stroke-width="1.3"/>'
    '</svg>'
)

SVG_WORKSPACE = (
    '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24">'
    '<g stroke="#0d2556" stroke-width="1.45" stroke-linecap="round" stroke-linejoin="round" fill="none">'
    '<line x1="12" y1="6.2" x2="12" y2="3.5"/><circle cx="12" cy="2.3" r="1.1" fill="#ffffff"/>'
    '<line x1="12" y1="17.8" x2="12" y2="20.5"/><circle cx="12" cy="21.7" r="1.1" fill="#ffffff"/>'
    '<line x1="6.2" y1="12" x2="3.5" y2="12"/><circle cx="2.3" cy="12" r="1.1" fill="#ffffff"/>'
    '<line x1="17.8" y1="12" x2="20.5" y2="12"/><circle cx="21.7" cy="12" r="1.1" fill="#ffffff"/>'
    '<polyline points="8.2,7.5 6.4,5.2 4.6,5.2"/><circle cx="3.5" cy="5.2" r="1.1" fill="#ffffff"/>'
    '<polyline points="15.8,7.5 17.6,5.2 19.4,5.2"/><circle cx="20.5" cy="5.2" r="1.1" fill="#ffffff"/>'
    '<polyline points="8.2,16.5 6.4,18.8 4.6,18.8"/><circle cx="3.5" cy="18.8" r="1.1" fill="#ffffff"/>'
    '<polyline points="15.8,16.5 17.6,18.8 19.4,18.8"/><circle cx="20.5" cy="18.8" r="1.1" fill="#ffffff"/>'
    '<path d="M10.4 6.2h3.2l.4 1.4 1.3.5 1.3-.7 2.2 2.2-.7 1.3.5 1.3 1.4.4v3.2l-1.4.4-.5 1.3.7 1.3-2.2 2.2-1.3-.7-1.3.5-.4 1.4h-3.2l-.4-1.4-1.3-.5-1.3.7-2.2-2.2.7-1.3-.5-1.3-1.4-.4v-3.2l1.4-.4.5-1.3-.7-1.3 2.2-2.2 1.3.7 1.3-.5z" fill="#f8fafc"/>'
    '<circle cx="12" cy="12" r="3.4" fill="#4f7df3"/>'
    '<circle cx="12" cy="12" r="1.4" fill="#ffffff"/>'
    '</g>'
    '</svg>'
)

SVG_CODE = (
    '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24">'
    '<rect x="3" y="3" width="18" height="18" rx="1.5" fill="#ffffff" stroke="#555555" stroke-width="2.2"/>'
    '<polyline points="9.2,9.2 6.4,12 9.2,14.8" fill="none" stroke="#5bc0eb" stroke-width="2.1" stroke-linecap="round" stroke-linejoin="round"/>'
    '<polyline points="14.8,9.2 17.6,12 14.8,14.8" fill="none" stroke="#5bc0eb" stroke-width="2.1" stroke-linecap="round" stroke-linejoin="round"/>'
    '<line x1="13.1" y1="8.6" x2="10.9" y2="15.4" stroke="#5bc0eb" stroke-width="2.0" stroke-linecap="round"/>'
    '</svg>'
)

SVG_EMAIL = (
    '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24">'
    '<polygon points="3,10 12,3 21,10 12,16.5" fill="#5a5a5a"/>'
    '<polygon points="3,10.5 11.2,16.2 3,21" fill="#5bc0eb"/>'
    '<polygon points="21,10.5 12.8,16.2 21,21" fill="#5bc0eb"/>'
    '<polygon points="3.8,21.2 12,15.5 20.2,21.2" fill="#5bc0eb"/>'
    '</svg>'
)

SVG_CONTENT = (
    '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24">'
    '<rect x="7.5" y="4.2" width="9" height="2.1" rx="0.6" fill="#66c2eb"/>'
    '<rect x="5.5" y="7.8" width="13" height="2.1" rx="0.6" fill="#66c2eb"/>'
    '<rect x="3.5" y="11.4" width="17" height="2.1" rx="0.6" fill="#66c2eb"/>'
    '<rect x="7.2" y="15.0" width="9.6" height="2.1" rx="0.6" fill="#66c2eb"/>'
    '<rect x="5.5" y="18.6" width="13" height="2.1" rx="0.6" fill="#66c2eb"/>'
    '</svg>'
)

SVG_REPHRASE = (
    '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24">'
    '<path d="M6.2 14.8A7.2 7.2 0 0 1 16.5 6.4" fill="none" stroke="#5bc0eb" stroke-width="2.5" stroke-linecap="round"/>'
    '<polygon points="18.2,4.2 18.2,8.8 13.8,8.5" fill="#5bc0eb"/>'
    '<path d="M17.8 9.2A7.2 7.2 0 0 1 7.5 17.6" fill="none" stroke="#5a5a5a" stroke-width="2.5" stroke-linecap="round"/>'
    '<polygon points="5.8,19.8 5.8,15.2 10.2,15.5" fill="#5a5a5a"/>'
    '</svg>'
)

USER_ICON_SVG = (
    '<svg width="19" height="19" viewBox="0 0 24 24" fill="none" stroke="#4f46e5" '
    'stroke-width="2.1" stroke-linecap="round" stroke-linejoin="round" style="flex-shrink:0;">'
    '<circle cx="12" cy="8" r="4"/>'
    '<path d="M5 20a7 7 0 0 1 14 0"/>'
    '</svg>'
)


def svg_data_uri(svg_markup: str) -> str:
    return f'url("data:image/svg+xml,{urllib.parse.quote(svg_markup)}")'


def inline_svg(svg_markup: str, size_px: int = 20) -> str:
    return svg_markup.replace(
        "<svg ",
        f'<svg width="{size_px}" height="{size_px}" style="flex-shrink:0;display:block;" ',
        1,
    )


# ---------------------------------------------------------------------------
# Task Modes (Shown in Chat Mode Bar + New Chat Welcome Cards)
# ---------------------------------------------------------------------------
TASK_MODES: dict[str, dict[str, str]] = {
    "code": {
        "svg": SVG_CODE,
        "label": "Code Assistance",
        "desc": "Write, debug, explain programming code, or solve technical problems",
        "placeholder": "Describe the code to write, paste an error to debug, or ask a technical question...",
        "system_prompt": (
            "You are an expert software engineer and code assistant. Provide clean, well-structured, "
            "production-ready code with concise explanations, edge-case notes, and clear debugging steps."
        ),
    },
    "email": {
        "svg": SVG_EMAIL,
        "label": "Email Drafting",
        "desc": "Draft professional emails, responses, letters, or follow-ups",
        "placeholder": "Describe the recipient, purpose, key points, and desired tone (e.g., formal, friendly)...",
        "system_prompt": (
            "You are an executive communication assistant specializing in email drafting. "
            "Always provide a clear Subject line, structured body paragraphs, and an appropriate sign-off "
            "matching the user's requested tone."
        ),
    },
    "summarize": {
        "svg": SVG_CONTENT,
        "label": "Content Summarization",
        "desc": "Summarize articles, research papers, long notes, or documents",
        "placeholder": "Paste text or notes to summarize, or attach a .pdf / .md / .txt file...",
        "system_prompt": (
            "You are a precise content summarization assistant. Distill the provided text or documents into "
            "a concise TL;DR, structured bullet points of key takeaways, and concrete action items or metrics."
        ),
    },
    "rephrase": {
        "svg": SVG_REPHRASE,
        "label": "Rephrasing / Rewriting",
        "desc": "Rewrite, polish, or rephrase text for better clarity and tone",
        "placeholder": "Paste the sentence or paragraph you want rewritten, polished, or adjusted for tone...",
        "system_prompt": (
            "You are an expert editor and writing coach. Rewrite the user's text while preserving its exact meaning. "
            "Provide a primary polished version followed by 2 concise alternatives (Concise and Formal)."
        ),
    },
}


def get_bot_avatar_html(size_px: int = 34) -> str:
    """Use ./bot.png if present on disk; otherwise render the waving AI Bot SVG mascot."""
    if BOT_IMAGE_PATH.exists():
        b64 = base64.b64encode(BOT_IMAGE_PATH.read_bytes()).decode("ascii")
        return (
            f'<img src="data:image/png;base64,{b64}" width="{size_px}" height="{size_px}" '
            f'style="border-radius:8px;object-fit:cover;flex-shrink:0;display:block;" alt="Azile Bot" />'
        )
    return (
        f'<svg width="{size_px}" height="{size_px}" viewBox="0 0 64 64" fill="none" '
        f'style="border-radius:8px;flex-shrink:0;display:block;" xmlns="http://www.w3.org/2000/svg">'
        f'<defs>'
        f'<linearGradient id="azBotCircle" x1="12" y1="8" x2="54" y2="56" gradientUnits="userSpaceOnUse">'
        f'<stop offset="0%" stop-color="#38bdf8"/><stop offset="100%" stop-color="#1d4ed8"/>'
        f'</linearGradient>'
        f'<linearGradient id="azBotBubble" x1="2" y1="3" x2="24" y2="19" gradientUnits="userSpaceOnUse">'
        f'<stop offset="0%" stop-color="#60a5fa"/><stop offset="100%" stop-color="#2563eb"/>'
        f'</linearGradient>'
        f'</defs>'
        f'<rect width="64" height="64" rx="14" fill="#f8fafc"/>'
        f'<path d="M34 9a24 24 0 1 1-19.8 37.5L9.5 58l11.2-3.4A24 24 0 0 1 34 9z" fill="url(#azBotCircle)"/>'
        f'<path d="M4 5h18a3 3 0 0 1 3 3v8a3 3 0 0 1-3 3h-5l-4 3.5V19H4a3 3 0 0 1-3-3V8a3 3 0 0 1 3-3z" fill="url(#azBotBubble)"/>'
        f'<circle cx="8" cy="12" r="1.6" fill="#ffffff"/>'
        f'<circle cx="13" cy="12" r="1.6" fill="#ffffff"/>'
        f'<circle cx="18" cy="12" r="1.6" fill="#ffffff"/>'
        f'<line x1="33" y1="9" x2="33" y2="15" stroke="#1e40af" stroke-width="2.4" stroke-linecap="round"/>'
        f'<circle cx="33" cy="8" r="2.6" fill="#3b82f6"/>'
        f'<rect x="18" y="15" width="30" height="22" rx="10" fill="#ffffff"/>'
        f'<rect x="22" y="19" width="22" height="14" rx="6" fill="#0f172a"/>'
        f'<path d="M25.5 25.5c1.1-1.9 3.1-1.9 4.2 0" stroke="#ffffff" stroke-width="2" stroke-linecap="round"/>'
        f'<path d="M36.3 25.5c1.1-1.9 3.1-1.9 4.2 0" stroke="#ffffff" stroke-width="2" stroke-linecap="round"/>'
        f'<path d="M30.5 29.2c1.5 1.5 3.5 1.5 5 0" stroke="#ffffff" stroke-width="1.8" stroke-linecap="round"/>'
        f'<path d="M21 40c0-3.3 5.4-5 12-5s12 1.7 12 5v11H21V40z" fill="#f8fafc"/>'
        f'<rect x="26" y="41" width="14" height="8.5" rx="4.2" fill="#2563eb"/>'
        f'<text x="33" y="47.5" text-anchor="middle" fill="#ffffff" font-family="sans-serif" font-size="6.8" font-weight="700">AI</text>'
        f'<path d="M45 41l8-8" stroke="#ffffff" stroke-width="4.2" stroke-linecap="round"/>'
        f'<circle cx="53.5" cy="32.5" r="3.4" fill="#1e3a8a"/>'
        f'<path d="M53.5 29.1v-2.6M55.8 30.2l1.8-1.8M56.9 32.5h2.4" stroke="#93c5fd" stroke-width="1.5" stroke-linecap="round"/>'
        f'<path d="M6 48l1.2 2.8L10 52l-2.8 1.2L6 56l-1.2-2.8L2 52l2.8-1.2z" fill="#3b82f6"/>'
        f'<circle cx="57" cy="11" r="2.2" fill="#2563eb"/>'
        f'</svg>'
    )


def render_status_pill(is_online: bool) -> str:
    """Render Online (green pill + right white checkmark knob) / Offline (red pill + left white cross knob)."""
    if is_online:
        return (
            '<div class="status-pill-wrap" title="Online — vLLM Router Connected">'
            '<span class="status-pill status-pill-online">'
            '<span class="status-pill-knob">'
            '<svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="#00b300" '
            'stroke-width="3.6" stroke-linecap="round" stroke-linejoin="round">'
            '<polyline points="20 6 9 17 4 12"/>'
            '</svg>'
            '</span>'
            '</span>'
            '</div>'
        )
    return (
        '<div class="status-pill-wrap" title="Offline — vLLM Router Disconnected">'
        '<span class="status-pill status-pill-offline">'
        '<span class="status-pill-knob">'
        '<svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="#f01400" '
        'stroke-width="3.6" stroke-linecap="round" stroke-linejoin="round">'
        '<line x1="18" y1="6" x2="6" y2="18"/>'
        '<line x1="6" y1="6" x2="18" y2="18"/>'
        '</svg>'
        '</span>'
        '</span>'
        '</div>'
    )


def inject_autoscroll(streaming: bool = False) -> None:
    """Auto-scroll chat pane down during streaming and snap cleanly at completion."""
    if streaming:
        js = """
        <script>
        (function() {
            const doc = window.parent.document;
            const scroller =
                doc.querySelector('[data-testid="stMain"]') ||
                doc.querySelector('section.main') ||
                doc.documentElement;
            if (!scroller) return;

            let userPaused = false;
            const onWheel = (e) => {
                if (e.deltaY < 0) {
                    userPaused = true;
                } else if (scroller.scrollHeight - scroller.scrollTop - scroller.clientHeight < 80) {
                    userPaused = false;
                }
            };
            scroller.addEventListener('wheel', onWheel, { passive: true });

            const scrollDown = () => {
                if (!userPaused) {
                    scroller.scrollTop = scroller.scrollHeight;
                }
            };

            scrollDown();
            const observer = new MutationObserver(() => {
                requestAnimationFrame(scrollDown);
            });
            observer.observe(scroller, { childList: true, subtree: true, characterData: true });

            setTimeout(() => {
                observer.disconnect();
                scroller.removeEventListener('wheel', onWheel);
            }, 90000);
        })();
        </script>
        """
    else:
        js = """
        <script>
        (function() {
            const doc = window.parent.document;
            const scroller =
                doc.querySelector('[data-testid="stMain"]') ||
                doc.querySelector('section.main') ||
                doc.documentElement;
            if (!scroller) return;
            const snap = () => { scroller.scrollTop = scroller.scrollHeight; };
            requestAnimationFrame(snap);
            setTimeout(snap, 60);
            setTimeout(snap, 180);
        })();
        </script>
        """
    components.html(js, height=0, width=0)


# ---------------------------------------------------------------------------
# Authentication & User Store Helpers (PBKDF2-SHA256)
# ---------------------------------------------------------------------------
def hash_password(password: str, salt_hex: str | None = None) -> str:
    salt = salt_hex or secrets.token_hex(16)
    digest = hashlib.pbkdf2_hmac(
        "sha256",
        password.encode("utf-8"),
        bytes.fromhex(salt),
        120_000,
    ).hex()
    return f"{salt}${digest}"


def verify_password(password: str, stored_hash: str) -> bool:
    try:
        salt_hex, expected_digest = stored_hash.split("$", 1)
        candidate = hash_password(password, salt_hex=salt_hex).split("$", 1)[1]
        return hmac.compare_digest(candidate, expected_digest)
    except Exception:
        return False


def load_users() -> dict[str, dict[str, Any]]:
    if USERS_FILE.exists():
        try:
            data = json.loads(USERS_FILE.read_text(encoding="utf-8"))
            if isinstance(data, dict) and data:
                return data
        except Exception:
            pass

    initial_users = {
        "azileadmin": {
            "username": "azileadmin",
            "password_hash": hash_password("AzileAdmin"),
            "role": "admin",
            "created_at": datetime.now(timezone.utc).isoformat(),
        },
        "azileuser": {
            "username": "azileuser",
            "password_hash": hash_password("AzileUser"),
            "role": "user",
            "created_at": datetime.now(timezone.utc).isoformat(),
        },
    }
    save_users(initial_users)
    return initial_users


def save_users(users: dict[str, dict[str, Any]]) -> None:
    USERS_FILE.write_text(json.dumps(users, indent=2), encoding="utf-8")


# ---------------------------------------------------------------------------
# Page Setup & Custom CSS
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Azile Chat · vLLM 3-Model Stack",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = textwrap.dedent(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=EB+Garamond:ital,wght@0,400..800;1,400..800&display=swap');

/* Hide zero-height helper iframes */
iframe[height="0"] {{
    display: none !important;
}}

/* Global EB Garamond Typography */
html, body, .stApp {{
    font-family: "EB Garamond", Georgia, serif !important;
    background-color: #ffffff;
    color: #18181b;
}}
.stApp p,
.stApp li,
.stApp h1,
.stApp h2,
.stApp h3,
.stApp h4,
.stApp label,
.stApp input,
.stApp textarea,
.stApp select,
.stApp button,
.stApp [data-testid="stMarkdownContainer"],
.sidebar-brand-title,
.sidebar-section-label,
.sidebar-sub,
.sidebar-user-chip,
.chat-topbar-title,
.chat-mode-label,
.chat-topbar-badge,
.welcome-hero-title,
.welcome-hero-sub,
.user-bubble,
.user-meta,
.active-mode-banner,
.composer-footer,
.login-title-row,
.login-sub,
.login-footer-note,
.subpage-title {{
    font-family: "EB Garamond", Georgia, serif !important;
}}
.stApp [data-testid="stIconMaterial"],
.stApp .material-symbols-rounded {{
    font-family: 'Material Symbols Rounded' !important;
}}
.stApp pre,
.stApp code {{
    font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace !important;
    font-size: 0.92rem !important;
}}

.stApp [data-testid="stMarkdownContainer"] p,
.stApp [data-testid="stMarkdownContainer"] li {{
    color: #18181b;
    font-size: 1.14rem;
    line-height: 1.62;
}}
.stApp [data-testid="stMarkdownContainer"] h1 {{ font-size: 1.85rem; }}
.stApp [data-testid="stMarkdownContainer"] h2 {{ font-size: 1.55rem; }}
.stApp [data-testid="stMarkdownContainer"] h3 {{ font-size: 1.32rem; }}

header[data-testid="stHeader"] {{
    background-color: transparent !important;
    border-bottom: none !important;
    height: 2.2rem !important;
}}
[data-testid="stMainBlockContainer"],
.stMainBlockContainer,
.main .block-container {{
    padding-top: 0.85rem !important;
    padding-bottom: 1rem !important;
}}

/* Sub-Page Title with Custom Vector Icon */
.subpage-title {{
    display: inline-flex;
    align-items: center;
    gap: 0.6rem;
    font-size: 1.48rem;
    font-weight: 700;
    color: #18181b;
    margin-bottom: 0.75rem;
}}

/* Login Card Styling */
.login-header {{
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
    text-align: center;
    margin-bottom: 1.15rem;
}}
.login-title-row {{
    display: inline-flex;
    align-items: center;
    justify-content: center;
    gap: 0.65rem;
    font-size: 1.78rem;
    font-weight: 700;
    color: #18181b;
}}
.login-sub {{
    font-size: 1.08rem;
    color: #52525b;
    margin-top: 0.35rem;
}}
.login-footer-note {{
    text-align: center;
    font-size: 0.94rem;
    color: #71717a;
    margin-top: 0.75rem;
}}

/* Sidebar container with transform so fixed footer stays scoped inside sidebar */
section[data-testid="stSidebar"] {{
    background-color: #f7f7f8;
    border-right: 1px solid #e4e4e7;
    transform: translateZ(0);
    overflow-x: hidden !important;
}}
section[data-testid="stSidebar"][aria-expanded="false"],
section[data-testid="stSidebar"][aria-expanded="false"] .st-key-sidebar_bottom_footer {{
    display: none !important;
}}
section[data-testid="stSidebar"] [data-testid="stSidebarHeader"] {{
    padding: 0.45rem 0.75rem 0 0.75rem !important;
    min-height: 1.75rem !important;
    height: 1.75rem !important;
}}
section[data-testid="stSidebar"] [data-testid="stSidebarUserContent"] {{
    padding: 0.3rem 0.75rem 3.5rem 0.75rem !important;
}}
section[data-testid="stSidebar"] .block-container {{
    padding: 0.3rem 0.75rem 3.5rem 0.75rem !important;
}}

/* Clean vertical rhythm in sidebar */
section[data-testid="stSidebar"] [data-testid="stVerticalBlock"] {{
    gap: 0.25rem !important;
}}

/* Sidebar Brand Header Row (Azile Chat + Online/Offline Switch Pill) */
section[data-testid="stSidebar"] .st-key-sidebar_brand_header {{
    padding-bottom: 0.55rem !important;
    margin-bottom: 0.45rem !important;
    border-bottom: 1px solid #e4e4e7 !important;
}}
section[data-testid="stSidebar"] .st-key-sidebar_brand_header [data-testid="stHorizontalBlock"] {{
    margin-top: 0 !important;
    align-items: center !important;
    min-height: 2.85rem !important;
}}
section[data-testid="stSidebar"] .st-key-sidebar_brand_header [data-testid="stColumn"],
section[data-testid="stSidebar"] .st-key-sidebar_brand_header [data-testid="column"],
section[data-testid="stSidebar"] .st-key-sidebar_brand_header [data-testid="stElementContainer"],
section[data-testid="stSidebar"] .st-key-sidebar_brand_header [data-testid="stMarkdownContainer"] {{
    width: 100% !important;
    margin: 0 !important;
    padding: 0 !important;
    display: flex !important;
    align-items: center !important;
    height: 2.85rem !important;
}}
.sidebar-brand-title {{
    display: inline-flex;
    align-items: center;
    gap: 0.5rem;
    height: 2.85rem;
    font-size: 1.34rem;
    font-weight: 700;
    color: #18181b;
    white-space: nowrap;
}}

/* Online (Green Checkmark Knob Right) / Offline (Red Cross Knob Left) Toggle Pill */
.status-pill-wrap {{
    display: flex;
    align-items: center;
    justify-content: flex-end;
    width: 100%;
    height: 2.85rem;
}}
.status-pill {{
    display: inline-flex;
    align-items: center;
    width: 3.35rem;
    height: 1.72rem;
    padding: 0 0.22rem;
    border-radius: 999px;
    box-shadow: inset 0 1px 2px rgba(0, 0, 0, 0.14);
    user-select: none;
}}
.status-pill-online {{
    background-color: #00b300;
    justify-content: flex-end;
}}
.status-pill-offline {{
    background-color: #f01400;
    justify-content: flex-start;
}}
.status-pill-knob {{
    display: inline-flex;
    align-items: center;
    justify-content: center;
    width: 1.32rem;
    height: 1.32rem;
    border-radius: 50%;
    background-color: #ffffff;
    box-shadow: 0 1px 3px rgba(0, 0, 0, 0.22);
    flex-shrink: 0;
}}

/* Borderless left-aligned sidebar buttons */
section[data-testid="stSidebar"] button,
section[data-testid="stSidebar"] button[data-testid^="stBaseButton"] {{
    width: 100% !important;
    min-height: 2.15rem !important;
    height: auto !important;
    display: flex !important;
    justify-content: flex-start !important;
    align-items: center !important;
    text-align: left !important;
    border-radius: 8px !important;
    border: none !important;
    background-color: transparent !important;
    color: #27272a !important;
    font-size: 1.06rem !important;
    font-weight: 500 !important;
    padding: 0.34rem 0.55rem !important;
    box-shadow: none !important;
    transition: background-color 0.12s ease;
}}
section[data-testid="stSidebar"] button p,
section[data-testid="stSidebar"] button span {{
    font-size: 1.06rem !important;
    line-height: 1.35 !important;
}}
section[data-testid="stSidebar"] button > div {{
    width: 100% !important;
    display: flex !important;
    justify-content: flex-start !important;
    align-items: center !important;
    text-align: left !important;
}}
section[data-testid="stSidebar"] button:hover,
section[data-testid="stSidebar"] button[data-testid^="stBaseButton"]:hover {{
    background-color: #ecebef !important;
    border: none !important;
}}

/* Active navigation & active chat pill highlight */
section[data-testid="stSidebar"] button[kind="primary"],
section[data-testid="stSidebar"] button[data-testid="stBaseButton-primary"] {{
    background-color: #edeaf4 !important;
    color: #18181b !important;
    font-weight: 700 !important;
}}

/* Custom Vector Icons for Chats, Models, Integrations, Workspace */
section[data-testid="stSidebar"] .st-key-nav_Chats button [data-testid="stMarkdownContainer"] p,
section[data-testid="stSidebar"] .st-key-nav_Models button [data-testid="stMarkdownContainer"] p,
section[data-testid="stSidebar"] .st-key-nav_Integrations button [data-testid="stMarkdownContainer"] p,
section[data-testid="stSidebar"] .st-key-nav_Workspace details > summary [data-testid="stMarkdownContainer"] p {{
    display: inline-flex !important;
    align-items: center !important;
    gap: 0.55rem !important;
    margin: 0 !important;
}}
section[data-testid="stSidebar"] .st-key-nav_Chats button [data-testid="stMarkdownContainer"] p::before,
section[data-testid="stSidebar"] .st-key-nav_Models button [data-testid="stMarkdownContainer"] p::before,
section[data-testid="stSidebar"] .st-key-nav_Integrations button [data-testid="stMarkdownContainer"] p::before,
section[data-testid="stSidebar"] .st-key-nav_Workspace details > summary [data-testid="stMarkdownContainer"] p::before {{
    content: "";
    display: inline-block;
    width: 24px;
    height: 24px;
    flex-shrink: 0;
    background-repeat: no-repeat;
    background-size: contain;
    background-position: center;
}}
section[data-testid="stSidebar"] .st-key-nav_Chats button [data-testid="stMarkdownContainer"] p::before {{
    background-image: {svg_data_uri(SVG_CHAT)};
}}
section[data-testid="stSidebar"] .st-key-nav_Models button [data-testid="stMarkdownContainer"] p::before {{
    background-image: {svg_data_uri(SVG_MODEL)};
}}
section[data-testid="stSidebar"] .st-key-nav_Integrations button [data-testid="stMarkdownContainer"] p::before {{
    background-image: {svg_data_uri(SVG_INTEGRATION)};
}}
section[data-testid="stSidebar"] .st-key-nav_Workspace details > summary [data-testid="stMarkdownContainer"] p::before {{
    background-image: {svg_data_uri(SVG_WORKSPACE)};
}}

/* Borderless compact Workspace expander with arrow icon AFTER "Workspace" */
section[data-testid="stSidebar"] details {{
    border: none !important;
    background: transparent !important;
    box-shadow: none !important;
    margin: 0 !important;
    padding: 0 !important;
}}
section[data-testid="stSidebar"] details > summary {{
    display: flex !important;
    align-items: center !important;
    justify-content: flex-start !important;
    gap: 0.4rem !important;
    list-style: none !important;
    padding: 0.34rem 0.55rem !important;
    min-height: 2.15rem !important;
    border-radius: 8px !important;
    font-size: 1.06rem !important;
    font-weight: 500 !important;
    color: #27272a !important;
}}
section[data-testid="stSidebar"] details > summary p,
section[data-testid="stSidebar"] details > summary span {{
    font-size: 1.06rem !important;
}}
section[data-testid="stSidebar"] details > summary::-webkit-details-marker {{
    display: none !important;
}}
section[data-testid="stSidebar"] .st-key-nav_Workspace details > summary > *:first-child {{
    order: 2 !important;
    margin-left: 0.15rem !important;
}}
section[data-testid="stSidebar"] .st-key-nav_Workspace details > summary > *:last-child {{
    order: 1 !important;
}}
section[data-testid="stSidebar"] details > summary:hover {{
    background-color: #ecebef !important;
}}

/* Search Pill Button Below Workspace (.st-key-sidebar_search_pill) */
section[data-testid="stSidebar"] .st-key-sidebar_search_pill {{
    margin-top: 0.2rem !important;
    margin-bottom: 0.15rem !important;
    padding-left: 0.35rem !important;
}}
section[data-testid="stSidebar"] .st-key-sidebar_search_pill button {{
    width: auto !important;
    min-width: 7.0rem !important;
    height: 2.08rem !important;
    min-height: 2.08rem !important;
    padding: 0 0.9rem !important;
    border: 1.5px solid #27272a !important;
    border-radius: 999px !important;
    background-color: #ffffff !important;
    color: #18181b !important;
    font-size: 1.02rem !important;
    font-weight: 500 !important;
    display: inline-flex !important;
    align-items: center !important;
    justify-content: center !important;
}}
section[data-testid="stSidebar"] .st-key-sidebar_search_pill button p {{
    font-size: 1.02rem !important;
}}
section[data-testid="stSidebar"] .st-key-sidebar_search_pill button:hover {{
    background-color: #f4f4f5 !important;
    border: 1.5px solid #18181b !important;
}}
section[data-testid="stSidebar"] .st-key-sidebar_search_pill button > div {{
    width: auto !important;
    justify-content: center !important;
}}
section[data-testid="stSidebar"] .st-key-sidebar_search_pill button [data-testid="stMarkdownContainer"] p {{
    display: inline-flex !important;
    align-items: center !important;
    gap: 0.42rem !important;
    margin: 0 !important;
    line-height: 1 !important;
}}
section[data-testid="stSidebar"] .st-key-sidebar_search_pill button [data-testid="stMarkdownContainer"] p::before {{
    content: "";
    display: inline-block;
    width: 21px;
    height: 21px;
    flex-shrink: 0;
    background-repeat: no-repeat;
    background-size: contain;
    background-position: center;
    background-image: {svg_data_uri(SVG_SEARCH)};
}}

/* Horizontal rows in sidebar chat list */
section[data-testid="stSidebar"] [data-testid="stHorizontalBlock"] {{
    gap: 0.12rem !important;
    align-items: center !important;
    margin-top: 0.35rem !important;
    position: relative !important;
    z-index: 2 !important;
}}
section[data-testid="stSidebar"] [data-testid="stHorizontalBlock"] div[data-testid="stColumn"]:nth-child(2) button,
section[data-testid="stSidebar"] [data-testid="stHorizontalBlock"] div[data-testid="stColumn"]:nth-child(3) button,
section[data-testid="stSidebar"] [data-testid="stHorizontalBlock"] div[data-testid="column"]:nth-child(2) button,
section[data-testid="stSidebar"] [data-testid="stHorizontalBlock"] div[data-testid="column"]:nth-child(3) button {{
    padding: 0.25rem 0 !important;
    min-height: 1.9rem !important;
    justify-content: center !important;
    text-align: center !important;
    font-size: 0.90rem !important;
    color: #71717a !important;
    border: none !important;
    background: transparent !important;
}}
section[data-testid="stSidebar"] [data-testid="stHorizontalBlock"] div[data-testid="stColumn"]:nth-child(2) button > div,
section[data-testid="stSidebar"] [data-testid="stHorizontalBlock"] div[data-testid="stColumn"]:nth-child(3) button > div,
section[data-testid="stSidebar"] [data-testid="stHorizontalBlock"] div[data-testid="column"]:nth-child(2) button > div,
section[data-testid="stSidebar"] [data-testid="stHorizontalBlock"] div[data-testid="column"]:nth-child(3) button > div {{
    justify-content: center !important;
    text-align: center !important;
}}
section[data-testid="stSidebar"] [data-testid="stHorizontalBlock"] div[data-testid="stColumn"]:nth-child(2) button:hover,
section[data-testid="stSidebar"] [data-testid="stHorizontalBlock"] div[data-testid="stColumn"]:nth-child(3) button:hover {{
    background-color: #e4e4e7 !important;
    color: #18181b !important;
}}

/* Date group header (Recent Chats / Last 7 Days / Older) with Green Forward-Arrow Icon */
.sidebar-section-label {{
    display: inline-flex;
    align-items: center;
    gap: 0.45rem;
    font-size: 0.95rem;
    font-weight: 600;
    color: #52525b;
    line-height: 1.45;
    padding: 0.65rem 0.45rem 0.35rem 0.45rem;
    margin: 0;
    letter-spacing: 0.01em;
    position: relative;
    z-index: 1;
}}
.sidebar-sub {{
    display: block;
    font-size: 0.86rem;
    color: #71717a;
    line-height: 1.3;
    padding: 0.1rem 0 0.45rem 0.55rem;
    margin: 0;
}}

/* Pinned Bottom User & Power-Off Logout Footer (Contained inside Expanded Sidebar) */
section[data-testid="stSidebar"] .st-key-sidebar_bottom_footer {{
    position: fixed !important;
    bottom: 0 !important;
    left: 0 !important;
    right: 0 !important;
    width: 100% !important;
    max-width: 100% !important;
    box-sizing: border-box !important;
    overflow: hidden !important;
    background-color: #f7f7f8 !important;
    border-top: 1px solid #e4e4e7 !important;
    padding: 0.45rem 0.75rem !important;
    z-index: 999 !important;
}}
section[data-testid="stSidebar"] .st-key-sidebar_bottom_footer [data-testid="stHorizontalBlock"] {{
    margin-top: 0 !important;
    align-items: center !important;
    justify-content: space-between !important;
    min-height: 2.05rem !important;
    width: 100% !important;
}}
section[data-testid="stSidebar"] .st-key-sidebar_bottom_footer [data-testid="stColumn"],
section[data-testid="stSidebar"] .st-key-sidebar_bottom_footer [data-testid="column"] {{
    min-width: 0 !important;
    margin: 0 !important;
    padding: 0 !important;
    display: flex !important;
    align-items: center !important;
    height: 2.05rem !important;
}}
section[data-testid="stSidebar"] .st-key-sidebar_bottom_footer [data-testid="stElementContainer"],
section[data-testid="stSidebar"] .st-key-sidebar_bottom_footer [data-testid="stMarkdownContainer"],
section[data-testid="stSidebar"] .st-key-sidebar_bottom_footer div.stButton {{
    width: 100% !important;
    min-width: 0 !important;
    margin: 0 !important;
    padding: 0 !important;
    display: flex !important;
    align-items: center !important;
    height: 2.05rem !important;
}}
section[data-testid="stSidebar"] .st-key-sidebar_bottom_footer button {{
    height: 2.05rem !important;
    min-height: 2.05rem !important;
    width: 100% !important;
    margin: 0 !important;
    padding: 0 0.5rem !important;
    font-size: 0.94rem !important;
    font-weight: 600 !important;
    color: #3f3f46 !important;
    background-color: #ffffff !important;
    border: 1px solid #e4e4e7 !important;
    border-radius: 7px !important;
    display: inline-flex !important;
    align-items: center !important;
    justify-content: center !important;
    text-align: center !important;
}}
section[data-testid="stSidebar"] .st-key-sidebar_bottom_footer button > div {{
    justify-content: center !important;
    align-items: center !important;
    text-align: center !important;
}}
section[data-testid="stSidebar"] .st-key-sidebar_bottom_footer button [data-testid="stMarkdownContainer"] p {{
    display: inline-flex !important;
    align-items: center !important;
    justify-content: center !important;
    gap: 0.32rem !important;
    margin: 0 !important;
    font-size: 0.94rem !important;
    line-height: 1 !important;
    white-space: nowrap !important;
}}
section[data-testid="stSidebar"] .st-key-sidebar_bottom_footer button [data-testid="stMarkdownContainer"] p::before {{
    content: "";
    display: inline-block;
    width: 16px;
    height: 16px;
    flex-shrink: 0;
    background-repeat: no-repeat;
    background-size: contain;
    background-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='%233f3f46' stroke-width='2.2' stroke-linecap='round' stroke-linejoin='round'%3E%3Cpath d='M18.36 6.64a9 9 0 1 1-12.73 0'/%3E%3Cline x1='12' y1='2' x2='12' y2='12'/%3E%3C/svg%3E");
}}
section[data-testid="stSidebar"] .st-key-sidebar_bottom_footer button:hover {{
    background-color: #fee2e2 !important;
    border-color: #fca5a5 !important;
    color: #b91c1c !important;
}}
section[data-testid="stSidebar"] .st-key-sidebar_bottom_footer button:hover [data-testid="stMarkdownContainer"] p {{
    color: #b91c1c !important;
}}
section[data-testid="stSidebar"] .st-key-sidebar_bottom_footer button:hover [data-testid="stMarkdownContainer"] p::before {{
    background-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='%23b91c1c' stroke-width='2.2' stroke-linecap='round' stroke-linejoin='round'%3E%3Cpath d='M18.36 6.64a9 9 0 1 1-12.73 0'/%3E%3Cline x1='12' y1='2' x2='12' y2='12'/%3E%3C/svg%3E");
}}
.sidebar-user-chip {{
    display: inline-flex;
    align-items: center;
    gap: 0.32rem;
    max-width: 100%;
    height: 2.05rem;
    line-height: 2.05rem;
    margin: 0;
    padding: 0;
    font-size: 0.98rem;
    color: #27272a;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
}}
.sidebar-user-name {{
    font-weight: 700;
    overflow: hidden;
    text-overflow: ellipsis;
}}
.role-pill {{
    display: inline-flex;
    align-items: center;
    flex-shrink: 0;
    font-size: 0.68rem;
    font-weight: 700;
    line-height: 1.2;
    padding: 0.12rem 0.38rem;
    border-radius: 999px;
    background: #e0e7ff;
    color: #3730a3;
    text-transform: uppercase;
}}

/* Two-Row Top Header: Row 1 = Chat Name + Flush-Right Pipeline Badge, Row 2 = Chat Mode + 4 Pills */
.st-key-topbar_modes [data-testid="stVerticalBlock"] {{
    gap: 0.5rem !important;
}}
.st-key-topbar_modes [data-testid="stHorizontalBlock"] {{
    align-items: center !important;
    min-height: 2.2rem !important;
}}
.st-key-topbar_modes [data-testid="stColumn"],
.st-key-topbar_modes [data-testid="column"] {{
    display: flex !important;
    align-items: center !important;
}}
.st-key-topbar_modes [data-testid="stElementContainer"],
.st-key-topbar_modes [data-testid="stMarkdown"],
.st-key-topbar_modes [data-testid="stMarkdownContainer"],
.st-key-topbar_modes [data-testid="stMarkdownContainer"] > p,
.st-key-topbar_modes div.stButton {{
    width: 100% !important;
    margin: 0 !important;
    padding: 0 !important;
    display: flex !important;
    align-items: center !important;
}}
.chat-topbar-row1 {{
    display: flex;
    align-items: center;
    justify-content: space-between;
    width: 100%;
    min-height: 2.2rem;
}}
.st-key-topbar_modes button {{
    width: 100% !important;
    height: 2.2rem !important;
    min-height: 2.2rem !important;
    margin: 0 !important;
    padding: 0 0.7rem !important;
    border-radius: 9px !important;
    font-size: 1.00rem !important;
    font-weight: 500 !important;
    border: 1px solid #e4e4e7 !important;
    background-color: #ffffff !important;
    color: #27272a !important;
    box-shadow: 0 1px 2px rgba(0, 0, 0, 0.03) !important;
    white-space: nowrap !important;
    display: inline-flex !important;
    align-items: center !important;
    justify-content: center !important;
}}
.st-key-topbar_modes button p {{
    display: inline-flex !important;
    align-items: center !important;
    justify-content: center !important;
    gap: 0.42rem !important;
    font-size: 1.00rem !important;
    line-height: 1.2 !important;
    margin: 0 !important;
}}
.st-key-topbar_modes button p::before {{
    content: "";
    display: inline-block;
    width: 21px;
    height: 21px;
    flex-shrink: 0;
    background-repeat: no-repeat;
    background-size: contain;
    background-position: center;
}}
.st-key-top_pill_code button p::before {{
    background-image: {svg_data_uri(SVG_CODE)};
}}
.st-key-top_pill_email button p::before {{
    background-image: {svg_data_uri(SVG_EMAIL)};
}}
.st-key-top_pill_summarize button p::before {{
    background-image: {svg_data_uri(SVG_CONTENT)};
}}
.st-key-top_pill_rephrase button p::before {{
    background-image: {svg_data_uri(SVG_REPHRASE)};
}}
.st-key-topbar_modes button:hover {{
    background-color: #f4f4f5 !important;
    border-color: #d4d4d8 !important;
}}
.st-key-topbar_modes button[kind="primary"],
.st-key-topbar_modes button[data-testid="stBaseButton-primary"] {{
    background-color: #eef2ff !important;
    border-color: #6366f1 !important;
    color: #3730a3 !important;
    font-weight: 700 !important;
}}

.topbar-divider {{
    border-bottom: 1px solid #e4e4e7;
    margin-top: 0.6rem;
    margin-bottom: 0.85rem;
}}
.chat-topbar-title {{
    display: inline-flex;
    align-items: center;
    gap: 0.35rem;
    height: 2.2rem;
    line-height: 2.2rem;
    margin: 0;
    padding: 0;
    font-size: 1.22rem;
    font-weight: 600;
    color: #18181b;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
}}
.chat-topbar-title-prefix {{
    color: #71717a;
    font-weight: 500;
}}
.chat-mode-label {{
    display: inline-flex;
    align-items: center;
    height: 2.2rem;
    line-height: 2.2rem;
    margin: 0;
    padding: 0;
    font-size: 1.22rem;
    font-weight: 600;
    color: #71717a;
    white-space: nowrap;
}}
.chat-topbar-badge {{
    display: inline-flex;
    align-items: center;
    margin-left: auto;
    height: 2.2rem;
    font-size: 0.92rem;
    color: #3f3f46;
    background: #f4f4f5;
    border: 1px solid #e4e4e7;
    padding: 0 0.85rem;
    border-radius: 999px;
    white-space: nowrap;
}}

/* Welcome Hero & 4 Multi-Line Stacked Option Cards with Custom SVG Icons (.st-key-welcome_cards) */
.welcome-hero {{
    text-align: center;
    margin-top: 2.1rem;
    margin-bottom: 1.35rem;
}}
.welcome-hero-title {{
    display: inline-flex;
    align-items: center;
    justify-content: center;
    gap: 0.6rem;
    font-size: 1.68rem;
    font-weight: 700;
    color: #18181b;
}}
.welcome-hero-sub {{
    font-size: 1.12rem;
    color: #52525b;
    margin-top: 0.35rem;
}}
.st-key-welcome_cards button {{
    min-height: 11.4rem !important;
    height: 100% !important;
    padding: 1.25rem 1.0rem !important;
    border-radius: 14px !important;
    border: 1px solid #e4e4e7 !important;
    background-color: #ffffff !important;
    color: #18181b !important;
    box-shadow: 0 2px 6px rgba(0, 0, 0, 0.04) !important;
    display: flex !important;
    flex-direction: column !important;
    align-items: center !important;
    justify-content: center !important;
    text-align: center !important;
    white-space: normal !important;
    overflow: visible !important;
    transition: all 0.15s ease !important;
}}
.st-key-welcome_cards button > div,
.st-key-welcome_cards [data-testid="stMarkdownContainer"] {{
    display: flex !important;
    flex-direction: column !important;
    align-items: center !important;
    justify-content: center !important;
    text-align: center !important;
    white-space: normal !important;
    overflow: visible !important;
    text-overflow: clip !important;
    width: 100% !important;
    gap: 0.32rem !important;
}}
.st-key-welcome_cards [data-testid="stMarkdownContainer"]::before {{
    content: "";
    display: block;
    width: 42px;
    height: 42px;
    margin: 0 auto 0.35rem auto;
    flex-shrink: 0;
    background-repeat: no-repeat;
    background-size: contain;
    background-position: center;
}}
.st-key-card_mode_code [data-testid="stMarkdownContainer"]::before {{
    background-image: {svg_data_uri(SVG_CODE)};
}}
.st-key-card_mode_email [data-testid="stMarkdownContainer"]::before {{
    background-image: {svg_data_uri(SVG_EMAIL)};
}}
.st-key-card_mode_summarize [data-testid="stMarkdownContainer"]::before {{
    background-image: {svg_data_uri(SVG_CONTENT)};
}}
.st-key-card_mode_rephrase [data-testid="stMarkdownContainer"]::before {{
    background-image: {svg_data_uri(SVG_REPHRASE)};
}}
.st-key-welcome_cards button:hover {{
    border-color: #a5b4fc !important;
    box-shadow: 0 6px 16px rgba(79, 70, 229, 0.09) !important;
    transform: translateY(-2px);
}}
.st-key-welcome_cards button[kind="primary"],
.st-key-welcome_cards button[data-testid="stBaseButton-primary"] {{
    background-color: #f5f3ff !important;
    border: 2px solid #6366f1 !important;
    box-shadow: 0 6px 16px rgba(79, 70, 229, 0.12) !important;
}}
.st-key-welcome_cards [data-testid="stMarkdownContainer"] p {{
    display: block !important;
    width: 100% !important;
    white-space: normal !important;
    overflow: visible !important;
    text-overflow: clip !important;
    word-wrap: break-word !important;
    text-align: center !important;
    margin: 0 !important;
}}
.st-key-welcome_cards [data-testid="stMarkdownContainer"] p:nth-child(1) {{
    font-size: 1.15rem !important;
    font-weight: 700 !important;
    color: #18181b !important;
    line-height: 1.3 !important;
    margin-bottom: 0.2rem !important;
}}
.st-key-welcome_cards [data-testid="stMarkdownContainer"] p:nth-child(2) {{
    font-size: 1.00rem !important;
    font-weight: 400 !important;
    color: #52525b !important;
    line-height: 1.45 !important;
}}

/* Active Task Mode Pill Banner above Composer */
.active-mode-banner {{
    display: inline-flex;
    align-items: center;
    gap: 0.5rem;
    background-color: #eef2ff;
    border: 1px solid #c7d2fe;
    color: #3730a3;
    font-size: 0.96rem;
    font-weight: 500;
    padding: 0.24rem 0.72rem;
    border-radius: 999px;
}}

/* Right-aligned User Message Bubble */
.user-row {{
    display: flex;
    flex-direction: column;
    align-items: flex-end;
    margin: 0.75rem 0 1rem 0;
    width: 100%;
}}
.user-bubble {{
    background-color: #f4f4f5;
    border: 1px solid #e4e4e7;
    color: #18181b;
    padding: 0.62rem 1.0rem;
    border-radius: 14px;
    max-width: 72%;
    font-size: 1.14rem;
    line-height: 1.58;
    word-wrap: break-word;
    white-space: pre-wrap;
}}
.user-meta {{
    font-size: 0.86rem;
    color: #71717a;
    margin-top: 0.22rem;
    padding-right: 0.2rem;
}}
.user-files-tag {{
    font-size: 0.88rem;
    color: #3f3f46;
    background: #fafafa;
    border: 1px dashed #d4d4d8;
    border-radius: 6px;
    padding: 0.16rem 0.52rem;
    margin-bottom: 0.28rem;
}}

/* Inline Metrics Bar under Assistant Replies */
.metrics-bar {{
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 0.95rem;
    margin-top: 0.45rem;
    margin-bottom: 1rem;
    padding-top: 0.4rem;
    border-top: 1px solid #f1f5f9;
    font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
    font-size: 0.82rem;
    color: #71717a;
}}
.metrics-item strong {{
    color: #27272a;
    font-weight: 600;
}}

/* Sticky Bottom Dock */
[data-testid="stBottom"] {{
    background-color: #ffffff !important;
    border-top: 1px solid #f1f5f9;
}}
[data-testid="stBottomBlockContainer"] {{
    padding-top: 0.35rem !important;
    padding-bottom: 0.95rem !important;
}}
[data-testid="stBottomBlockContainer"] [data-testid="stVerticalBlock"] {{
    gap: 0.25rem !important;
}}
[data-testid="stBottomBlockContainer"] textarea {{
    font-size: 1.08rem !important;
}}
[data-testid="stBottomBlockContainer"] div[data-testid="stPopover"] > button {{
    min-height: 2.05rem !important;
    padding: 0.22rem 0.8rem !important;
    font-size: 0.98rem !important;
    border-radius: 8px !important;
    border: 1px solid #e4e4e7 !important;
    background-color: #ffffff !important;
    color: #27272a !important;
}}
[data-testid="stBottomBlockContainer"] div[data-testid="stPopover"] > button p {{
    font-size: 0.98rem !important;
}}
[data-testid="stBottomBlockContainer"] div[data-testid="stPopover"] > button:hover {{
    background-color: #f4f4f5 !important;
}}

/* Bottom composer helper footer */
.composer-footer {{
    display: flex;
    justify-content: space-between;
    align-items: center;
    font-size: 0.86rem;
    line-height: 1.3;
    color: #71717a;
    margin-top: 0.1rem;
    margin-bottom: 0.2rem;
    padding: 0 0.2rem;
}}
</style>
""").strip()

st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Login Gate (Shown Before Accessing Chat Workspace)
# ---------------------------------------------------------------------------
if "users" not in st.session_state:
    st.session_state.users = load_users()
if "authenticated_user" not in st.session_state:
    st.session_state.authenticated_user = None

if not st.session_state.authenticated_user:
    st.markdown(
        "<style>section[data-testid='stSidebar'],[data-testid='collapsedControl']{display:none !important;}</style>",
        unsafe_allow_html=True,
    )
    st.markdown("<div style='height: 6vh;'></div>", unsafe_allow_html=True)
    _, login_col, _ = st.columns([0.31, 0.38, 0.31])
    with login_col:
        with st.container(border=True):
            st.markdown(
                f'<div class="login-header">'
                f'<div class="login-title-row">{get_bot_avatar_html(52)}<span>Welcome to Azile Chat!</span></div>'
                f'<div class="login-sub">Sign in to access your local 3-model vLLM workspace</div>'
                f'</div>',
                unsafe_allow_html=True,
            )
            with st.form("azile_login_form", clear_on_submit=False):
                username_in = st.text_input("Username", placeholder="Enter username")
                password_in = st.text_input("Password", type="password", placeholder="Enter password")
                submitted = st.form_submit_button("Sign In", type="primary", use_container_width=True)

                if submitted:
                    uname = username_in.strip()
                    user_rec = st.session_state.users.get(uname)
                    if user_rec and verify_password(password_in, user_rec.get("password_hash", "")):
                        st.session_state.authenticated_user = uname
                        st.session_state.pop("active_chat_id", None)
                        st.session_state.nav_page = "Chats"
                        st.rerun()
                    else:
                        st.error("Invalid username or password.")

            st.markdown(
                '<div class="login-footer-note">Azile Chat · Single-GPU vLLM Production Stack (RTX 4000)</div>',
                unsafe_allow_html=True,
            )
    st.stop()

current_user: str = st.session_state.authenticated_user
current_user_role: str = st.session_state.users.get(current_user, {}).get("role", "user")

# ---------------------------------------------------------------------------
# Persistence Helpers (Per-User Chat Sessions)
# ---------------------------------------------------------------------------
def load_sessions() -> dict[str, dict[str, Any]]:
    if SESSIONS_FILE.exists():
        try:
            data = json.loads(SESSIONS_FILE.read_text(encoding="utf-8"))
            if isinstance(data, dict) and data:
                migrated = False
                for sess in data.values():
                    if "owner" not in sess:
                        sess["owner"] = "azileadmin"
                        migrated = True
                if migrated:
                    save_sessions(data)
                return data
        except Exception:
            pass
    return {}


def save_sessions(sessions: dict[str, dict[str, Any]]) -> None:
    SESSIONS_FILE.write_text(json.dumps(sessions, indent=2), encoding="utf-8")


def create_new_session(owner: str, mode: str = "qwen3-1.7b") -> str:
    cid = str(uuid.uuid4())
    st.session_state.sessions[cid] = {
        "id": cid,
        "owner": owner,
        "title": "New Chat",
        "mode": mode,
        "task_mode": None,
        "updated_at": datetime.now(timezone.utc).isoformat(),
        "messages": [],
    }
    st.session_state.active_chat_id = cid
    save_sessions(st.session_state.sessions)
    return cid


def get_user_sessions(sessions: dict[str, dict[str, Any]], owner: str) -> dict[str, dict[str, Any]]:
    return {sid: s for sid, s in sessions.items() if s.get("owner") == owner}


def group_sessions_by_date(
    sessions: dict[str, dict[str, Any]], search_query: str = ""
) -> dict[str, list[dict[str, Any]]]:
    groups: dict[str, list[dict[str, Any]]] = {"Recent Chats": [], "Last 7 Days": [], "Older": []}
    now = datetime.now(timezone.utc)
    q = search_query.strip().lower()

    ordered = sorted(
        sessions.values(),
        key=lambda s: s.get("updated_at", ""),
        reverse=True,
    )
    for sess in ordered:
        if q and q not in sess.get("title", "").lower():
            continue
        try:
            dt = datetime.fromisoformat(sess["updated_at"])
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
        except Exception:
            dt = now
        age_days = (now - dt).total_seconds() / 86400.0
        if age_days <= 1.0:
            groups["Recent Chats"].append(sess)
        elif age_days <= 7.0:
            groups["Last 7 Days"].append(sess)
        else:
            groups["Older"].append(sess)
    return groups


# ---------------------------------------------------------------------------
# Qdrant + 3-Model vLLM Client Helpers
# ---------------------------------------------------------------------------
@st.cache_resource
def get_qdrant_client() -> QdrantClient:
    return QdrantClient(path=QDRANT_PATH)


def chunk_text(text: str, chunk_size: int = 800, overlap: int = 150) -> list[str]:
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
            step = max(chunk_size - overlap, 1)
            for start in range(0, len(para), step):
                piece = para[start : start + chunk_size].strip()
                if piece:
                    chunks.append(piece)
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


def embed_texts(base_url: str, texts: list[str]) -> list[list[float]]:
    vectors: list[list[float]] = []
    for i in range(0, len(texts), 16):
        batch = texts[i : i + 16]
        resp = requests.post(
            f"{base_url.rstrip('/')}/embeddings",
            json={"model": EMBED_MODEL, "input": batch},
            timeout=60,
        )
        resp.raise_for_status()
        ordered = sorted(resp.json()["data"], key=lambda x: x["index"])
        vectors.extend(item["embedding"] for item in ordered)
    return vectors


def ingest_uploaded_files(base_url: str, uploaded_files: list[Any]) -> tuple[int, list[str]]:
    qdrant = get_qdrant_client()
    records: list[dict[str, Any]] = []
    file_names: list[str] = []

    for uf in uploaded_files:
        name = uf.name
        file_names.append(name)
        ext = Path(name).suffix.lower()
        if ext == ".pdf":
            reader = PdfReader(uf)
            for page_idx, page in enumerate(reader.pages, start=1):
                txt = page.extract_text() or ""
                for c_idx, chunk in enumerate(chunk_text(txt)):
                    records.append({"text": chunk, "source": name, "page": page_idx, "chunk_index": c_idx})
        else:
            raw = uf.getvalue().decode("utf-8", errors="ignore")
            for c_idx, chunk in enumerate(chunk_text(raw)):
                records.append({"text": chunk, "source": name, "page": None, "chunk_index": c_idx})

    if not records:
        return 0, file_names

    vectors = embed_texts(base_url, [r["text"] for r in records])
    if not qdrant.collection_exists(COLLECTION_NAME):
        qdrant.create_collection(
            collection_name=COLLECTION_NAME,
            vectors_config=VectorParams(size=len(vectors[0]), distance=Distance.COSINE),
        )

    points = []
    for rec, vec in zip(records, vectors):
        digest = hashlib.sha256(f"{rec['source']}:{rec['page']}:{rec['chunk_index']}:{rec['text']}".encode()).hexdigest()
        points.append(
            PointStruct(
                id=str(uuid.uuid5(uuid.NAMESPACE_URL, digest)),
                vector=vec,
                payload=rec,
            )
        )
    qdrant.upsert(collection_name=COLLECTION_NAME, points=points)
    return len(points), file_names


def retrieve_and_rerank(
    base_url: str,
    query: str,
    top_k: int = 8,
    top_n: int = 3,
) -> tuple[list[dict[str, Any]], float, float]:
    qdrant = get_qdrant_client()
    if not qdrant.collection_exists(COLLECTION_NAME):
        return [], 0.0, 0.0
    if qdrant.count(collection_name=COLLECTION_NAME, exact=True).count == 0:
        return [], 0.0, 0.0

    t0 = time.perf_counter()
    formatted_q = f"Instruct: {EMBED_INSTRUCTION}\nQuery: {query}"
    q_vec = embed_texts(base_url, [formatted_q])[0]
    hits = qdrant.query_points(
        collection_name=COLLECTION_NAME,
        query=q_vec,
        limit=top_k,
        with_payload=True,
    ).points
    embed_ms = (time.perf_counter() - t0) * 1000.0

    if not hits:
        return [], embed_ms, 0.0

    t1 = time.perf_counter()
    candidates = [h.payload or {} for h in hits]
    rerank_query = f"{RERANK_PREFIX}<Instruct>: {EMBED_INSTRUCTION}\n<Query>: {query}\n"
    rerank_docs = [f"<Document>: {c.get('text', '')}{RERANK_SUFFIX}" for c in candidates]

    rr_resp = requests.post(
        f"{base_url.rstrip('/')}/rerank",
        json={
            "model": RERANK_MODEL,
            "query": rerank_query,
            "documents": rerank_docs,
            "top_n": min(top_n, len(candidates)),
        },
        timeout=60,
    )
    rr_resp.raise_for_status()
    rerank_ms = (time.perf_counter() - t1) * 1000.0

    ranked: list[dict[str, Any]] = []
    for item in rr_resp.json().get("results", []):
        doc = dict(candidates[item["index"]])
        doc["rerank_score"] = float(item["relevance_score"])
        ranked.append(doc)
    ranked.sort(key=lambda d: d["rerank_score"], reverse=True)
    return ranked[:top_n], embed_ms, rerank_ms


def check_router_models(base_url: str) -> tuple[bool, list[str]]:
    try:
        r = requests.get(f"{base_url.rstrip('/')}/models", timeout=3)
        r.raise_for_status()
        ids = sorted(m["id"] for m in r.json().get("data", []))
        return True, ids
    except Exception:
        return False, []


# ---------------------------------------------------------------------------
# HTML Rendering Helpers
# ---------------------------------------------------------------------------
def render_user_bubble(content: str, timestamp: str = "", files: list[str] | None = None) -> None:
    files_badge = ""
    if files:
        safe_files = ", ".join(html.escape(f) for f in files)
        files_badge = f'<div class="user-files-tag">📎 {safe_files}</div>'
    safe_content = html.escape(content)
    safe_time = html.escape(timestamp)
    snippet = (
        f'<div class="user-row">'
        f'{files_badge}'
        f'<div class="user-bubble">{safe_content}</div>'
        f'<div class="user-meta">{safe_time}</div>'
        f'</div>'
    )
    st.markdown(snippet, unsafe_allow_html=True)


def render_metrics_bar(metrics: dict[str, Any]) -> str:
    ttft_s = metrics.get("ttft_s", 0.0)
    total_s = metrics.get("total_s", 0.0)
    in_tok = metrics.get("prompt_tokens", 0)
    out_tok = metrics.get("completion_tokens", 0)
    tot_tok = metrics.get("total_tokens", in_tok + out_tok)
    tok_s = metrics.get("tok_per_sec", 0.0)

    extra_rag = ""
    if metrics.get("embed_ms") is not None:
        extra_rag = (
            f'<span class="metrics-item">🔍 Embed: <strong>{metrics["embed_ms"]:.0f}ms</strong> · '
            f'Rerank: <strong>{metrics["rerank_ms"]:.0f}ms</strong></span>'
        )

    return (
        f'<div class="metrics-bar">'
        f'<span class="metrics-item">⏱ TTFT: <strong>{ttft_s:.2f}s</strong></span>'
        f'<span class="metrics-item">⏱ Total Latency: <strong>{total_s:.2f}s</strong></span>'
        f'<span class="metrics-item">↓ In: <strong>{in_tok}</strong></span>'
        f'<span class="metrics-item">↑ Out: <strong>{out_tok}</strong></span>'
        f'<span class="metrics-item"># Total: <strong>{tot_tok}</strong></span>'
        f'<span class="metrics-item">⚡ Speed: <strong>{tok_s:.1f} tok/s</strong></span>'
        f'{extra_rag}'
        f'</div>'
    )


# ---------------------------------------------------------------------------
# Session State Initialization (Scoped to Current Authenticated User)
# ---------------------------------------------------------------------------
if "sessions" not in st.session_state:
    st.session_state.sessions = load_sessions()
if "nav_page" not in st.session_state:
    st.session_state.nav_page = "Chats"
if "renaming_id" not in st.session_state:
    st.session_state.renaming_id = None
if "show_search" not in st.session_state:
    st.session_state.show_search = False
if "scroll_to_bottom" not in st.session_state:
    st.session_state.scroll_to_bottom = False
if "base_url" not in st.session_state:
    st.session_state.base_url = DEFAULT_BASE_URL
if "pipeline_mode" not in st.session_state:
    st.session_state.pipeline_mode = "qwen3-1.7b"
if "enable_thinking" not in st.session_state:
    st.session_state.enable_thinking = False
if "temperature" not in st.session_state:
    st.session_state.temperature = 0.6
if "max_tokens" not in st.session_state:
    st.session_state.max_tokens = 1024
if "top_k" not in st.session_state:
    st.session_state.top_k = 8
if "top_n" not in st.session_state:
    st.session_state.top_n = 3

user_sessions = get_user_sessions(st.session_state.sessions, current_user)
if not user_sessions:
    create_new_session(owner=current_user, mode=st.session_state.pipeline_mode)
    user_sessions = get_user_sessions(st.session_state.sessions, current_user)

if "active_chat_id" not in st.session_state or st.session_state.active_chat_id not in user_sessions:
    st.session_state.active_chat_id = next(iter(user_sessions))

active_chat = st.session_state.sessions[st.session_state.active_chat_id]
active_chat.setdefault("task_mode", None)

# ---------------------------------------------------------------------------
# Compact Left Sidebar
# ---------------------------------------------------------------------------
with st.sidebar:
    brand_box = st.container(key="sidebar_brand_header")
    with brand_box:
        h_title, h_status = st.columns([0.65, 0.35], gap="small", vertical_alignment="center")
        with h_title:
            st.markdown(
                f'<div class="sidebar-brand-title">'
                f'{get_bot_avatar_html(52)}<span>Azile Chat</span></div>',
                unsafe_allow_html=True,
            )
        with h_status:
            router_ok, _ = check_router_models(st.session_state.base_url)
            st.markdown(render_status_pill(router_ok), unsafe_allow_html=True)

    if st.button("＋  New Chat", key="btn_new_chat", use_container_width=True):
        create_new_session(owner=current_user, mode=st.session_state.pipeline_mode)
        st.session_state.nav_page = "Chats"
        st.rerun()

    for nav_label in ["Chats", "Models", "Integrations"]:
        is_current = st.session_state.nav_page == nav_label
        if st.button(
            nav_label,
            key=f"nav_{nav_label}",
            type="primary" if is_current else "secondary",
            use_container_width=True,
        ):
            st.session_state.nav_page = nav_label
            st.rerun()

    with st.container(key="nav_Workspace"):
        with st.expander("Workspace", expanded=False):
            st.session_state.base_url = st.text_input("vLLM Router URL", value=st.session_state.base_url)
            st.session_state.enable_thinking = st.toggle(
                "Enable Qwen3 <think> mode",
                value=st.session_state.enable_thinking,
                help="When enabled, Qwen3-1.7B emits internal reasoning tokens before the final answer.",
            )
            st.session_state.temperature = st.slider("Temperature", 0.0, 1.5, float(st.session_state.temperature), 0.1)
            st.session_state.max_tokens = st.slider("Max Output Tokens", 128, 4096, int(st.session_state.max_tokens), 128)
            st.session_state.top_k = st.slider("RAG Dense Top-K", 3, 20, int(st.session_state.top_k), 1)
            st.session_state.top_n = st.slider("RAG Rerank Top-N", 1, 8, int(st.session_state.top_n), 1)

            if current_user_role == "admin":
                st.markdown("---")
                st.caption("Admin: Add / Reset User")
                new_u = st.text_input("Username", key="admin_new_u", placeholder="username")
                new_p = st.text_input("Password", type="password", key="admin_new_p", placeholder="password")
                new_r = st.selectbox("Role", ["user", "admin"], key="admin_new_r")
                if st.button("Save User", key="admin_save_user", use_container_width=True):
                    if new_u.strip() and new_p:
                        st.session_state.users[new_u.strip()] = {
                            "username": new_u.strip(),
                            "password_hash": hash_password(new_p),
                            "role": new_r,
                            "created_at": datetime.now(timezone.utc).isoformat(),
                        }
                        save_users(st.session_state.users)
                        st.success(f"Saved user `{new_u.strip()}`.")
                    else:
                        st.warning("Enter both username and password.")

    # Search Pill Button Below Workspace (Above Recent Chats)
    search_pill_box = st.container(key="sidebar_search_pill")
    with search_pill_box:
        if st.button("Search", key="toggle_search", help="Filter recent chats"):
            st.session_state.show_search = not st.session_state.show_search
            st.rerun()

    search_text = ""
    if st.session_state.show_search:
        search_text = st.text_input(
            "Filter chats",
            placeholder="Type to filter chats...",
            label_visibility="collapsed",
            key="sidebar_search",
        )

    # Date-Grouped Chat History (Recent Chats / Last 7 Days / Older)
    recent_badge_svg = inline_svg(SVG_RECENT_CHATS, size_px=21)
    grouped = group_sessions_by_date(user_sessions, search_query=search_text)
    for group_name in ["Recent Chats", "Last 7 Days", "Older"]:
        items = grouped[group_name]
        if not items:
            continue
        st.markdown(
            f'<div class="sidebar-section-label">{recent_badge_svg}<span>{group_name}</span></div>',
            unsafe_allow_html=True,
        )
        for sess in items:
            sid = sess["id"]
            is_active = sid == st.session_state.active_chat_id and st.session_state.nav_page == "Chats"
            try:
                date_str = datetime.fromisoformat(sess["updated_at"]).strftime("%b %d")
            except Exception:
                date_str = "Today"

            if st.session_state.renaming_id == sid:
                new_title = st.text_input(
                    "Rename chat", value=sess["title"], key=f"rename_in_{sid}", label_visibility="collapsed"
                )
                r_col1, r_col2 = st.columns(2, gap="small")
                if r_col1.button("Save", key=f"save_ren_{sid}", use_container_width=True):
                    sess["title"] = new_title.strip() or sess["title"]
                    st.session_state.renaming_id = None
                    save_sessions(st.session_state.sessions)
                    st.rerun()
                if r_col2.button("Cancel", key=f"canc_ren_{sid}", use_container_width=True):
                    st.session_state.renaming_id = None
                    st.rerun()
            else:
                col_title, col_edit, col_del = st.columns([0.70, 0.15, 0.15], gap="small", vertical_alignment="center")
                if col_title.button(
                    f"{sess['title'][:22]}",
                    key=f"sel_{sid}",
                    type="primary" if is_active else "secondary",
                    use_container_width=True,
                ):
                    st.session_state.active_chat_id = sid
                    st.session_state.nav_page = "Chats"
                    st.session_state.scroll_to_bottom = True
                    st.rerun()
                if col_edit.button("✏️", key=f"edit_{sid}", help="Rename chat", use_container_width=True):
                    st.session_state.renaming_id = sid
                    st.rerun()
                if col_del.button("🗑️", key=f"del_{sid}", help="Delete chat", use_container_width=True):
                    del st.session_state.sessions[sid]
                    remaining = get_user_sessions(st.session_state.sessions, current_user)
                    if not remaining:
                        create_new_session(owner=current_user, mode=st.session_state.pipeline_mode)
                    elif st.session_state.active_chat_id == sid:
                        st.session_state.active_chat_id = next(iter(remaining))
                    save_sessions(st.session_state.sessions)
                    st.rerun()
                st.markdown(
                    f'<div class="sidebar-sub">{html.escape(sess.get("mode", LLM_MODEL))} · {date_str}</div>',
                    unsafe_allow_html=True,
                )

    # Bottom-pinned User Icon + Username + Role (Left) & Power-Off Logout Button (Right)
    footer_box = st.container(key="sidebar_bottom_footer")
    with footer_box:
        f_user, f_logout = st.columns([0.58, 0.42], gap="small", vertical_alignment="center")
        with f_user:
            safe_user = html.escape(current_user)
            safe_role = html.escape(current_user_role)
            st.markdown(
                f'<div class="sidebar-user-chip">'
                f'{USER_ICON_SVG}'
                f'<span class="sidebar-user-name">{safe_user}</span>'
                f'<span class="role-pill">{safe_role}</span>'
                f'</div>',
                unsafe_allow_html=True,
            )
        with f_logout:
            if st.button("Logout", key="btn_logout", use_container_width=True):
                st.session_state.authenticated_user = None
                st.session_state.pop("active_chat_id", None)
                st.rerun()

# ---------------------------------------------------------------------------
# Sub-Page 1: Models Playground & Live Health
# ---------------------------------------------------------------------------
if st.session_state.nav_page == "Models":
    st.markdown(
        f'<div class="subpage-title">{inline_svg(SVG_MODEL, 34)}<span>vLLM Router — Active Models (Port 8002)</span></div>',
        unsafe_allow_html=True,
    )
    ok, models = check_router_models(st.session_state.base_url)
    if ok:
        st.success(f"Connected to `{st.session_state.base_url}` — {len(models)} models registered: `{', '.join(models)}`")
    else:
        st.error(f"Cannot reach `{st.session_state.base_url}`. Verify `docker compose ps` shows `vllm-router` up.")

    tab_emb, tab_rr = st.tabs(["Embeddings Tester (qwen3-embedding-0.6b)", "Reranker Tester (qwen3-reranker-0.6b)"])
    with tab_emb:
        q_txt = st.text_input("Query Text", value="How much VRAM does the RTX 4000 have?")
        d1_txt = st.text_input("Passage A", value="The NVIDIA RTX 4000 has 16 GB GDDR6 memory (15.61 GB usable).")
        d2_txt = st.text_input("Passage B", value="Sourdough bread rises using wild yeast fermentation.")
        if st.button("Compute Embeddings & Cosine Similarity"):
            t0 = time.perf_counter()
            vecs = embed_texts(
                st.session_state.base_url, [f"Instruct: {EMBED_INSTRUCTION}\nQuery: {q_txt}", d1_txt, d2_txt]
            )
            ms = (time.perf_counter() - t0) * 1000.0
            dot1 = sum(a * b for a, b in zip(vecs[0], vecs[1]))
            dot2 = sum(a * b for a, b in zip(vecs[0], vecs[2]))
            st.metric("Embedding Latency", f"{ms:.1f} ms", f"Dim: {len(vecs[0])}")
            st.write({"Similarity (Passage A)": round(dot1, 4), "Similarity (Passage B)": round(dot2, 4)})

    with tab_rr:
        rq_txt = st.text_input("Rerank Query", value="Which port does vllm-router listen on?")
        rd_lines = st.text_area(
            "Candidate Documents (one per line)",
            value="vllm-router listens on host port 8002 and routes OpenAI requests.\nQwen3-1.7B uses 39% GPU memory.\nBananas are rich in potassium.",
        )
        if st.button("Run Cross-Encoder Reranker"):
            docs = [line.strip() for line in rd_lines.splitlines() if line.strip()]
            t0 = time.perf_counter()
            resp = requests.post(
                f"{st.session_state.base_url.rstrip('/')}/rerank",
                json={
                    "model": RERANK_MODEL,
                    "query": f"{RERANK_PREFIX}<Instruct>: {EMBED_INSTRUCTION}\n<Query>: {rq_txt}\n",
                    "documents": [f"<Document>: {d}{RERANK_SUFFIX}" for d in docs],
                },
                timeout=30,
            )
            resp.raise_for_status()
            ms = (time.perf_counter() - t0) * 1000.0
            st.metric("Rerank Latency", f"{ms:.1f} ms", f"{len(docs)} candidates")
            st.json(resp.json().get("results", []))
    st.stop()

# ---------------------------------------------------------------------------
# Sub-Page 2: Integrations (Qdrant Vector Knowledge Base)
# ---------------------------------------------------------------------------
if st.session_state.nav_page == "Integrations":
    st.markdown(
        f'<div class="subpage-title">{inline_svg(SVG_INTEGRATION, 34)}<span>Integrations — Local Qdrant Vector Store</span></div>',
        unsafe_allow_html=True,
    )
    qdrant = get_qdrant_client()
    count = qdrant.count(collection_name=COLLECTION_NAME, exact=True).count if qdrant.collection_exists(COLLECTION_NAME) else 0
    st.info(f"Storage Path: `{QDRANT_PATH}` · Collection: `{COLLECTION_NAME}` · Indexed Chunks: **{count}**")

    up_files = st.file_uploader(
        "Upload `.pdf`, `.md`, or `.txt` files into Qdrant", type=["pdf", "md", "txt"], accept_multiple_files=True
    )
    c1, c2 = st.columns(2)
    if c1.button("Ingest Uploaded Files", disabled=not up_files):
        added, names = ingest_uploaded_files(st.session_state.base_url, up_files)
        st.success(f"Ingested {added} chunks from {', '.join(names)}.")
        st.rerun()
    if c2.button("Clear Qdrant Collection"):
        if qdrant.collection_exists(COLLECTION_NAME):
            qdrant.delete_collection(COLLECTION_NAME)
        st.warning("Cleared Qdrant collection.")
        st.rerun()
    st.stop()

# ---------------------------------------------------------------------------
# Two-Row Top Header Bar
# Row 1: Chat name : <Title>              | Flush-Right Pipeline Badge
# Row 2: Chat Mode: [Code Assistance] [Email Drafting] [Content Summarization] [Rephrasing / Rewriting]
# ---------------------------------------------------------------------------
qdrant = get_qdrant_client()
indexed_chunks = (
    qdrant.count(collection_name=COLLECTION_NAME, exact=True).count
    if qdrant.collection_exists(COLLECTION_NAME)
    else 0
)

topbar_wrap = st.container(key="topbar_modes")
with topbar_wrap:
    # Row 1: Chat Name (Left) + Flush-Right Pipeline Badge (Right)
    st.markdown(
        f'<div class="chat-topbar-row1">'
        f'<div class="chat-topbar-title">'
        f'<span class="chat-topbar-title-prefix">Chat name :</span>&nbsp;'
        f'<span>{html.escape(active_chat["title"])}</span>'
        f'</div>'
        f'<span class="chat-topbar-badge">Pipeline:&nbsp;<strong>{html.escape(st.session_state.pipeline_mode)}</strong>&nbsp;·&nbsp;'
        f'Qdrant Chunks:&nbsp;<strong>{indexed_chunks}</strong></span>'
        f'</div>',
        unsafe_allow_html=True,
    )

    # Row 2: Chat Mode Label + 4 Full-Width Interactive Mode Pills
    m_lbl, m_c1, m_c2, m_c3, m_c4 = st.columns(
        [0.14, 0.195, 0.185, 0.235, 0.245],
        gap="small",
        vertical_alignment="center",
    )
    with m_lbl:
        st.markdown('<div class="chat-mode-label">Chat Mode:</div>', unsafe_allow_html=True)

    mode_cols = [("code", m_c1), ("email", m_c2), ("summarize", m_c3), ("rephrase", m_c4)]
    for m_key, col_obj in mode_cols:
        m_cfg = TASK_MODES[m_key]
        is_selected = active_chat.get("task_mode") == m_key
        with col_obj:
            if st.button(
                m_cfg["label"],
                key=f"top_pill_{m_key}",
                type="primary" if is_selected else "secondary",
                use_container_width=True,
            ):
                active_chat["task_mode"] = None if is_selected else m_key
                save_sessions(st.session_state.sessions)
                st.rerun()

st.markdown('<div class="topbar-divider"></div>', unsafe_allow_html=True)

# Scrollable chat history + welcome cards area
chat_container = st.container()

# ---------------------------------------------------------------------------
# Sticky Bottom Dock: Chat Input on top, Tools + Model Selector + Footer below
# ---------------------------------------------------------------------------
supports_chat_file = "accept_file" in inspect.signature(st.chat_input).parameters
bottom_dock = st._bottom if hasattr(st, "_bottom") else st.container()

current_task_key = active_chat.get("task_mode")
dynamic_placeholder = (
    TASK_MODES[current_task_key]["placeholder"]
    if current_task_key in TASK_MODES
    else "Send a message..."
)

with bottom_dock:
    if current_task_key in TASK_MODES:
        m_info = TASK_MODES[current_task_key]
        mode_svg_inline = inline_svg(m_info["svg"], size_px=20)
        b_col1, b_col2 = st.columns([0.86, 0.14], gap="small", vertical_alignment="center")
        with b_col1:
            st.markdown(
                f'<div class="active-mode-banner">{mode_svg_inline} <strong>{m_info["label"]}</strong> mode active — tailored prompt & response format enabled</div>',
                unsafe_allow_html=True,
            )
        with b_col2:
            if st.button("✕ Clear Mode", key="clear_task_mode", use_container_width=True):
                active_chat["task_mode"] = None
                save_sessions(st.session_state.sessions)
                st.rerun()

    if supports_chat_file:
        user_submission = st.chat_input(
            dynamic_placeholder,
            accept_file="multiple",
            file_type=["pdf", "md", "txt"],
            key="main_chat_input",
        )
    else:
        user_submission = st.chat_input(dynamic_placeholder, key="main_chat_input")

    ctrl_left, ctrl_mid, ctrl_right = st.columns([0.24, 0.46, 0.30], gap="small", vertical_alignment="center")
    with ctrl_left:
        with st.popover("➕ Tools", use_container_width=True):
            st.session_state.enable_thinking = st.checkbox(
                "Qwen3 Thinking Mode (<think>)",
                value=st.session_state.enable_thinking,
                key="pop_think",
            )
            if not supports_chat_file:
                fallback_files = st.file_uploader(
                    "Attach .pdf / .md / .txt",
                    type=["pdf", "md", "txt"],
                    accept_multiple_files=True,
                    key="fallback_uploader",
                )
                if fallback_files and st.button("Ingest Attached Files"):
                    added, names = ingest_uploaded_files(st.session_state.base_url, fallback_files)
                    st.success(f"Ingested {added} chunks from {', '.join(names)}")
    with ctrl_mid:
        mode_text = "💭 Thinking: ON" if st.session_state.enable_thinking else "⚡ Fast Direct Mode"
        st.markdown(
            f'<div style="font-size:0.95rem;color:#71717a;padding-left:0.25rem;">{mode_text} · 3-Model Stack Ready</div>',
            unsafe_allow_html=True,
        )
    with ctrl_right:
        selected_mode = st.selectbox(
            "Model / Pipeline",
            options=["qwen3-1.7b", "rag-3model (Embed + Rerank + LLM)"],
            index=0 if st.session_state.pipeline_mode == "qwen3-1.7b" else 1,
            label_visibility="collapsed",
            key="mode_selector",
        )
        st.session_state.pipeline_mode = "qwen3-1.7b" if selected_mode.startswith("qwen3-1.7b") else "rag-3model"

    footer_html = (
        '<div class="composer-footer">'
        '<span>Keep this tab open. Background runs are not available for this chat.</span>'
        '<span>Drop files (.pdf, .md, .txt) · Enter to send</span>'
        '</div>'
    )
    st.markdown(footer_html, unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Process New User Prompt & Render Chat Container
# ---------------------------------------------------------------------------
pending_generation = False
if user_submission:
    if isinstance(user_submission, str):
        prompt_text = user_submission.strip()
        attached_files = []
    else:
        prompt_text = (user_submission.text or "").strip()
        attached_files = list(user_submission.files or [])

    ingested_names: list[str] = []
    if attached_files:
        with st.spinner("Embedding & indexing attached documents via qwen3-embedding-0.6b..."):
            chunks_added, ingested_names = ingest_uploaded_files(st.session_state.base_url, attached_files)
            if chunks_added > 0:
                st.session_state.pipeline_mode = "rag-3model"

    if not prompt_text and ingested_names:
        prompt_text = f"Summarize the key points from the uploaded document(s): {', '.join(ingested_names)}"

    if prompt_text:
        now_time = datetime.now().strftime("%H:%M")
        if not active_chat["messages"]:
            active_chat["title"] = prompt_text[:56] + ("..." if len(prompt_text) > 56 else "")

        active_chat["mode"] = st.session_state.pipeline_mode
        active_chat["updated_at"] = datetime.now(timezone.utc).isoformat()
        active_chat["messages"].append(
            {
                "role": "user",
                "content": prompt_text,
                "timestamp": now_time,
                "files": ingested_names,
            }
        )
        save_sessions(st.session_state.sessions)
        pending_generation = True

with chat_container:
    # Show Welcome Hero + 4 Stacked Option Cards when starting a New Chat
    if not active_chat["messages"] and not pending_generation:
        st.markdown(
            f'<div class="welcome-hero">'
            f'<div class="welcome-hero-title">{get_bot_avatar_html(48)}<span>Welcome to Azile Chat!</span></div>'
            f'<div class="welcome-hero-sub">Select an option to start or type below:</div>'
            f'</div>',
            unsafe_allow_html=True,
        )
        _, center_col, _ = st.columns([0.08, 0.84, 0.08])
        with center_col:
            cards_box = st.container(key="welcome_cards")
            with cards_box:
                card_cols = st.columns(4, gap="medium")
                for idx, (m_key, m_cfg) in enumerate(TASK_MODES.items()):
                    is_selected = active_chat.get("task_mode") == m_key
                    card_label = f"**{m_cfg['label']}**\n\n{m_cfg['desc']}"
                    with card_cols[idx]:
                        if st.button(
                            card_label,
                            key=f"card_mode_{m_key}",
                            type="primary" if is_selected else "secondary",
                            use_container_width=True,
                        ):
                            active_chat["task_mode"] = None if is_selected else m_key
                            if m_key == "summarize" and indexed_chunks > 0:
                                st.session_state.pipeline_mode = "rag-3model"
                            save_sessions(st.session_state.sessions)
                            st.rerun()

    # Render Existing Messages
    for msg in active_chat["messages"]:
        if msg["role"] == "user":
            render_user_bubble(
                content=msg["content"],
                timestamp=msg.get("timestamp", ""),
                files=msg.get("files"),
            )
        else:
            if msg.get("reasoning"):
                with st.expander("💭 Reasoning (<think>)", expanded=False):
                    st.markdown(msg["reasoning"])
            st.markdown(msg["content"])
            if msg.get("citations"):
                with st.expander(f"📚 Retrieved & Reranked Sources ({len(msg['citations'])})", expanded=False):
                    for idx, c in enumerate(msg["citations"], start=1):
                        pg = f", p.{c['page']}" if c.get("page") else ""
                        st.markdown(
                            f"**[{idx}] {c['source']}{pg}** (rerank score: `{c['rerank_score']:.4f}`)\n> {c['text'][:280]}..."
                        )
            if msg.get("metrics"):
                st.markdown(render_metrics_bar(msg["metrics"]), unsafe_allow_html=True)

    # Stream New Assistant Reply with Automatic Scroll-Down
    if pending_generation:
        latest_user_prompt = active_chat["messages"][-1]["content"]
        citations: list[dict[str, Any]] = []
        embed_ms: float | None = None
        rerank_ms: float | None = None

        api_messages: list[dict[str, str]] = []

        task_key = active_chat.get("task_mode")
        if task_key in TASK_MODES:
            api_messages.append({"role": "system", "content": TASK_MODES[task_key]["system_prompt"]})

        if st.session_state.pipeline_mode == "rag-3model":
            citations, embed_ms, rerank_ms = retrieve_and_rerank(
                st.session_state.base_url,
                latest_user_prompt,
                top_k=st.session_state.top_k,
                top_n=st.session_state.top_n,
            )
            if citations:
                ctx_lines = []
                for idx, c in enumerate(citations, start=1):
                    pg = f", page {c['page']}" if c.get("page") else ""
                    ctx_lines.append(f"[{idx}] (Source: {c['source']}{pg})\n{c['text']}")
                api_messages.append(
                    {
                        "role": "system",
                        "content": (
                            "Answer the question using ONLY the numbered context passages below. "
                            "Cite sources inline using [1], [2], etc.\n\nContext:\n" + "\n\n---\n\n".join(ctx_lines)
                        ),
                    }
                )

        for m in active_chat["messages"][-8:]:
            api_messages.append({"role": m["role"], "content": m["content"]})

        client = OpenAI(base_url=st.session_state.base_url, api_key="EMPTY")
        t_start = time.perf_counter()
        first_token_t: float | None = None
        full_content = ""
        full_reasoning = ""
        chunk_count = 0
        prompt_tokens = 0
        completion_tokens = 0
        total_tokens = 0

        stream_placeholder = st.empty()
        metrics_placeholder = st.empty()
        inject_autoscroll(streaming=True)

        stream = client.chat.completions.create(
            model=LLM_MODEL,
            messages=api_messages,
            temperature=st.session_state.temperature,
            max_tokens=st.session_state.max_tokens,
            stream=True,
            stream_options={"include_usage": True},
            extra_body={"chat_template_kwargs": {"enable_thinking": st.session_state.enable_thinking}},
        )

        for chunk in stream:
            if getattr(chunk, "usage", None):
                prompt_tokens = chunk.usage.prompt_tokens or 0
                completion_tokens = chunk.usage.completion_tokens or 0
                total_tokens = chunk.usage.total_tokens or (prompt_tokens + completion_tokens)

            if not chunk.choices:
                continue

            delta = chunk.choices[0].delta
            r_piece = getattr(delta, "reasoning", None) or getattr(delta, "reasoning_content", None) or ""
            c_piece = delta.content or ""

            if r_piece or c_piece:
                if first_token_t is None:
                    first_token_t = time.perf_counter()
                chunk_count += 1
                full_reasoning += r_piece
                full_content += c_piece
                stream_placeholder.markdown(full_content + "▌")

        t_end = time.perf_counter()
        stream_placeholder.markdown(full_content)

        ttft_s = (first_token_t - t_start) if first_token_t else (t_end - t_start)
        total_s = t_end - t_start

        if prompt_tokens == 0:
            prompt_tokens = max(1, sum(len(m["content"]) // 4 for m in api_messages))
        if completion_tokens == 0:
            completion_tokens = max(1, chunk_count)
        if total_tokens == 0:
            total_tokens = prompt_tokens + completion_tokens

        gen_duration = max(total_s - ttft_s, 1e-3)
        tok_per_sec = completion_tokens / gen_duration

        metrics_data = {
            "ttft_s": round(ttft_s, 2),
            "total_s": round(total_s, 2),
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": total_tokens,
            "tok_per_sec": round(tok_per_sec, 1),
            "embed_ms": round(embed_ms, 1) if embed_ms is not None else None,
            "rerank_ms": round(rerank_ms, 1) if rerank_ms is not None else None,
        }
        metrics_placeholder.markdown(render_metrics_bar(metrics_data), unsafe_allow_html=True)

        active_chat["messages"].append(
            {
                "role": "assistant",
                "content": full_content,
                "reasoning": full_reasoning.strip(),
                "citations": citations,
                "metrics": metrics_data,
            }
        )
        active_chat["updated_at"] = datetime.now(timezone.utc).isoformat()
        save_sessions(st.session_state.sessions)
        st.session_state.scroll_to_bottom = True
        st.rerun()

# One-shot snap to end of completed response after rerun, then stop
if st.session_state.scroll_to_bottom:
    st.session_state.scroll_to_bottom = False
    inject_autoscroll(streaming=False)
