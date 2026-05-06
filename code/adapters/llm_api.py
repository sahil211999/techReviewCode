"""
Drop-in replacement for Persona-DB's llm_api.py.

Exposes the same `chatbot(input, model=..., response_format=..., batch_size=..., seed=...)`
function signature the rest of the repo imports, but routes calls to the right provider
based on the `model` string prefix:

    gpt*         -> OpenAI Chat Completions
    claude*      -> Anthropic Messages API
    llama*       -> Together AI (Llama endpoint)
    text-embedding-* or embedding request -> OpenAI embeddings (same as original)

This means we do NOT have to modify llm_predict.py, llm_predict_opinionqa.py,
or any of Persona-DB's refinement code to run the Part 1 model-generalization
experiment. We just drop this file in place of the original llm_api.py.

Environment variables expected:
    OPENAI_API_KEY       (required for gpt-* and embeddings)
    ANTHROPIC_API_KEY    (optional, only needed for claude-*)
    TOGETHER_API_KEY     (optional, for llama-* on Together)
    OPENROUTER_API_KEY   (optional; if set, llama-* routes to OpenRouter instead of Together)

Tested against the call shape used in Persona-DB's evaluate.py / llm_predict*.py:https://github.com/chenkaisun/Persona-DB
a single string `input`, expecting a single string back.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from typing import List, Optional, Union

import numpy as np

# 
# Model name constants. Using up-to-date IDs as of April 2026.

DEFAULT_OPENAI_MODEL = "gpt-5.2"
DEFAULT_ANTHROPIC_MODEL = "claude-haiku-4-5-20251001"
DEFAULT_LLAMA_MODEL = "meta-llama/Llama-3.2-90B-Vision-Instruct-Turbo"

OPENAI_EMBED_MODEL = "text-embedding-3-small"

SYSTEM_PROMPT = "You are a helpful assistant."

MAX_RETRIES = 7
RETRY_SLEEP_SEC = 2.0   # base sleep; doubles on each retry for rate-limit errors


def _sleep_for(attempt: int, is_rate_limit: bool) -> None:
    """Exponential backoff for rate limits, flat sleep for transient errors."""
    if is_rate_limit:
        wait = RETRY_SLEEP_SEC * (2 ** attempt)   # 2, 4, 8, 16, 32, 64, 128 s
        print(f"  [rate_limit] backing off {wait:.0f}s before retry {attempt+1}/{MAX_RETRIES}")
    else:
        wait = RETRY_SLEEP_SEC
    time.sleep(wait)


def _is_rate_limit(e: Exception) -> bool:
    """Detect 429 / RateLimitError across openai, anthropic, httpx."""
    name = type(e).__name__.lower()
    if "ratelimit" in name:
        return True
    code = getattr(e, "status_code", None) or getattr(e, "status", None)
    if code == 429:
        return True
    msg = str(e).lower()
    return "rate limit" in msg or "429" in msg



# Helpers
# I had to batch some of the code to process the data in smaller chunks, and also to avoid rate limits
def _batchify(items: List, batch_size: int) -> List[List]:
    """Mirror of utils.utils.batchify, in case we're called before repo setup."""
    return [items[i:i + batch_size] for i in range(0, len(items), batch_size)]


def _is_embedding_request(model: str, input_value) -> bool:
    """Persona-DB calls chatbot() with a list input to request embeddings."""
    if isinstance(input_value, list):
        return True
    if model and "embedding" in model.lower():
        return True
    return False


def _mock_llm_enabled() -> bool:
    v = os.environ.get("PERSONA_DB_MOCK_LLM", "").strip().lower()
    return v in ("1", "true", "yes", "on")


def _mock_embed(inputs: List[str], dim: int = 1536) -> List[List[float]]:
    """Deterministic pseudo-embeddings so retrieval / neighbors behave sanely offline."""
    out: List[List[float]] = []
    for text in inputs:
        vec = np.zeros(dim, dtype=np.float32)
        for i in range(dim):
            h = hashlib.sha256(f"{text}:{i}".encode()).digest()
            vec[i] = (h[i % 32] / 255.0) - 0.5
        n = float(np.linalg.norm(vec))
        if n > 1e-9:
            vec /= n
        out.append(vec.tolist())
    return out


def _mock_chat(prompt: str, response_format: str) -> str:
    """Heuristic stubs so build/predict/graph pipelines run without API credits."""
    if response_format == "json_object":
        if "Extract the product aspects" in prompt:
            return json.dumps(
                {"aspects": ["battery life", "sound quality", "build quality"]}
            )
        if "What aspects would a reviewer typically evaluate" in prompt:
            return json.dumps({"aspects": ["sound quality", "comfort", "durability"]})
        if "Infer 3-5 abstract" in prompt or '"traits"' in prompt:
            return json.dumps(
                {"traits": ["sound-quality-focused", "value-oriented", "durability-minded"]}
            )
        if "anticipatory" in prompt.lower() or "Generate 3" in prompt:
            return json.dumps(
                {
                    "qa": [
                        {"q": "Does this user care about price?", "a": "Yes, often mentions value."},
                        {"q": "Audio quality?", "a": "Prioritizes clarity and bass."},
                        {"q": "Build / materials?", "a": "Notices fit and finish."},
                    ]
                }
            )
        return json.dumps({})

    if "summarize a single product review" in prompt.lower() or prompt.rstrip().endswith(
        "Summary:"
    ):
        return "The reviewer emphasizes performance and reliability in daily use."

    h = int(hashlib.sha256(prompt.encode("utf-8", errors="replace")).hexdigest(), 16)
    rating = (h % 5) + 1
    return f"After brief consideration:\nRating: {rating}"


# ---------------------------------------------------------------------------
# OpenAI chat (GPT-5.2, GPT-4.x, GPT-3.5-turbo, etc.)
# ---------------------------------------------------------------------------
def _openai_chat(prompt: str, model: str, response_format: str, seed: int) -> Optional[str]:
    from openai import OpenAI
    client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])

    # The legacy gpt-3.5 / gpt-4 endpoints support response_format={"type":"json_object"}.
    # GPT-5.x models support it too, but the parameter is nested differently in the
    # Responses API. We stick with Chat Completions for cross-version consistency.
    rf = {"type": response_format} if response_format in ("text", "json_object") else None

    # Temperature=1 matches the original Persona-DB call.
    # gpt-5.x ignores `temperature` but doesn't error.
    for attempt in range(MAX_RETRIES):
        try:
            kwargs = dict(
                model=model,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": prompt},
                ],
                seed=seed,
            )
            if rf is not None:
                kwargs["response_format"] = rf
            # Only pass temperature to pre-5.x models; 5.x fixes it internally.
            if not model.startswith("gpt-5"):
                kwargs["temperature"] = 1
            result = client.chat.completions.create(**kwargs)
            return result.choices[0].message.content
        except Exception as e:
            print(f"[openai_chat] attempt {attempt+1}/{MAX_RETRIES} failed: {e}")
            if getattr(e, "type", "") == "invalid_request_error":
                return None
            _sleep_for(attempt, _is_rate_limit(e))
    return None


# ---------------------------------------------------------------------------
# Anthropic (Claude Haiku 4.5 etc.)
# ---------------------------------------------------------------------------
def _anthropic_chat(prompt: str, model: str, response_format: str, seed: int) -> Optional[str]:
    """
    Claude doesn't use OpenAI's response_format or seed parameters.
    For JSON mode we use a prompt-level instruction and prefill the '{' token,
    which gives deterministic JSON output in practice.
    """
    try:
        from anthropic import Anthropic
    except ImportError:
        raise RuntimeError(
            "anthropic package not installed. "
            "Run: pip install anthropic"
        )

    client = Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"])

    messages = [{"role": "user", "content": prompt}]
    system = SYSTEM_PROMPT
    if response_format == "json_object":
        system += " Respond with a single JSON object and nothing else."
        messages.append({"role": "assistant", "content": "{"})

    for attempt in range(MAX_RETRIES):
        try:
            result = client.messages.create(
                model=model,
                max_tokens=4096,
                system=system,
                messages=messages,
            )
            text = result.content[0].text
            if response_format == "json_object":
                text = "{" + text  # re-attach prefilled token
            return text
        except Exception as e:
            print(f"[anthropic_chat] attempt {attempt+1}/{MAX_RETRIES} failed: {e}")
            _sleep_for(attempt, _is_rate_limit(e))
    return None


# ---------------------------------------------------------------------------
# Together AI (Llama 3.2 etc.) - uses OpenAI-compatible API
# ---------------------------------------------------------------------------
def _openrouter_chat(prompt: str, model: str, response_format: str, seed: int) -> Optional[str]:
    """OpenAI-compatible chat at OpenRouter (use for Llama and other hosted models)."""
    from openai import OpenAI

    key = os.environ.get("OPENROUTER_API_KEY", "").strip()
    if not key:
        return None
    ref = os.environ.get("OPENROUTER_HTTP_REFERER", "").strip()
    title = os.environ.get("OPENROUTER_APP_TITLE", "persona-db-ext").strip()
    default_headers = {}
    if ref:
        default_headers["HTTP-Referer"] = ref
    if title:
        default_headers["X-Title"] = title
    _kw = dict(
        api_key=key,
        base_url=os.environ.get("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1"),
    )
    if default_headers:
        _kw["default_headers"] = default_headers
    client = OpenAI(**_kw)
    for attempt in range(MAX_RETRIES):
        try:
            kwargs = dict(
                model=model,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": prompt},
                ],
                temperature=1,
                seed=seed,
            )
            if response_format in ("text", "json_object"):
                kwargs["response_format"] = {"type": response_format}
            result = client.chat.completions.create(**kwargs)
            return result.choices[0].message.content
        except Exception as e:
            print(f"[openrouter_chat] attempt {attempt+1}/{MAX_RETRIES} failed: {e}")
            _sleep_for(attempt, _is_rate_limit(e))
    return None


def _together_chat(prompt: str, model: str, response_format: str, seed: int) -> Optional[str]:
    from openai import OpenAI
    client = OpenAI(
        api_key=os.environ["TOGETHER_API_KEY"],
        base_url="https://api.together.xyz/v1",
    )
    for attempt in range(MAX_RETRIES):
        try:
            kwargs = dict(
                model=model,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": prompt},
                ],
                temperature=1,
                seed=seed,
            )
            if response_format in ("text", "json_object"):
                kwargs["response_format"] = {"type": response_format}
            result = client.chat.completions.create(**kwargs)
            return result.choices[0].message.content
        except Exception as e:
            print(f"[together_chat] attempt {attempt+1}/{MAX_RETRIES} failed: {e}")
            _sleep_for(attempt, _is_rate_limit(e))
    return None


# ---------------------------------------------------------------------------
# OpenAI embeddings (unchanged behavior from original)
# ---------------------------------------------------------------------------
def _openai_embed(inputs: List[str], batch_size: int) -> Optional[List[List[float]]]:
    from openai import OpenAI
    client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])
    batches = _batchify(inputs, batch_size)
    out = []
    for batch in batches:
        for attempt in range(MAX_RETRIES):
            try:
                result = client.embeddings.create(
                    model=OPENAI_EMBED_MODEL,
                    input=batch,
                )
                out.extend([d.embedding for d in result.data])
                break
            except Exception as e:
                print(f"[openai_embed] attempt {attempt+1}/{MAX_RETRIES} failed: {e}")
                _sleep_for(attempt, _is_rate_limit(e))
        else:
            return None
    return out


# ---------------------------------------------------------------------------
# Public entry point — identical signature to the original llm_api.chatbot
# ---------------------------------------------------------------------------
def chatbot(
    input: Union[str, List[str]],
    model: str = DEFAULT_OPENAI_MODEL,
    response_format: str = "text",
    batch_size: int = 1500,
    seed: int = 42,
):
    """
    Drop-in replacement for Persona-DB's chatbot().

    - If `input` is a list OR `model` contains 'embedding', returns List[List[float]]
      of embedding vectors (OpenAI only, matching original behavior).
    - Otherwise dispatches to the right chat provider by model prefix and
      returns a single string.

    Set PERSONA_DB_MOCK_LLM=1 for deterministic offline stubs (no API keys).
    """
    if _mock_llm_enabled():
        if _is_embedding_request(model, input):
            texts = input if isinstance(input, list) else [input]
            return _mock_embed(texts)
        prompt = input if isinstance(input, str) else str(input)
        return _mock_chat(prompt, response_format)

    if _is_embedding_request(model, input):
        if not isinstance(input, list):
            input = [input]
        return _openai_embed(input, batch_size)

    model_lower = model.lower()
    if model_lower.startswith("gpt"):
        return _openai_chat(input, model, response_format, seed)
    if model_lower.startswith("claude"):
        return _anthropic_chat(input, model, response_format, seed)
    if model_lower.startswith("llama") or "llama" in model_lower:
        if os.environ.get("OPENROUTER_API_KEY", "").strip():
            return _openrouter_chat(input, model, response_format, seed)
        if os.environ.get("TOGETHER_API_KEY", "").strip():
            return _together_chat(input, model, response_format, seed)
        print(
            "[chatbot] llama/* model but neither OPENROUTER_API_KEY nor TOGETHER_API_KEY is set"
        )
        return None

    # Fallback: assume OpenAI-style
    print(f"[chatbot] unknown model prefix '{model}', routing to OpenAI chat")
    return _openai_chat(input, model, response_format, seed)


if __name__ == "__main__":
    # quick smoke test you can run: python llm_api.py
    import sys
    m = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_OPENAI_MODEL
    print(f"Model: {m}")
    print(chatbot("Say 'hello' in one word.", model=m))