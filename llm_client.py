"""llm_client.py -- Reliable chat-completion client with exponential backoff retry on HTTP 429."""
import os
import time
import requests
import mock_llm

BASE_DELAY = 0.05
MAX_RETRIES = 3
DEFAULT_MODEL = "openai/gpt-4o-mini"


def call_llm(messages, temperature=0.0, max_tokens=300, stats=None):
    """Send chat completion messages with retry on 429 and explicit checks for 401, 404, and finish_reason=='length'."""
    real_url = os.environ.get("LLM_ENDPOINT", "").strip()
    api_key = os.environ.get("LLM_API_KEY", "").strip()

    if real_url:
        if not api_key:
            raise ValueError("LLM_API_KEY environment variable must be set when LLM_ENDPOINT is configured.")
        url = real_url
        headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
        post_fn = requests.post
    else:
        url = mock_llm.URL
        headers = {"Authorization": "Bearer local-offline-token", "Content-Type": "application/json"}
        post_fn = mock_llm.post

    payload = {
        "model": DEFAULT_MODEL,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }

    for attempt in range(MAX_RETRIES + 1):
        if stats is not None:
            stats["total_calls"] = stats.get("total_calls", 0) + 1
        resp = post_fn(url, headers=headers, json=payload, timeout=30)

        if resp.status_code == 200:
            body = resp.json()
            choice = body["choices"][0]
            if choice.get("finish_reason") == "length":
                raise RuntimeError("Completion truncated: finish_reason == 'length'. Increase max_tokens.")
            return choice["message"]["content"]

        if resp.status_code == 429:
            if stats is not None:
                stats["rate_limits"] = stats.get("rate_limits", 0) + 1
            if attempt < MAX_RETRIES:
                time.sleep(BASE_DELAY * (2 ** attempt))
                continue
            raise RuntimeError(f"Rate limit (HTTP 429) persisted after {MAX_RETRIES} retries.")

        if resp.status_code == 401:
            raise PermissionError(f"HTTP 401 Unauthorized: {resp.text}")
        if resp.status_code == 404:
            raise ValueError(f"HTTP 404 Not Found (invalid endpoint URL): {resp.text}")
        raise RuntimeError(f"Unexpected HTTP {resp.status_code}: {resp.text}")
