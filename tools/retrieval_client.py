"""Async client for the retrieval server. Never raises: every failure becomes error text."""
from __future__ import annotations

import httpx


def route_url(default_url: str, agent_data=None) -> str:
    tools_kwargs = getattr(agent_data, "tools_kwargs", None) or {}
    return tools_kwargs.get("base_url") or default_url


def _request(name: str, args: dict):
    if not isinstance(args, dict):
        return None, f"Error: args must be a dict, not {type(args).__name__}."
    if name in ("semantic_search", "keyword_search"):
        query = args.get("query")
        if not isinstance(query, str) or not query.strip():
            return None, f"Error: {name} needs a non-empty 'query' string."
        return (f"/{name}", {"queries": [query], "k": 5}), None
    if name == "read_chunk":
        raw = args.get("chunk_id")
        if isinstance(raw, (bool, float)):
            return None, f"Error: {raw!r} is not a chunk id. Give a number."
        try:
            chunk_id = int(raw)
        except (TypeError, ValueError, OverflowError):
            return None, f"Error: {raw!r} is not a chunk id. Give a number."
        return ("/read_chunk", {"chunk_ids": [chunk_id]}), None
    return None, f"Error: unknown tool '{name}'."


async def call_retrieval(client, base_url, name, args, timeout=180.0, retries=1):
    """(text, hits, ok)"""
    request, error = _request(name, args or {})
    if error:
        return error, [], False
    path, payload = request
    last = None
    for attempt in range(retries + 1):
        try:
            response = await client.post(base_url + path, json=payload, timeout=timeout)
            if 400 <= response.status_code < 500:
                return f"Error: the retrieval server returned HTTP {response.status_code}.", [], False
            if response.status_code >= 500:
                if attempt < retries:
                    last = f"HTTP {response.status_code}"
                    continue
                return f"Error: the retrieval server returned HTTP {response.status_code}.", [], False
            result = response.json()["results"][0]
            text = result["text"]
            return text, result.get("hits", []), not text.startswith("Error:")
        except httpx.TransportError as exc:
            last = exc
            if attempt >= retries:
                return f"Error: the retrieval server did not respond ({type(exc).__name__}).", [], False
        except Exception as exc:
            return f"Error: the retrieval server did not respond ({type(exc).__name__}).", [], False
    return f"Error: the retrieval server did not respond ({last}).", [], False
