"""Minimal streamable-HTTP MCP client.

The deployment's primitives/services speak MCP over streamable HTTP. This module
is deliberately tiny and dependency-free (urllib only), so the skill does not
need generated stubs for every provider it consumes.
"""
from __future__ import annotations

import json
import logging
import time

log = logging.getLogger("object_seek.mcp")


def clean_endpoint(endpoint: str) -> str:
    return (str(endpoint).replace("localhost", "127.0.0.1").rstrip("/"))


def _post_json(base: str, body: dict, timeout_s: float,
               session: dict, depth: int = 0) -> list:
    import urllib.error
    import urllib.parse
    import urllib.request

    payload = json.dumps(body).encode()
    headers = {
        "Content-Type": "application/json",
        "Accept": "application/json, text/event-stream",
    }
    if session.get("id"):
        headers["mcp-session-id"] = session["id"]
    request = urllib.request.Request(base, data=payload, method="POST",
                                     headers=headers)
    try:
        with urllib.request.urlopen(request, timeout=timeout_s) as response:
            session["id"] = response.headers.get("mcp-session-id", session.get("id"))
            raw = response.read().decode("utf-8", "replace")
    except urllib.error.HTTPError as error:
        location = error.headers.get("Location") if error.headers else None
        if location and error.code in (301, 302, 303, 307, 308) and depth < 3:
            return _post_json(urllib.parse.urljoin(base, location), body,
                              timeout_s, session, depth + 1)
        raise

    text = raw.strip()
    if text and not text.startswith(("event:", "data:")):
        try:
            return [json.loads(text)]
        except ValueError:
            return []
    out = []
    for line in raw.splitlines():
        if line.startswith("data: "):
            try:
                out.append(json.loads(line[6:]))
            except ValueError:
                continue
    return out


def call(endpoint: str, tool: str, arguments: dict,
         timeout_s: float = 10.0, client_name: str = "object_seek") -> dict:
    """Call one MCP tool; always returns a dict, never raises."""
    base = clean_endpoint(endpoint)
    if not base.startswith("http"):
        base = "http://" + base
    if not base.endswith("/mcp"):
        base = base.rstrip("/") + "/mcp"
    session: dict = {"id": None}
    try:
        _post_json(base, {
            "jsonrpc": "2.0", "id": 1, "method": "initialize",
            "params": {"protocolVersion": "2024-11-05", "capabilities": {},
                       "clientInfo": {"name": client_name, "version": "0"}},
        }, timeout_s, session)
        _post_json(base, {"jsonrpc": "2.0", "method": "notifications/initialized"},
                   timeout_s, session)
        replies = _post_json(base, {
            "jsonrpc": "2.0", "id": 2, "method": "tools/call",
            "params": {"name": tool, "arguments": arguments},
        }, timeout_s, session)
    except Exception as error:  # noqa: BLE001 - callers only look at the dict
        return {"success": False,
                "detail": f"MCP {tool} 调用失败：{type(error).__name__}: {error}"}

    for reply in replies:
        result = (reply or {}).get("result") or {}
        for item in result.get("content") or []:
            text = item.get("text")
            if not text:
                continue
            try:
                parsed = json.loads(text)
            except ValueError:
                return {"success": result.get("isError") is not True, "detail": text}
            if isinstance(parsed, dict):
                return parsed
            return {"value": parsed}
        structured = result.get("structuredContent")
        if isinstance(structured, dict):
            inner = structured.get("result", structured)
            if isinstance(inner, dict):
                return inner
    # Some primitives (chassis/move, seek/find) answer a long-running call with
    # an empty 202/200 body and stream the result elsewhere.  The call itself
    # completed, so treat it as success instead of a hard failure.
    if not replies:
        return {"success": True, "detail": "empty result (async MCP tool)"}
    return {"success": False, "detail": f"no tool result: {replies!r}"}


def resolve(skill, contract_id: str, timeout_s: float = 10.0) -> str | None:
    """Resolve one MCP capability endpoint via atlas; None when unavailable."""
    from robonix_api import ATLAS

    deadline = time.monotonic() + timeout_s
    last_error = None
    while time.monotonic() < deadline:
        try:
            view = ATLAS.find_unique_capability(contract_id=contract_id,
                                                transport="mcp")
            channel = skill.connect_capability(view, contract_id, "mcp")
            endpoint = getattr(channel, "endpoint", None)
            try:
                channel.close()
            except Exception:  # noqa: BLE001
                pass
            if endpoint:
                return clean_endpoint(endpoint)
            last_error = "atlas 给的端点为空"
        except Exception as error:  # noqa: BLE001 - provider may still be starting
            last_error = f"{type(error).__name__}: {error}"
        time.sleep(1.0)
    log.warning("解析 %s 失败：%s", contract_id, last_error)
    return None
