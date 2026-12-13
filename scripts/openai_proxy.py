#!/usr/bin/env python3
"""Minimal local Anthropic Messages -> OpenAI Chat Completions proxy for NVIDIA NIM & OpenAI-compatible endpoints."""
import json
import os
import random
import sys
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

UPSTREAM_URL = os.environ.get("OPENAI_PROXY_UPSTREAM", "https://integrate.api.nvidia.com/v1/chat/completions").strip()
UPSTREAM_KEY = os.environ.get("OPENAI_PROXY_API_KEY", "").strip()
FORCED_MODEL = os.environ.get("OPENAI_PROXY_MODEL", "").strip()
PORT = int(os.environ.get("OPENAI_PROXY_PORT", "4100"))


def _flatten_text(val):
    if isinstance(val, str):
        return val
    if isinstance(val, list):
        parts = []
        for item in val:
            if isinstance(item, dict) and item.get("type") == "text":
                parts.append(item.get("text", ""))
            elif isinstance(item, str):
                parts.append(item)
        return "\n".join(p for p in parts if p)
    return ""


def _convert_image_source(src):
    if not isinstance(src, dict):
        return None
    if src.get("type") == "base64" and src.get("data"):
        mt = src.get("media_type") or "image/png"
        return {"type": "image_url", "image_url": {"url": f"data:{mt};base64,{src['data']}"}}
    if src.get("type") == "url" and src.get("url"):
        return {"type": "image_url", "image_url": {"url": src["url"]}}
    return None


def anthropic_to_openai(req):
    oai_msgs = []
    sys_txt = _flatten_text(req.get("system"))
    if sys_txt:
        oai_msgs.append({"role": "system", "content": sys_txt})

    for msg in req.get("messages") or []:
        role = msg.get("role", "user")
        content = msg.get("content")
        if isinstance(content, str):
            oai_msgs.append({"role": role, "content": content})
            continue
        if not isinstance(content, list):
            continue

        if role == "assistant":
            text_parts = []
            tool_calls = []
            for blk in content:
                if not isinstance(blk, dict):
                    continue
                btype = blk.get("type")
                if btype == "text":
                    if blk.get("text"):
                        text_parts.append(blk["text"])
                elif btype == "tool_use":
                    tool_calls.append({
                        "id": blk.get("id") or f"call_{len(tool_calls)+1}",
                        "type": "function",
                        "function": {
                            "name": blk.get("name", ""),
                            "arguments": json.dumps(blk.get("input") if isinstance(blk.get("input"), dict) else {}),
                        },
                    })
            m_out = {"role": "assistant", "content": "\n".join(text_parts) if text_parts else None}
            if tool_calls:
                m_out["tool_calls"] = tool_calls
            oai_msgs.append(m_out)
        else:
            # User turn: may contain tool_result blocks (with nested images!) and/or text/image blocks
            tool_msgs = []
            user_parts = []
            for blk in content:
                if not isinstance(blk, dict):
                    continue
                btype = blk.get("type")
                if btype == "text" and blk.get("text"):
                    user_parts.append({"type": "text", "text": blk["text"]})
                elif btype == "image":
                    img = _convert_image_source(blk.get("source"))
                    if img:
                        user_parts.append(img)
                elif btype == "tool_result":
                    t_content = blk.get("content")
                    t_texts = []
                    if isinstance(t_content, str):
                        t_texts.append(t_content)
                    elif isinstance(t_content, list):
                        for sub in t_content:
                            if isinstance(sub, dict) and sub.get("type") == "text":
                                t_texts.append(sub.get("text", ""))
                            elif isinstance(sub, dict) and sub.get("type") == "image":
                                img = _convert_image_source(sub.get("source"))
                                if img:
                                    user_parts.append(img)
                                    t_texts.append("[Screenshot image attached in user message below]")
                            elif isinstance(sub, str):
                                t_texts.append(sub)
                    tool_msgs.append({
                        "role": "tool",
                        "tool_call_id": blk.get("tool_use_id") or "call_1",
                        "content": "\n".join(t_texts) or "OK",
                    })
            oai_msgs.extend(tool_msgs)
            if user_parts:
                if len(user_parts) == 1 and user_parts[0].get("type") == "text":
                    oai_msgs.append({"role": "user", "content": user_parts[0]["text"]})
                else:
                    oai_msgs.append({"role": "user", "content": user_parts})

    model = FORCED_MODEL or req.get("model") or "nvidia/nemotron-3.5-super-vl-120b-a12b"
    raw_max = int(req.get("max_tokens") or 2048)
    oai_req = {
        "model": model,
        "messages": oai_msgs,
        "max_tokens": max(64, min(raw_max, 4096)),
        "stream": False,
    }
    if req.get("temperature") is not None:
        oai_req["temperature"] = req["temperature"]

    tools = []
    for t in req.get("tools") or []:
        if not isinstance(t, dict) or not t.get("name"):
            continue
        schema = dict(t.get("input_schema") or {"type": "object", "properties": {}})
        schema.pop("$schema", None)
        tools.append({
            "type": "function",
            "function": {
                "name": t["name"],
                "description": (t.get("description") or "")[:1024],
                "parameters": schema,
            },
        })
    if tools:
        oai_req["tools"] = tools
        tc = req.get("tool_choice")
        if isinstance(tc, dict):
            tt = tc.get("type")
            if tt == "auto":
                oai_req["tool_choice"] = "auto"
            elif tt == "any":
                oai_req["tool_choice"] = "required"
            elif tt == "tool" and tc.get("name"):
                oai_req["tool_choice"] = {"type": "function", "function": {"name": tc["name"]}}
    return oai_req, model


def openai_to_anthropic(oai_resp, req_model):
    choices = oai_resp.get("choices") or []
    choice = choices[0] if choices else {}
    msg = choice.get("message") or {}
    finish = choice.get("finish_reason") or "stop"
    usage = oai_resp.get("usage") or {}

    blocks = []
    txt = msg.get("content")
    if isinstance(txt, str) and txt:
        blocks.append({"type": "text", "text": txt})

    tool_calls = msg.get("tool_calls") or []
    for tc in tool_calls:
        fn = tc.get("function") or {}
        raw_args = fn.get("arguments") or "{}"
        try:
            parsed_args = json.loads(raw_args) if isinstance(raw_args, str) else dict(raw_args)
        except Exception:
            parsed_args = {}
        blocks.append({
            "type": "tool_use",
            "id": tc.get("id") or f"toolu_{int(time.time()*1000)}_{len(blocks)}",
            "name": fn.get("name") or "",
            "input": parsed_args if isinstance(parsed_args, dict) else {},
        })

    if not blocks:
        blocks.append({"type": "text", "text": ""})

    stop_reason = "tool_use" if (finish == "tool_calls" or tool_calls) else ("max_tokens" if finish == "length" else "end_turn")
    return {
        "id": oai_resp.get("id") or f"msg_{int(time.time()*1000)}",
        "type": "message",
        "role": "assistant",
        "model": req_model,
        "content": blocks,
        "stop_reason": stop_reason,
        "stop_sequence": None,
        "usage": {
            "input_tokens": int(usage.get("prompt_tokens") or 0),
            "output_tokens": int(usage.get("completion_tokens") or 0),
        },
    }


def call_upstream(oai_req):
    data = json.dumps(oai_req).encode("utf-8")
    headers = {
        "Authorization": f"Bearer {UPSTREAM_KEY}",
        "Content-Type": "application/json",
        "Accept": "application/json",
    }
    delays = [2, 5, 10, 15, 20, 30, 45]
    for attempt in range(len(delays) + 1):
        req = urllib.request.Request(UPSTREAM_URL, data=data, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=120) as resp:
                return 200, json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            raw = ""
            try:
                raw = e.read().decode("utf-8", errors="replace")
            except Exception:
                pass
            if e.code == 402 or "insufficient" in raw.lower() or "quota" in raw.lower() or "out of credits" in raw.lower():
                sys.stderr.write(f"[openai_proxy] QUOTA_EXHAUSTED HTTP {e.code}: {raw[:300]}\n")
                sys.stderr.flush()
                return e.code, raw
            if e.code in (429, 502, 503, 504) and attempt < len(delays):
                wait = delays[attempt] + random.uniform(0.3, 1.8)
                sys.stderr.write(f"[openai_proxy] HTTP {e.code}, retrying in {wait:.1f}s...\n")
                sys.stderr.flush()
                time.sleep(wait)
                continue
            return e.code, raw
        except Exception as e:
            if attempt < len(delays):
                time.sleep(delays[attempt])
                continue
            return 502, str(e)


class ProxyHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *args):
        return

    def _send_json(self, status, obj):
        body = json.dumps(obj).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path.startswith("/health"):
            self._send_json(200, {"ok": True})
        else:
            self._send_json(404, {"error": "not found"})

    def do_POST(self):
        length = int(self.headers.get("Content-Length") or 0)
        raw_body = self.rfile.read(length) if length > 0 else b"{}"
        try:
            req = json.loads(raw_body.decode("utf-8"))
        except Exception:
            self._send_json(400, {"type": "error", "error": {"type": "invalid_request_error", "message": "Invalid JSON"}})
            return

        if self.path.startswith("/v1/messages/count_tokens"):
            approx = max(1, len(raw_body) // 4)
            self._send_json(200, {"input_tokens": approx})
            return

        if not self.path.startswith("/v1/messages"):
            self._send_json(404, {"type": "error", "error": {"type": "not_found_error", "message": f"Unknown path {self.path}"}})
            return

        oai_req, req_model = anthropic_to_openai(req)
        code, upstream = call_upstream(oai_req)
        if code != 200 or not isinstance(upstream, dict):
            err_type = "rate_limit_error" if code == 429 else ("authentication_error" if code in (401, 403) else "api_error")
            msg = str(upstream)[:500]
            sys.stderr.write(f"[openai_proxy] upstream error HTTP {code}: {msg}\n")
            sys.stderr.flush()
            self._send_json(code if code >= 400 else 502, {
                "type": "error",
                "error": {"type": err_type, "message": f"API Error: {code} {msg}"},
            })
            return

        ant_msg = openai_to_anthropic(upstream, req_model)
        if not req.get("stream"):
            self._send_json(200, ant_msg)
            return

        # Emit clean Anthropic SSE stream
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "close")
        self.end_headers()

        def emit(ev, data):
            payload = f"event: {ev}\ndata: {json.dumps(data)}\n\n".encode("utf-8")
            self.wfile.write(payload)
            self.wfile.flush()

        start_msg = dict(ant_msg)
        start_msg["content"] = []
        start_msg["stop_reason"] = None
        emit("message_start", {"type": "message_start", "message": start_msg})

        for idx, blk in enumerate(ant_msg["content"]):
            if blk["type"] == "text":
                emit("content_block_start", {"type": "content_block_start", "index": idx, "content_block": {"type": "text", "text": ""}})
                if blk.get("text"):
                    emit("content_block_delta", {"type": "content_block_delta", "index": idx, "delta": {"type": "text_delta", "text": blk["text"]}})
                emit("content_block_stop", {"type": "content_block_stop", "index": idx})
            elif blk["type"] == "tool_use":
                emit("content_block_start", {
                    "type": "content_block_start",
                    "index": idx,
                    "content_block": {"type": "tool_use", "id": blk["id"], "name": blk["name"], "input": {}},
                })
                emit("content_block_delta", {
                    "type": "content_block_delta",
                    "index": idx,
                    "delta": {"type": "input_json_delta", "partial_json": json.dumps(blk.get("input") or {})},
                })
                emit("content_block_stop", {"type": "content_block_stop", "index": idx})

        emit("message_delta", {
            "type": "message_delta",
            "delta": {"stop_reason": ant_msg["stop_reason"], "stop_sequence": None},
            "usage": {"output_tokens": ant_msg["usage"]["output_tokens"]},
        })
        emit("message_stop", {"type": "message_stop"})


if __name__ == "__main__":
    srv = ThreadingHTTPServer(("127.0.0.1", PORT), ProxyHandler)
    srv.serve_forever()
