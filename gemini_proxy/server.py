"""
Gemini CLI <-> Portkey Proxy

Translates Google's native Gemini API format to OpenAI-compatible format
and routes through Portkey's AI gateway for full gateway features
(fallbacks, caching, rate limits, observability).

Data flow:
  Gemini CLI  --(Google format)-->  this proxy  --(OpenAI format)-->  Portkey  -->  Google API

Install & run:
  uv tool install .          # install globally
  gpk                        # start with env vars
  gpk --port 9000            # override port via CLI

Then in .zshrc:
  export GOOGLE_GEMINI_BASE_URL="http://localhost:8787"

All options can be set via CLI flags or environment variables (flags take precedence).
Run `gpk --help` for details.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import re
import sys
import uuid
from dataclasses import dataclass, field

from aiohttp import ClientResponse, ClientSession, TCPConnector, web

from . import __version__

# ---------------------------------------------------------------------------
# Config (mutable – overridden by CLI args in main())
# ---------------------------------------------------------------------------

PORTKEY_API_KEY: str = ""
PORTKEY_PROVIDER: str = ""
GOOGLE_API_KEY: str = ""
PORTKEY_BASE_URL: str = "https://api.portkey.ai"
PORT: int = 8787

logger = logging.getLogger("gpk")

# ---------------------------------------------------------------------------
# Shared HTTP client
# ---------------------------------------------------------------------------

_session: ClientSession | None = None


async def get_session() -> ClientSession:
    global _session
    if _session is None or _session.closed:
        _session = ClientSession(connector=TCPConnector(limit=30))
    return _session


async def close_session(_app: web.Application) -> None:
    global _session
    if _session and not _session.closed:
        await _session.close()
        _session = None


# ===================================================================
# REQUEST TRANSLATION: Google Gemini format -> OpenAI format
# ===================================================================


def _generate_call_id() -> str:
    return f"call_{uuid.uuid4().hex[:24]}"


def _normalize_params(params: dict | None) -> dict:
    """Ensure tool parameters are always type 'object'.

    Vertex AI strictly requires functionDeclaration parameters to have
    type: "object". Tools with no arguments (like list_directory) may
    have empty or missing parameters -- we normalize them here.
    """
    if not params:
        return {"type": "object", "properties": {}}
    if params.get("type") != "object":
        params = dict(params)
        params["type"] = "object"
        if "properties" not in params:
            params["properties"] = {}
    return params


def translate_request(body: dict, model: str, stream: bool) -> dict:
    """Translate a Google Gemini API request body to OpenAI chat completion format."""

    messages: list[dict] = []

    # --- system instruction -> system message ---
    sys_inst = body.get("systemInstruction")
    if sys_inst:
        text = "".join(p.get("text", "") for p in sys_inst.get("parts", []))
        if text:
            messages.append({"role": "system", "content": text})

    # Track generated tool_call IDs so function responses can reference them
    tool_call_ids: dict[str, str] = {}  # function_name -> call_id

    # --- contents -> messages ---
    for content in body.get("contents", []):
        role = content.get("role", "user")
        parts = content.get("parts", [])

        if role == "model":
            _translate_model_message(parts, messages, tool_call_ids)
        else:
            _translate_user_message(parts, messages, tool_call_ids)

    # --- build OpenAI request ---
    result: dict = {
        "model": model,
        "messages": messages,
        "stream": stream,
    }

    if stream:
        result["stream_options"] = {"include_usage": True}

    # --- generationConfig -> top-level params ---
    gen = body.get("generationConfig", {})
    if "temperature" in gen:
        result["temperature"] = gen["temperature"]
    if "maxOutputTokens" in gen:
        result["max_tokens"] = gen["maxOutputTokens"]
    if "topP" in gen:
        result["top_p"] = gen["topP"]
    if "stopSequences" in gen:
        result["stop"] = gen["stopSequences"]
    if "responseMimeType" in gen and gen["responseMimeType"] == "application/json":
        result["response_format"] = {"type": "json_object"}

    # --- tools ---
    tools = body.get("tools", [])
    if tools:
        openai_tools = []
        for tool_group in tools:
            for fd in tool_group.get("functionDeclarations", []):
                openai_tools.append(
                    {
                        "type": "function",
                        "function": {
                            "name": fd["name"],
                            "description": fd.get("description", ""),
                            "parameters": _normalize_params(fd.get("parameters")),
                        },
                    }
                )
        if openai_tools:
            result["tools"] = openai_tools

    # --- toolConfig -> tool_choice ---
    tool_config = body.get("toolConfig", {})
    fc_config = tool_config.get("functionCallingConfig", {})
    mode = fc_config.get("mode")
    if mode == "NONE":
        result["tool_choice"] = "none"
    elif mode == "ANY":
        allowed = fc_config.get("allowedFunctionNames", [])
        if len(allowed) == 1:
            result["tool_choice"] = {
                "type": "function",
                "function": {"name": allowed[0]},
            }
        else:
            result["tool_choice"] = "required"
    elif mode == "AUTO":
        result["tool_choice"] = "auto"

    return result


def _translate_model_message(
    parts: list[dict],
    messages: list[dict],
    tool_call_ids: dict[str, str],
) -> None:
    """Translate a Google 'model' role message to OpenAI 'assistant' message."""
    func_calls = [p for p in parts if "functionCall" in p]
    text_parts = [p for p in parts if "text" in p]

    if func_calls:
        tool_calls = []
        for fc_part in func_calls:
            fc = fc_part["functionCall"]
            call_id = _generate_call_id()
            tool_call_ids[fc["name"]] = call_id
            tool_calls.append(
                {
                    "id": call_id,
                    "type": "function",
                    "function": {
                        "name": fc["name"],
                        "arguments": json.dumps(fc.get("args", {})),
                    },
                }
            )
        msg: dict = {"role": "assistant", "tool_calls": tool_calls}
        if text_parts:
            msg["content"] = "".join(p["text"] for p in text_parts)
        messages.append(msg)
    else:
        text = "".join(p.get("text", "") for p in parts)
        messages.append({"role": "assistant", "content": text})


def _translate_user_message(
    parts: list[dict],
    messages: list[dict],
    tool_call_ids: dict[str, str],
) -> None:
    """Translate a Google 'user' role message to OpenAI message(s).

    In Google's format, function responses are sent as user messages.
    In OpenAI's format, they are separate 'tool' role messages.
    """
    func_responses = [p for p in parts if "functionResponse" in p]
    text_parts = [p for p in parts if "text" in p]
    inline_data = [p for p in parts if "inlineData" in p]

    if func_responses:
        for fr_part in func_responses:
            fr = fr_part["functionResponse"]
            call_id = tool_call_ids.get(fr["name"], _generate_call_id())
            response_content = fr.get("response", {})
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": call_id,
                    "content": json.dumps(response_content)
                    if isinstance(response_content, dict)
                    else str(response_content),
                }
            )
        if text_parts:
            messages.append(
                {"role": "user", "content": "".join(p["text"] for p in text_parts)}
            )
        return

    if inline_data or (text_parts and inline_data):
        content_parts: list[dict] = []
        for p in parts:
            if "text" in p:
                content_parts.append({"type": "text", "text": p["text"]})
            elif "inlineData" in p:
                mime = p["inlineData"]["mimeType"]
                data = p["inlineData"]["data"]
                content_parts.append(
                    {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{data}"}}
                )
        messages.append({"role": "user", "content": content_parts})
        return

    text = "".join(p.get("text", "") for p in parts)
    messages.append({"role": "user", "content": text})


# ===================================================================
# RESPONSE TRANSLATION: OpenAI format -> Google Gemini format
# ===================================================================

FINISH_REASON_MAP = {
    "stop": "STOP",
    "length": "MAX_TOKENS",
    "tool_calls": "STOP",
    "content_filter": "SAFETY",
}


def _usage_to_google(usage: dict) -> dict:
    return {
        "promptTokenCount": usage.get("prompt_tokens", 0),
        "candidatesTokenCount": usage.get("completion_tokens", 0),
        "totalTokenCount": usage.get("total_tokens", 0),
    }


def translate_response(response: dict, model: str) -> dict:
    """Translate a complete (non-streaming) OpenAI response to Google format."""
    candidates = []

    for choice in response.get("choices", []):
        message = choice.get("message", {})
        parts: list[dict] = []

        if message.get("content"):
            parts.append({"text": message["content"]})

        if message.get("tool_calls"):
            for tc in message["tool_calls"]:
                func = tc.get("function", {})
                fc: dict = {"name": func["name"]}
                try:
                    fc["args"] = json.loads(func.get("arguments", "{}"))
                except json.JSONDecodeError:
                    fc["args"] = {}
                parts.append({"functionCall": fc})

        finish = choice.get("finish_reason", "stop")
        candidates.append(
            {
                "content": {"parts": parts, "role": "model"},
                "finishReason": FINISH_REASON_MAP.get(finish, "STOP"),
                "index": choice.get("index", 0),
            }
        )

    result: dict = {"candidates": candidates, "modelVersion": model}

    usage = response.get("usage")
    if usage:
        result["usageMetadata"] = _usage_to_google(usage)

    return result


# ---------------------------------------------------------------------------
# Streaming: buffer tool calls, forward text immediately
# ---------------------------------------------------------------------------


@dataclass
class ToolCallBuffer:
    call_id: str = ""
    name: str = ""
    arguments: str = ""


@dataclass
class StreamState:
    """Accumulates state across streaming chunks."""

    tool_calls: dict[int, ToolCallBuffer] = field(default_factory=dict)
    has_sent_content: bool = False


def translate_stream_chunk(
    chunk: dict,
    model: str,
    state: StreamState,
) -> dict | None:
    """Translate one OpenAI streaming chunk to Google format.

    Returns a Google SSE dict to send, or None if the chunk should be buffered
    (e.g. partial tool call arguments).
    """
    choices = chunk.get("choices", [])
    if not choices:
        usage = chunk.get("usage")
        if usage:
            return {"usageMetadata": _usage_to_google(usage), "modelVersion": model}
        return None

    choice = choices[0]
    delta = choice.get("delta", {})
    finish_reason = choice.get("finish_reason")

    # --- accumulate tool calls (streamed incrementally by OpenAI) ---
    if "tool_calls" in delta:
        for tc in delta["tool_calls"]:
            idx = tc.get("index", 0)
            if idx not in state.tool_calls:
                state.tool_calls[idx] = ToolCallBuffer(
                    call_id=tc.get("id", ""),
                    name=tc.get("function", {}).get("name", ""),
                    arguments=tc.get("function", {}).get("arguments", ""),
                )
            else:
                state.tool_calls[idx].arguments += tc.get("function", {}).get(
                    "arguments", ""
                )
        return None  # buffer until finish

    # --- text content ---
    content = delta.get("content")

    # --- build candidate with content and/or finish reason ---
    if content or finish_reason:
        # If we buffered tool calls and are finishing, emit them
        if finish_reason and state.tool_calls:
            parts: list[dict] = []
            for idx in sorted(state.tool_calls.keys()):
                tc = state.tool_calls[idx]
                fc: dict = {"name": tc.name}
                try:
                    fc["args"] = json.loads(tc.arguments)
                except json.JSONDecodeError:
                    fc["args"] = {}
                parts.append({"functionCall": fc})

            return {
                "candidates": [
                    {
                        "content": {"parts": parts, "role": "model"},
                        "finishReason": FINISH_REASON_MAP.get(finish_reason, "STOP"),
                        "index": 0,
                    }
                ],
                "modelVersion": model,
            }

        # Normal text chunk (may also carry finish_reason)
        candidate: dict = {
            "content": {
                "parts": [{"text": content or ""}],
                "role": "model",
            },
            "index": 0,
        }
        if finish_reason:
            candidate["finishReason"] = FINISH_REASON_MAP.get(finish_reason, "STOP")
        if content:
            state.has_sent_content = True

        return {
            "candidates": [candidate],
            "modelVersion": model,
        }

    return None


# ===================================================================
# HTTP HANDLERS
# ===================================================================

PATH_PATTERN = re.compile(
    r"/v1beta/models/([^:]+):(streamGenerateContent|generateContent)"
)


def _portkey_headers(request: web.Request) -> dict[str, str]:
    """Build headers for the Portkey request."""
    headers: dict[str, str] = {
        "Content-Type": "application/json",
        "x-portkey-api-key": PORTKEY_API_KEY,
        "x-portkey-provider": PORTKEY_PROVIDER,
    }
    api_key = request.headers.get("x-goog-api-key") or GOOGLE_API_KEY
    if api_key:
        headers["Authorization"] = api_key

    return headers


async def handle_generate(request: web.Request) -> web.Response | web.StreamResponse:
    """Handle generateContent and streamGenerateContent."""
    match = PATH_PATTERN.match(request.path)
    if not match:
        return web.json_response(
            {"error": {"message": f"Unknown path: {request.path}", "code": 404}},
            status=404,
        )

    model = match.group(1)
    is_stream = match.group(2) == "streamGenerateContent"
    body = await request.json()

    logger.info("%s %s", "STREAM" if is_stream else "GENERATE", model)
    logger.debug("Google request body keys: %s", list(body.keys()))

    openai_body = translate_request(body, model, is_stream)
    headers = _portkey_headers(request)
    session = await get_session()

    try:
        portkey_resp = await session.post(
            f"{PORTKEY_BASE_URL}/v1/chat/completions",
            json=openai_body,
            headers=headers,
        )
    except Exception:
        logger.exception("Failed to connect to Portkey")
        return web.json_response(
            {"error": {"message": "Failed to connect to Portkey gateway", "code": 502}},
            status=502,
        )

    if portkey_resp.status != 200:
        error_text = await portkey_resp.text()
        logger.error("Portkey %d: %s", portkey_resp.status, error_text[:500])
        return web.Response(
            status=portkey_resp.status,
            text=error_text,
            content_type="application/json",
        )

    if not is_stream:
        openai_resp = await portkey_resp.json()
        google_resp = translate_response(openai_resp, model)
        return web.json_response(google_resp)

    # --- streaming ---
    return await _handle_stream(request, portkey_resp, model)


async def _handle_stream(
    request: web.Request,
    portkey_resp: ClientResponse,
    model: str,
) -> web.StreamResponse:
    """Read OpenAI SSE stream, translate chunks, and forward as Google SSE."""
    stream = web.StreamResponse(
        status=200,
        headers={
            "Content-Type": "text/event-stream",
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
        },
    )
    await stream.prepare(request)

    state = StreamState()
    buffer = ""
    done = False
    chunk_count = 0

    try:
        async for raw_chunk in portkey_resp.content.iter_any():
            if done:
                break

            buffer += raw_chunk.decode("utf-8")

            while "\n" in buffer:
                line, buffer = buffer.split("\n", 1)
                line = line.strip()

                if not line:
                    continue
                if line == "data: [DONE]":
                    done = True
                    break
                if not line.startswith("data: "):
                    continue

                try:
                    chunk = json.loads(line[6:])
                except json.JSONDecodeError:
                    logger.warning("Bad JSON in SSE: %s", line[:200])
                    continue

                choices = chunk.get("choices", [])
                if choices and choices[0].get("index", 0) != 0:
                    continue

                chunk_count += 1
                if chunk_count <= 3:
                    logger.debug("SSE chunk #%d: %s", chunk_count, json.dumps(chunk)[:300])

                google_chunk = translate_stream_chunk(chunk, model, state)
                if google_chunk:
                    payload = f"data: {json.dumps(google_chunk, ensure_ascii=False)}\n\n"
                    await stream.write(payload.encode("utf-8"))

    except Exception:
        logger.exception("Error during streaming")
    finally:
        logger.info("Stream ended: %d chunks processed", chunk_count)
        try:
            await stream.write_eof()
        except Exception:
            pass

    return stream


async def handle_models(request: web.Request) -> web.Response:
    """Handle GET /v1beta/models - return a list of available models."""
    models = [
        "gemini-2.5-pro",
        "gemini-2.5-flash",
        "gemini-2.0-flash",
        "gemini-2.0-flash-lite",
    ]
    return web.json_response(
        {
            "models": [
                {
                    "name": f"models/{m}",
                    "displayName": m,
                    "supportedGenerationMethods": [
                        "generateContent",
                        "streamGenerateContent",
                    ],
                }
                for m in models
            ]
        }
    )


async def handle_model_info(request: web.Request) -> web.Response:
    """Handle GET /v1beta/models/{model}."""
    model = request.match_info.get("model", "gemini-2.5-pro")
    return web.json_response(
        {
            "name": f"models/{model}",
            "displayName": model,
            "supportedGenerationMethods": [
                "generateContent",
                "streamGenerateContent",
            ],
            "inputTokenLimit": 1048576,
            "outputTokenLimit": 65536,
        }
    )


async def handle_count_tokens(request: web.Request) -> web.Response:
    """Handle countTokens - rough estimate since we can't count exactly."""
    body = await request.json()
    text_len = 0
    for content in body.get("contents", []):
        for part in content.get("parts", []):
            text_len += len(part.get("text", ""))
    estimated_tokens = max(1, text_len // 4)
    return web.json_response({"totalTokens": estimated_tokens})


async def handle_health(_request: web.Request) -> web.Response:
    return web.json_response({"status": "ok", "proxy": "gemini-portkey-proxy"})


# ===================================================================
# APP SETUP
# ===================================================================


def create_app() -> web.Application:
    app = web.Application()

    app.router.add_post(
        "/v1beta/models/{model}:streamGenerateContent", handle_generate
    )
    app.router.add_post("/v1beta/models/{model}:generateContent", handle_generate)
    app.router.add_post("/v1beta/models/{model}:countTokens", handle_count_tokens)
    app.router.add_get("/v1beta/models/{model}", handle_model_info)
    app.router.add_get("/v1beta/models", handle_models)
    app.router.add_get("/health", handle_health)

    app.on_cleanup.append(close_session)

    return app


# ===================================================================
# CLI
# ===================================================================


def _env(name: str, default: str = "") -> str:
    """Helper for argparse defaults that shows env var in help text."""
    return os.environ.get(name, default)


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="gpk",
        description=(
            "Proxy that translates Google Gemini API format to OpenAI format "
            "and routes through Portkey's AI gateway.\n\n"
            "All options can also be set via environment variables. "
            "CLI flags take precedence over env vars."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "examples:\n"
            "  gpk                                       # use env vars\n"
            "  gpk -p 9000                               # custom port\n"
            "  gpk --log-level DEBUG                      # verbose logging\n"
            "\n"
            "After starting, set in your shell:\n"
            "  export GOOGLE_GEMINI_BASE_URL=http://localhost:8787"
        ),
    )

    parser.add_argument(
        "-V", "--version",
        action="version",
        version=f"%(prog)s {__version__}",
    )
    parser.add_argument(
        "-p", "--port",
        type=int,
        default=int(_env("PROXY_PORT", "8787")),
        help="port to listen on (env: PROXY_PORT, default: 8787)",
    )
    parser.add_argument(
        "--portkey-api-key",
        default=_env("PORTKEY_API_KEY"),
        help="Portkey API key (env: PORTKEY_API_KEY)",
    )
    parser.add_argument(
        "--portkey-provider",
        default=_env("PORTKEY_PROVIDER"),
        help="Portkey provider slug, e.g. @google-prod (env: PORTKEY_PROVIDER)",
    )
    parser.add_argument(
        "--google-api-key",
        default=_env("GOOGLE_API_KEY"),
        help="Google API key passed to Portkey as auth (env: GOOGLE_API_KEY)",
    )
    parser.add_argument(
        "--portkey-base-url",
        default=_env("PORTKEY_BASE_URL", "https://api.portkey.ai"),
        help="Portkey gateway URL (env: PORTKEY_BASE_URL, default: https://api.portkey.ai)",
    )
    parser.add_argument(
        "--log-level",
        default=_env("LOG_LEVEL", "INFO"),
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="logging level (env: LOG_LEVEL, default: INFO)",
    )

    args = parser.parse_args()

    # Apply config from parsed args
    global PORTKEY_API_KEY, PORTKEY_PROVIDER, GOOGLE_API_KEY, PORTKEY_BASE_URL, PORT
    PORTKEY_API_KEY = args.portkey_api_key
    PORTKEY_PROVIDER = args.portkey_provider
    GOOGLE_API_KEY = args.google_api_key
    PORTKEY_BASE_URL = args.portkey_base_url
    PORT = args.port

    logging.basicConfig(
        level=args.log_level.upper(),
        format="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%H:%M:%S",
    )

    if not PORTKEY_API_KEY:
        logger.error("PORTKEY_API_KEY is required (set via --portkey-api-key or env var)")
        sys.exit(1)
    if not PORTKEY_PROVIDER:
        logger.error("PORTKEY_PROVIDER is required (set via --portkey-provider or env var)")
        sys.exit(1)

    app = create_app()
    logger.info("Gemini <-> Portkey proxy starting on http://localhost:%d", PORT)
    logger.info("Provider: %s", PORTKEY_PROVIDER)
    logger.info("Set GOOGLE_GEMINI_BASE_URL=http://localhost:%d in your shell", PORT)
    web.run_app(app, host="0.0.0.0", port=PORT, print=None)


if __name__ == "__main__":
    main()
