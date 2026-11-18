"""Bounded streaming clients and measured/server-reported metric separation."""

import hashlib
import json
import math
import time
import urllib.request
from urllib.parse import urlsplit

MAX_LINE_BYTES = 1_048_576
MAX_RESPONSE_BYTES = 32 * 1_048_576


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise StreamError("Model endpoint redirected; use its direct loopback URL")


class StreamError(ValueError):
    """An incomplete, invalid, or unsuccessful model response."""


def number(value, field, integer=False):
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise StreamError(f"{field} must be numeric")
    try:
        finite = math.isfinite(value)
    except OverflowError as exc:
        raise StreamError(f"{field} exceeds the numeric range") from exc
    if not finite or value < 0 or (integer and int(value) != value):
        raise StreamError(f"{field} must be finite and nonnegative")
    return int(value) if integer else value


def terminal_reason(value):
    if not isinstance(value, str) or value not in {"stop", "length"}:
        raise StreamError("Unsuccessful stream termination (expected stop or length)")
    return value


def rate(count, duration, field, scale=1.0):
    if count is None or not duration:
        return None
    return number((count / duration) * scale, field)


def lines(response):
    """Yield UTF-8 lines with bounded line and complete-response sizes."""
    total = 0
    while True:
        raw = response.readline(MAX_LINE_BYTES + 1)
        if not raw:
            return
        total += len(raw)
        if len(raw) > MAX_LINE_BYTES or total > MAX_RESPONSE_BYTES:
            raise StreamError("Response exceeds the streaming size limit")
        try:
            yield raw.decode("utf-8").rstrip("\r\n")
        except UnicodeDecodeError as exc:
            raise StreamError("Response is not UTF-8") from exc


def events(response, protocol):
    if protocol == "ollama":
        for line in lines(response):
            if line.strip():
                yield line
        return
    data = []
    size = 0
    for line in lines(response):
        if not line:
            if data:
                yield "\n".join(data)
                data, size = [], 0
        elif line.startswith("data:"):
            value = line[5:]
            if value.startswith(" "):
                value = value[1:]
            data.append(value)
            size += len(value)
            if size > MAX_LINE_BYTES:
                raise StreamError("SSE event exceeds the size limit")
        elif line.startswith((":", "event:", "id:", "retry:")):
            continue
        else:
            raise StreamError("Malformed SSE field")
    if data:
        yield "\n".join(data)


def collect(response, protocol, started, clock=time.perf_counter):
    if protocol not in {"magnitude", "ollama"}:
        raise ValueError("Unknown protocol")
    first = None
    last = None
    output_chunks = 0
    content = []
    usage = {}
    native = {}
    finish = None
    terminated = False
    for event in events(response, protocol):
        already_finished = finish is not None
        if event == "[DONE]":
            if protocol != "magnitude":
                raise StreamError("Unexpected SSE terminator")
            terminated = True
            break
        try:
            obj = json.loads(event, parse_constant=lambda s: (_ for _ in ()).throw(StreamError("Nonfinite JSON")))
        except json.JSONDecodeError as exc:
            raise StreamError("Malformed stream JSON") from exc
        if not isinstance(obj, dict):
            raise StreamError("Stream event must be an object")
        if obj.get("error"):
            raise StreamError("Server returned a streaming error")
        text = ""
        if protocol == "magnitude":
            if obj.get("usage") is not None:
                if not isinstance(obj["usage"], dict):
                    raise StreamError("usage must be an object")
                usage.update(obj["usage"])
            choices = obj.get("choices", [])
            if not isinstance(choices, list) or len(choices) > 1:
                raise StreamError("Expected zero or one completion choices")
            if choices:
                choice = choices[0]
                if not isinstance(choice, dict) or choice.get("index", 0) != 0:
                    raise StreamError("Invalid completion choice")
                delta = choice.get("delta", {})
                if not isinstance(delta, dict):
                    raise StreamError("Completion delta must be an object")
                if delta.get("tool_calls") or delta.get("function_call"):
                    raise StreamError("Tool-call responses are not benchmark completions")
                text = delta.get("content") or delta.get("reasoning_content") or ""
                if choice.get("finish_reason") is not None:
                    if already_finished:
                        raise StreamError("Repeated stream termination")
                    finish = terminal_reason(choice["finish_reason"])
        else:
            message = obj.get("message", {})
            if not isinstance(message, dict):
                raise StreamError("message must be an object")
            if message.get("tool_calls"):
                raise StreamError("Tool-call responses are not benchmark completions")
            text = message.get("content") or message.get("thinking") or ""
            if obj.get("done") is True:
                native = obj
                finish = terminal_reason(obj.get("done_reason"))
                terminated = True
        if not isinstance(text, str):
            raise StreamError("Output must be text")
        if text:
            if already_finished:
                raise StreamError("Output after termination")
            now = clock()
            first = now if first is None else first
            last = now
            output_chunks += 1
            content.append(text)
        if protocol == "ollama" and terminated:
            break
    if not terminated or finish is None:
        raise StreamError("Missing successful stream termination (stop or length)")
    if first is None:
        raise StreamError("Completed response contains no generated output")
    ended = clock()
    wall = number(ended - started, "client wall time")
    if first < started or last > ended:
        raise StreamError("Non-monotonic client clock")
    input_tokens = number(usage.get("prompt_tokens") if protocol == "magnitude" else native.get("prompt_eval_count"), "input tokens", True)
    output_tokens = number(usage.get("completion_tokens") if protocol == "magnitude" else native.get("eval_count"), "output tokens", True)
    cached = number(native.get("prompt_eval_cached_count"), "cached input tokens", True)
    prefill = number(native.get("prompt_eval_duration"), "prefill duration", True)
    decode = number(native.get("eval_duration"), "decode duration", True)
    engine_total = number(native.get("total_duration"), "engine total duration", True)
    if cached is not None and input_tokens is not None and cached > input_tokens:
        raise StreamError("Cached token count exceeds prompt token count")
    uncached = None if input_tokens is None or cached is None else input_tokens - cached
    return {
        "client_first_output_chunk_seconds": first - started,
        "client_total_seconds": wall,
        "client_output_window_seconds": last - first,
        "output_chunks": output_chunks,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "cached_input_tokens": cached,
        "engine_prefill_seconds": None if prefill is None else prefill / 1e9,
        "engine_decode_seconds": None if decode is None else decode / 1e9,
        "engine_total_seconds": None if engine_total is None else engine_total / 1e9,
        "engine_decode_tokens_per_second": rate(output_tokens, decode, "decode token rate", 1e9),
        "engine_uncached_prefill_tokens_per_second": rate(uncached, prefill, "prefill token rate", 1e9),
        "wall_output_tokens_per_second": rate(output_tokens, wall, "wall token rate"),
        "finish_reason": finish,
        "output_sha256": hashlib.sha256("".join(content).encode()).hexdigest(),
    }


def validate_base(base):
    parsed = urlsplit(base)
    if parsed.scheme != "http" or parsed.hostname not in {"127.0.0.1", "localhost", "::1"}:
        raise ValueError("Use an HTTP loopback base URL for a local model server")
    if parsed.username or parsed.password or parsed.query or parsed.fragment or parsed.path not in {"", "/"}:
        raise ValueError("Base URL must contain only a loopback origin")
    return base.rstrip("/")


def request_generation(protocol, base, model, prompt, token_limit, timeout=300,
                       opener=None, clock=time.perf_counter):
    base = validate_base(base)
    if protocol not in {"magnitude", "ollama"}:
        raise ValueError("Unknown protocol")
    if not model or not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("Nonempty model and prompt are required")
    if isinstance(token_limit, bool) or not isinstance(token_limit, int) or token_limit < 1:
        raise ValueError("Token limit must be a positive integer")
    if isinstance(timeout, bool) or not isinstance(timeout, (int, float)) or not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("Timeout must be positive and finite")
    body = {"model": model, "messages": [{"role": "user", "content": prompt}], "stream": True}
    if protocol == "magnitude":
        path = "/inference/v1/chat/completions"
        body.update(max_tokens=token_limit, temperature=0)
    else:
        path = "/api/chat"
        body["options"] = {"num_predict": token_limit, "temperature": 0}
    req = urllib.request.Request(base + path, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json", "Accept": "text/event-stream" if protocol == "magnitude" else "application/x-ndjson"}, method="POST")
    started = clock()
    if opener is None:
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), NoRedirect()).open
    with opener(req, timeout=timeout) as response:
        return collect(response, protocol, started, clock)
