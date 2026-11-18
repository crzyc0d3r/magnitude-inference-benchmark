# Magnitude inference benchmark

Compare two already-running local model servers with the same user prompt and output limit: Magnitude through its OpenAI-compatible streaming API and Ollama through its native chat API. The client records time until the first generated output chunk, total wall time, server token counters, and available native prefill/decode timings. It excludes warmups and alternates engine order between trials.

This makes caching, missing counters, and timing definitions visible before drawing performance conclusions. It does not implement inference kernels, tune hardware, download weights, install a server, or claim a particular speedup.

## Run

Python 3.10+; the project uses only the standard library.

```text
python -B -m unittest discover -s tests -v
python -B benchmark.py demo
```

`demo` reads handwritten SSE/NDJSON fixtures with predetermined clock values. Its JSON is explicitly marked `synthetic: true`. It does not run a model, open a network connection, or measure hardware.

For actual measurements, install and start [Magnitude](https://github.com/magnitudedev/magnitude) and [Ollama](https://github.com/ollama/ollama) separately, then load equivalent model weights and quantization in both. Discover the exact Magnitude identifier with `GET http://127.0.0.1:10100/inference/v1/models`; use the corresponding local Ollama model name. Replace both identifiers below.

```text
python -B benchmark.py run --magnitude-model MAGNITUDE_MODEL_ID --ollama-model OLLAMA_MODEL_ID --model-spec "Same checkpoint, 4-bit quantization, same reasoning settings" --runs 5 --warmups 1 --tokens 128
python -B benchmark.py run --magnitude-model MAGNITUDE_MODEL_ID --ollama-model OLLAMA_MODEL_ID --model-spec "Describe actual matching weights and settings here" --prompt-file prompt.txt --runs 3
```

`--magnitude-base` defaults to `http://127.0.0.1:10100`; `--ollama-base` defaults to `http://127.0.0.1:11434`. Both accept HTTP loopback origins only. Redirects and environment proxies are disabled. The client calls `/inference/v1/chat/completions` for Magnitude and `/api/chat` for Ollama. No credentials are read or required by this client. If your server requires authentication, adapt the client for your own environment.

The command prints JSON. Save it manually in the ignored `results/` directory if desired. Input/output text is represented by hashes in results. `--model-spec` records a user assertion; the client cannot establish checkpoint, tokenizer, quantization, reasoning, hardware, or internal chat-template parity. Match those settings and record server versions before comparing results. Both requests use temperature zero, but equivalent sampling behavior is not guaranteed across engines.

## Metrics and experiment boundaries

| Field | Meaning |
| --- | --- |
| `client_first_output_chunk_seconds` | Host time from before opening the HTTP request to receipt of the first nonempty content or reasoning chunk; a **TTFT proxy**, because a streamed chunk can contain multiple tokens. Role-only SSE events are excluded. |
| `client_total_seconds` | Wall time through successful stream termination; includes local HTTP/serialization overhead and engine waiting/loading time. |
| `client_output_window_seconds` | Time between first and last nonempty output chunks; no token throughput is inferred from chunk counts. |
| `input_tokens`, `output_tokens` | Server-reported counters only; absent values are `null`. Content is never whitespace-tokenized. |
| `engine_prefill_seconds`, `engine_decode_seconds`, `engine_total_seconds` | Ollama native nanosecond counters converted to seconds. Magnitude's documented chat endpoint does not promise these fields; they remain `null`. |
| `engine_decode_tokens_per_second` | Ollama `eval_count / eval_duration`. Its engine definition may differ from another implementation's decode metric. |
| `engine_uncached_prefill_tokens_per_second` | `(prompt_eval_count - prompt_eval_cached_count) / prompt_eval_duration`, only when both counts and positive duration are present. Missing cache counters leave this `null`. |
| `wall_output_tokens_per_second` | Reported completion tokens divided by client wall time; includes all request overhead and is not decode throughput. |

The request does not force optional Magnitude `stream_options` extensions: token counters are captured if the server emits `usage` events. Missing metrics remain missing rather than being estimated. Warmups are discarded, repeated prompts may use prefix caches, and this is explicitly a **warm repeated-prompt experiment**, not a cold-cache comparison. Use separate servers, sufficient model memory, stable background load, and equal reasoning settings. The benchmark makes sequential requests; it does not measure concurrent agent serving or verify autoregressive/speculative output equivalence.

Successful terminal reasons are `stop` and `length`; malformed JSON, tool calls, streaming errors, empty output, oversized streams, and incomplete responses fail the run. Timeouts are configurable per HTTP operation. Reports include medians with available sample counts and individual records; no automatic speedup ratio is calculated.

**Verification:** offline parser/request contract tests and the synthetic demo run on Windows. Native Magnitude/Ollama inference, Apple Silicon kernels, model loading, model parity, memory use, actual prefill/decode throughput, and hardware speedup have not been verified. Native execution returns `hardware_performance_verified: false` because the client cannot validate a controlled hardware experiment on its own.

```mermaid
flowchart LR
    P[Same prompt and output limit] --> M[Magnitude SSE endpoint]
    P --> O[Ollama NDJSON endpoint]
    M --> S[Bounded streaming parser]
    O --> S
    S --> C[Client timing and native counters]
    C --> R[Individual records and medians]
    F[Synthetic protocol fixtures] --> S
```

## CODE MAP

| File | Responsibility and connections |
| --- | --- |
| `benchmark.py` | CLI, synthetic demo, warmup/trial orchestration, alternating order, and median summaries. Calls `streams.py`. |
| `streams.py` | Local HTTP requests, bounded SSE/NDJSON decoding, successful termination validation, client clocks, and native counter conversion. |
| `tests/test_benchmark.py` | Offline mocked HTTP contracts, parser edge cases, metric arithmetic, warmup/order behavior, and explicit demo labeling. |
| `fixtures/magnitude.txt` | Handwritten synthetic SSE response with role/content/usage/terminal events. |
| `fixtures/ollama.txt` | Handwritten synthetic native chat stream with content and final timing counters. |
| `requirements.txt` | Standard-library dependency declaration. |
| `.gitignore` | Excludes caches, environments, generated results, model files, and data. |

## Upstream references

The API contracts were inspected on 2026-10-30. This client uses the documented public HTTP endpoints and does not bundle upstream code or model weights.

- [Magnitude upstream repository](https://github.com/magnitudedev/magnitude)
- [Magnitude endpoint and streaming documentation](https://docs.magnitude.dev/api/endpoints)
- [Magnitude endpoint documentation source](https://github.com/magnitudedev/magnitude/blob/main/docs/api/endpoints.mdx)
- [Ollama native chat request and timing fields](https://docs.ollama.com/api/chat)
