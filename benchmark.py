"""Compare local inference servers with explicit measurement boundaries."""

import argparse
import hashlib
import json
import statistics
from pathlib import Path

from streams import StreamError, collect, request_generation


def summarize(records):
    result = {}
    for engine in ("magnitude", "ollama"):
        rows = [r for r in records if r["engine"] == engine]
        result[engine] = {"runs": len(rows)}
        for metric in ("client_first_output_chunk_seconds", "client_total_seconds",
                       "wall_output_tokens_per_second", "engine_decode_tokens_per_second",
                       "engine_uncached_prefill_tokens_per_second"):
            values = [r[metric] for r in rows if r[metric] is not None]
            result[engine][metric] = {"median": statistics.median(values) if values else None,
                                      "available_samples": len(values)}
    return result


def run_pair(magnitude_model, ollama_model, model_spec, prompt, runs=3, warmups=1,
             tokens=128, magnitude_base="http://127.0.0.1:10100",
             ollama_base="http://127.0.0.1:11434", timeout=300,
             request=request_generation):
    if not model_spec.strip():
        raise ValueError("Document identical weights, quantization, and reasoning settings in --model-spec")
    if isinstance(runs, bool) or not isinstance(runs, int) or not 1 <= runs <= 100:
        raise ValueError("runs must be between 1 and 100")
    if isinstance(warmups, bool) or not isinstance(warmups, int) or not 0 <= warmups <= 20:
        raise ValueError("warmups must be between 0 and 20")
    engines = [("magnitude", magnitude_base, magnitude_model), ("ollama", ollama_base, ollama_model)]
    for _ in range(warmups):
        for engine, base, model in engines:
            request(engine, base, model, prompt, tokens, timeout)
    records = []
    for trial in range(runs):
        for engine, base, model in (engines if trial % 2 == 0 else engines[::-1]):
            record = request(engine, base, model, prompt, tokens, timeout)
            records.append({"trial": trial + 1, "engine": engine, "model": model, **record})
    return {"synthetic": False, "hardware_performance_verified": False,
            "model_spec_user_assertion": model_spec, "model_parity_verified": False,
            "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
            "prompt_characters": len(prompt), "requested_output_tokens": tokens,
            "excluded_warmups_per_engine": warmups,
            "cache_policy": "warm repeated prompt; servers manage their own caches",
            "records": records, "summary": summarize(records)}


def demo():
    fixtures = Path(__file__).parent / "fixtures"
    records = []
    for engine, times in (("magnitude", [0.2, 0.4, 0.5]), ("ollama", [0.3, 0.6, 0.8])):
        clock = iter(times)
        with (fixtures / (engine + ".txt")).open("rb") as response:
            record = collect(response, engine, 0.0, lambda: next(clock))
        records.append({"engine": engine, "model": "synthetic-fixture", **record})
    return {"synthetic": True, "hardware_performance_verified": False,
            "notice": "Handwritten protocol fixtures and predetermined times; no model or server was run.",
            "records": records, "summary": summarize(records)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("demo", help="Process synthetic streaming fixtures without network access")
    run = sub.add_parser("run", help="Measure two already-running local servers")
    run.add_argument("--magnitude-model", required=True)
    run.add_argument("--ollama-model", required=True)
    run.add_argument("--model-spec", required=True)
    run.add_argument("--prompt", default="Explain prefix caching in three concise sentences.")
    run.add_argument("--prompt-file", type=Path)
    run.add_argument("--runs", type=int, default=3)
    run.add_argument("--warmups", type=int, default=1)
    run.add_argument("--tokens", type=int, default=128)
    run.add_argument("--timeout", type=float, default=300)
    run.add_argument("--magnitude-base", default="http://127.0.0.1:10100")
    run.add_argument("--ollama-base", default="http://127.0.0.1:11434")
    args = parser.parse_args()
    try:
        if args.command == "demo":
            result = demo()
        else:
            options = vars(args).copy()
            options.pop("command")
            prompt_file = options.pop("prompt_file")
            if prompt_file is not None:
                options["prompt"] = prompt_file.read_text(encoding="utf-8")
            result = run_pair(**options)
        print(json.dumps(result, indent=2, allow_nan=False))
    except (ValueError, OSError, StreamError) as exc:
        parser.exit(1, f"Benchmark failed: {exc}\n")


if __name__ == "__main__":
    main()
