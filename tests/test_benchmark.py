import io
import json
import unittest
from pathlib import Path
from unittest.mock import Mock

from benchmark import demo, run_pair
from streams import MAX_LINE_BYTES, NoRedirect, StreamError, collect, events, request_generation, validate_base


FIXTURES = Path(__file__).resolve().parents[1] / "fixtures"


def collect_text(text, engine="magnitude", times=(0.2, 0.4, 0.5)):
    clock = iter(times)
    return collect(io.BytesIO(text.encode()), engine, 0, lambda: next(clock))


class StreamTests(unittest.TestCase):
    def test_sse_role_chunk_not_first_output(self):
        result = collect_text((FIXTURES / "magnitude.txt").read_text())
        self.assertEqual(result["client_first_output_chunk_seconds"], 0.2)
        self.assertEqual(result["output_chunks"], 2)
        self.assertEqual(result["output_tokens"], 2)
        self.assertIsNone(result["engine_decode_seconds"])
        self.assertEqual(result["wall_output_tokens_per_second"], 4)

    def test_ollama_native_durations_and_cache(self):
        result = collect_text((FIXTURES / "ollama.txt").read_text(), "ollama")
        self.assertEqual(result["engine_decode_tokens_per_second"], 5)
        self.assertEqual(result["engine_uncached_prefill_tokens_per_second"], 50)
        self.assertEqual(result["cached_input_tokens"], 10)
        self.assertEqual(result["engine_total_seconds"], 0.8)

    def test_multiline_sse_crlf_comments(self):
        text = ': keepalive\r\nevent: token\r\ndata: {"choices":\r\ndata: [{"delta":{"content":"x"},"finish_reason":"stop"}]}\r\n\r\ndata: [DONE]\r\n\r\n'
        result = collect_text(text, times=(0.3, 0.4))
        self.assertEqual(result["output_chunks"], 1)
        self.assertIsNone(result["output_tokens"])
        self.assertIsNone(result["wall_output_tokens_per_second"])

    def test_usage_counts_not_number_of_chunks(self):
        text = (FIXTURES / "magnitude.txt").read_text().replace('"completion_tokens":2', '"completion_tokens":30')
        self.assertEqual(collect_text(text)["output_tokens"], 30)

    def test_missing_done_rejected(self):
        text = (FIXTURES / "magnitude.txt").read_text().replace('data: [DONE]', '')
        with self.assertRaisesRegex(StreamError, "termination"):
            collect_text(text)

    def test_finish_error_rejected(self):
        text = (FIXTURES / "magnitude.txt").read_text().replace('"stop"', '"content_filter"')
        with self.assertRaisesRegex(StreamError, "termination"):
            collect_text(text)

    def test_ollama_error_and_truncation(self):
        for text in ['{"error":"failed"}\n', '{"message":{"content":"x"},"done":false}\n']:
            with self.subTest(text=text), self.assertRaises(StreamError):
                collect_text(text, "ollama")

    def test_empty_completion_rejected(self):
        text = 'data: {"choices":[{"delta":{},"finish_reason":"stop"}]}\n\ndata: [DONE]\n\n'
        with self.assertRaisesRegex(StreamError, "no generated output"):
            collect_text(text)

    def test_malformed_nested_data_rejected(self):
        for obj in [[], {"choices":{}}, {"choices":[None]}, {"choices":[{"delta":5}]}, {"usage":[]}]:
            with self.subTest(obj=obj), self.assertRaises(StreamError):
                collect_text('data: ' + json.dumps(obj) + '\n\n')

    def test_nonfinite_or_negative_native_metrics(self):
        text = (FIXTURES / "ollama.txt").read_text()
        for value in ['-1', 'NaN', '1e999', 'true']:
            with self.subTest(value=value), self.assertRaises(StreamError):
                collect_text(text.replace('"eval_count":2', '"eval_count":' + value), "ollama")

    def test_line_and_event_bounds(self):
        with self.assertRaisesRegex(StreamError, "size limit"):
            list(events(io.BytesIO(b'data: ' + b'x' * MAX_LINE_BYTES + b'\n'), "magnitude"))
        lines = ('data: ' + 'x' * 600000 + '\n') * 2
        with self.assertRaisesRegex(StreamError, "size limit"):
            list(events(io.BytesIO(lines.encode()), "magnitude"))

    def test_utf8_and_json_errors(self):
        with self.assertRaises(StreamError):
            list(events(io.BytesIO(b'\xff\n'), "ollama"))
        with self.assertRaisesRegex(StreamError, "Malformed stream JSON"):
            collect_text('data: not JSON\n\n')

    def test_tool_calls_rejected(self):
        with self.assertRaisesRegex(StreamError, "Tool-call"):
            collect_text('data: {"choices":[{"delta":{"tool_calls":[{}]}}]}\n\n')

    def test_content_after_finish_rejected(self):
        text = 'data: {"choices":[{"delta":{"content":"x"},"finish_reason":"stop"}]}\n\ndata: {"choices":[{"delta":{"content":"extra"}}]}\n\ndata: [DONE]\n\n'
        with self.assertRaisesRegex(StreamError, "after termination"):
            collect_text(text)

    def test_terminal_reason_cannot_be_replaced_by_a_later_finish(self):
        for first_reason in ("stop", "content_filter"):
            text = ('data: ' + json.dumps({"choices": [{"delta": {"content": "x"}, "finish_reason": first_reason}]})
                    + '\n\ndata: {"choices":[{"delta":{},"finish_reason":"stop"}]}\n\ndata: [DONE]\n\n')
            with self.subTest(first_reason=first_reason), self.assertRaisesRegex(StreamError, "termination"):
                collect_text(text)

    def test_usage_only_event_remains_valid_after_finish(self):
        text = ('data: {"choices":[{"delta":{"content":"x"},"finish_reason":"stop"}]}\n\n'
                'data: {"choices":[],"usage":{"prompt_tokens":4,"completion_tokens":1}}\n\n'
                'data: [DONE]\n\n')
        result = collect_text(text, times=(0.2, 0.5))
        self.assertEqual(result["input_tokens"], 4)
        self.assertEqual(result["output_tokens"], 1)

    def test_malformed_terminal_types_raise_stream_error(self):
        for reason in ([], {}, True, 1):
            for engine in ("magnitude", "ollama"):
                obj = ({"choices": [{"delta": {"content": "x"}, "finish_reason": reason}]}
                       if engine == "magnitude" else
                       {"message": {"content": "x"}, "done": True, "done_reason": reason})
                text = ('data: ' + json.dumps(obj) + '\n\ndata: [DONE]\n\n'
                        if engine == "magnitude" else json.dumps(obj) + '\n')
                with self.subTest(reason=reason, engine=engine), self.assertRaises(StreamError):
                    collect_text(text, engine)

    def test_oversized_integer_metrics_fail_as_stream_errors(self):
        text = (FIXTURES / "ollama.txt").read_text()
        for field, original in (("eval_count", 2), ("eval_duration", 400000000)):
            changed = text.replace(f'"{field}":{original}', f'"{field}":' + str(10**1000))
            with self.subTest(field=field), self.assertRaises(StreamError):
                collect_text(changed, "ollama")

    def test_fractional_nanoseconds_and_overflowing_rates_rejected(self):
        obj = {"message": {"content": "x"}, "done": True, "done_reason": "stop",
               "eval_count": 2, "eval_duration": 1e-300}
        with self.assertRaises(StreamError):
            collect_text(json.dumps(obj) + '\n', "ollama", times=(0.2, 0.5))
        obj.update(eval_count=10**308, eval_duration=1)
        with self.assertRaises(StreamError):
            collect_text(json.dumps(obj) + '\n', "ollama", times=(0.2, 0.5))


class RequestTests(unittest.TestCase):
    def test_native_paths_payloads_and_client_clock_include_open(self):
        for engine, path, times in [("magnitude", "/inference/v1/chat/completions", [10, 11, 12, 13]),
                                    ("ollama", "/api/chat", [10, 11, 12, 13])]:
            with self.subTest(engine=engine):
                opener = Mock(return_value=io.BytesIO((FIXTURES / (engine + ".txt")).read_bytes()))
                clock = iter(times)
                result = request_generation(engine, "http://127.0.0.1:1234", "same-model", "identical prompt", 17,
                                            opener=opener, clock=lambda: next(clock))
                req = opener.call_args.args[0]
                self.assertEqual(req.full_url, "http://127.0.0.1:1234" + path)
                payload = json.loads(req.data)
                self.assertTrue(payload["stream"])
                self.assertEqual(payload["messages"], [{"role":"user", "content":"identical prompt"}])
                limit = payload["max_tokens"] if engine == "magnitude" else payload["options"]["num_predict"]
                self.assertEqual(limit, 17)
                self.assertEqual(result["client_first_output_chunk_seconds"], 1)
                self.assertEqual(result["client_total_seconds"], 3)

    def test_loopback_origin_only(self):
        for url in ["https://127.0.0.1", "http://example.com", "http://user:pass@localhost", "http://localhost/v1", "http://localhost?secret=x"]:
            with self.subTest(url=url), self.assertRaises(ValueError):
                validate_base(url)
        self.assertEqual(validate_base("http://localhost:10100/"), "http://localhost:10100")

    def test_redirects_rejected(self):
        with self.assertRaisesRegex(StreamError, "redirected"):
            NoRedirect().redirect_request(None, None, 302, "Found", {}, "http://remote.example")

    def test_warmups_excluded_and_trial_order_alternates(self):
        fake = Mock(side_effect=lambda engine, *args: demo()["records"][0 if engine == "magnitude" else 1].copy())
        result = run_pair("mag-id", "oll-id", "same weights 4bit, same reasoning", "prompt", runs=2, warmups=1, request=fake)
        self.assertEqual([c.args[0] for c in fake.call_args_list], ["magnitude", "ollama", "magnitude", "ollama", "ollama", "magnitude"])
        self.assertEqual(len(result["records"]), 4)
        self.assertFalse(result["model_parity_verified"])
        self.assertEqual(result["summary"]["magnitude"]["runs"], 2)

    def test_invalid_settings_fail_before_network(self):
        for options in [{"runs":0}, {"warmups":-1}, {"model_spec":""}]:
            fake = Mock()
            args = {"magnitude_model":"m", "ollama_model":"o", "model_spec":"same", "prompt":"p", "request":fake}
            args.update(options)
            with self.subTest(options=options), self.assertRaises(ValueError):
                run_pair(**args)
            fake.assert_not_called()

    def test_demo_labeled_synthetic(self):
        result = demo()
        self.assertTrue(result["synthetic"])
        self.assertFalse(result["hardware_performance_verified"])


if __name__ == "__main__":
    unittest.main()
